"""Reproducible, leak-free multi-scale ablation & methodological audit suite.

Produces:
- ``docs/experiments/ablations-summary.json``: canonical 3-scale (news20k_test n=150,
  mini100k_dev n=1,020, official8m_holdout n=808) evaluation of BM25, BM25(b=0),
  TF-IDF, IDF-RM3, Qwen2.5-1.5B SLM expansion (damped vs unweighted, router-anchored
  vs router-expanded), Dev->Test leak-free Weighted RRF & positive-floor Min-Max
  fusion, router threshold sweeps, condensed-list nDCG'@10 / bpref pool-bias
  de-confounding, and warm interleaved live HTTP latencies.
- ``docs/experiments/methodology-audits.json``: BGE >512-token truncation stratification
  on news20k, source-seed exclusion sensitivity, BM25 (k1, b) grid, and Chinese
  tokenization granularity comparison (Unigram vs Bigram vs Unigram+Bigram vs BGE WordPiece).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from heapq import nsmallest
import http.client
import json
import math
from pathlib import Path
import random
import re
import statistics
import time
from urllib.parse import urlsplit

from adapters.embedding import BGEEncoder
from contracts import analyzer
from contracts.retrieval import RetrievalConfig, VectorManifest
from evaluation.evaluate import (
    QueryRecord,
    _metric_for_query,
    load_qrels,
    load_queries,
)
from offline.disk_index import DiskIndex
from online import parser, scorers
from online.expanders import SLMExpander, expand_rm3
from online.fusion import minmax_fusion, rrf
from online.router import QueryFeatures, RuleRouter
from online.vector_index import QdrantVectorIndex

BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261130
CANDIDATE_K = 200
CJK_RUN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
ASCII_RUN = re.compile(r"[A-Za-z0-9]+")


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] * (1.0 - (pos - lo)) + s[hi] * (pos - lo)


def _summarize_ms(vals: list[float]) -> dict:
    return {
        "mean_ms": round(statistics.fmean(vals), 2) if vals else 0.0,
        "p50_ms": round(_percentile(vals, 0.50), 2) if vals else 0.0,
        "p95_ms": round(_percentile(vals, 0.95), 2) if vals else 0.0,
    }


def _load_full_judgments(path: Path) -> dict[str, dict[str, int]]:
    pool: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pool[str(row["query_id"])][str(row["doc_id"])] = int(row["relevance"])
    return dict(pool)


def _condensed_ndcg_and_bpref(
    rankings: dict[str, list[str]],
    queries: list[QueryRecord],
    full_pool: dict[str, dict[str, int]],
    k: int = 10,
) -> dict[str, float]:
    """Compute Sakai (2007) condensed-list nDCG'@k and Buckley & Voorhees (2004) bpref."""
    ndcg_prime_vals: list[float] = []
    bpref_vals: list[float] = []
    cov_vals: list[float] = []

    for q in queries:
        qid = q.qid
        judged = full_pool.get(qid, {})
        ranked_docs = rankings.get(qid, [])
        top_k = ranked_docs[:k]
        cov_vals.append(sum(1 for d in top_k if d in judged) / float(k) if top_k else 0.0)

        pos_rels = sorted((rel for rel in judged.values() if rel > 0), reverse=True)
        if not pos_rels:
            ndcg_prime_vals.append(0.0)
            continue
        idcg = sum((2.0 ** rel - 1.0) / math.log2(idx + 2.0) for idx, rel in enumerate(pos_rels[:k]))
        condensed = [d for d in ranked_docs if d in judged][:k]
        dcg_p = sum(
            (2.0 ** judged[d] - 1.0) / math.log2(idx + 2.0)
            for idx, d in enumerate(condensed)
            if judged[d] > 0
        )
        ndcg_prime_vals.append(dcg_p / idcg if idcg > 0 else 0.0)

        rel_set = {d for d, r in judged.items() if r > 0}
        nonrel_set = {d for d, r in judged.items() if r <= 0}
        r_count = len(rel_set)
        denom = float(min(r_count, len(nonrel_set)))
        if r_count > 0 and denom > 0:
            nonrel_seen = 0
            acc = 0.0
            for d in ranked_docs:
                if d in nonrel_set:
                    if nonrel_seen < r_count:
                        nonrel_seen += 1
                elif d in rel_set:
                    acc += 1.0 - (min(nonrel_seen, denom) / denom)
            # Relevant docs not retrieved contribute 0 preference? In Buckley & Voorhees 2004,
            # unretrieved relevant docs contribute 0 to the sum over R.
            bpref_vals.append(acc / float(r_count))

    return {
        "Judged@10": round(statistics.fmean(cov_vals), 6) if cov_vals else 0.0,
        "condensed_nDCG@10": round(statistics.fmean(ndcg_prime_vals), 6) if ndcg_prime_vals else 0.0,
        "bpref": round(statistics.fmean(bpref_vals), 6) if bpref_vals else 0.0,
    }


def _judged_at_10_qrels(rankings: dict[str, list[str]], queries: list[QueryRecord], qrels: dict) -> float:
    vals = []
    for q in queries:
        rel_map = qrels.get(q.qid, {})
        top = rankings.get(q.qid, [])[:10]
        vals.append(sum(1 for d in top if d in rel_map) / 10.0 if top else 0.0)
    return round(statistics.fmean(vals), 6) if vals else 0.0


def _score_summary(
    rankings: dict[str, list[str]],
    queries: list[QueryRecord],
    qrels: dict,
    full_pool: dict[str, dict[str, int]] | None = None,
) -> tuple[dict, dict[str, dict[str, float]]]:
    pq: dict[str, dict[str, float]] = {}
    ndcgs, recalls, mrrs, maps = [], [], [], []
    for q in queries:
        ndcg, rec, mrr, ap, _ = _metric_for_query(
            qrels.get(q.qid, {}), rankings.get(q.qid, ()), 10, 100
        )
        pq[q.qid] = {"nDCG@10": ndcg, "Recall@10": rec, "MRR@10": mrr, "MAP@100": ap}
        ndcgs.append(ndcg)
        recalls.append(rec)
        mrrs.append(mrr)
        maps.append(ap)
    out = {
        "nDCG@10": round(statistics.fmean(ndcgs), 6) if ndcgs else 0.0,
        "Recall@10": round(statistics.fmean(recalls), 6) if recalls else 0.0,
        "MRR@10": round(statistics.fmean(mrrs), 6) if mrrs else 0.0,
        "MAP@100": round(statistics.fmean(maps), 6) if maps else 0.0,
    }
    if full_pool is not None:
        out.update(_condensed_ndcg_and_bpref(rankings, queries, full_pool, k=10))
    else:
        out["positive_qrel_hit@10"] = _judged_at_10_qrels(rankings, queries, qrels)
    return out, pq


def _bootstrap_ci(
    pq_a: dict[str, dict[str, float]],
    pq_b: dict[str, dict[str, float]],
    metric: str = "nDCG@10",
) -> dict:
    import numpy as np

    qids = sorted(pq_a.keys())
    diffs = np.array([pq_a[qid][metric] - pq_b[qid][metric] for qid in qids], dtype=np.float64)
    obs = float(diffs.mean())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, len(diffs), size=(BOOTSTRAP_RESAMPLES, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975]).tolist()
    return {
        "delta": round(obs, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


def _bm25_custom_topk(
    reader,
    terms: list[str],
    limit: int,
    *,
    k1: float = 1.2,
    b: float = 0.75,
    candidate_docs: set[int] | None = None,
    term_weights: dict[str, float] | None = None,
) -> list[tuple[int, float]]:
    if candidate_docs is not None:
        scores = scorers.bm25(
            reader, terms, k1=k1, b=b, candidate_docs=candidate_docs, term_weights=term_weights
        )
        scores = {docid: scores.get(docid, 0.0) for docid in candidate_docs}
        return nsmallest(limit, scores.items(), key=lambda row: (-row[1], row[0]))
    if math.isclose(k1, 1.2) and math.isclose(b, 0.75):
        return scorers.topk("bm25", reader, terms, limit, term_weights=term_weights, selector=nsmallest)
    # Vectorized custom (k1, b) path using PackedIndex frequency arrays
    import numpy as np

    weights = term_weights or {}
    blocks = []
    total_postings = 0
    for term in terms:
        w = float(weights.get(term, 1.0))
        df = reader.df(term)
        if df == 0:
            continue
        arr = reader.frequency_arrays(term)
        if arr is None:
            continue
        blocks.append((term, df, arr, w))
        total_postings += df
    if not blocks:
        return []
    lengths = np.frombuffer(reader.document_lengths(), dtype=np.uint32)
    n = reader.n_docs
    docid_parts, score_parts = [], []
    for term, df, arr, w in blocks:
        docids = np.frombuffer(arr[0], dtype=np.uint32)
        freqs = np.frombuffer(arr[1], dtype=np.uint32)
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        docid_parts.append(docids)
        score_parts.append(scorers._bm25_weights(lengths[docids], freqs, w, idf, k1, b, reader.avgdl, np))
    if len(docid_parts) == 1:
        docids, vals = docid_parts[0], score_parts[0]
    else:
        cat = np.concatenate(docid_parts)
        vcat = np.concatenate(score_parts)
        if total_postings >= max(scorers.DENSE_MIN_POSTINGS, n // scorers.DENSE_POSTINGS_PER_DOC):
            dense_s = np.bincount(cat, weights=vcat, minlength=n)
            matched = np.zeros(n, dtype=np.bool_)
            matched[cat] = True
            docids = np.flatnonzero(matched)
            vals = dense_s[docids]
        else:
            docids, inv = np.unique(cat, return_inverse=True)
            vals = np.bincount(inv, weights=vcat, minlength=len(docids))
    return scorers._rank_docids(docids, vals, limit, np)


class DatasetContext:
    def __init__(self, name: str, index_dir: Path, vector_manifest: Path, vector_url: str, model_path: Path, hnsw_ef: int = 256):
        self.name = name
        self.reader = DiskIndex(str(index_dir), cache_bytes=512 * 1024 * 1024)
        warmup = getattr(self.reader, "warmup", None)
        if callable(warmup):
            warmup()
        vman = VectorManifest.from_dict(json.loads(vector_manifest.read_text(encoding="utf-8")))
        self.encoder = BGEEncoder(spec=vman.embedding, model_path=str(model_path), device="cpu")
        self.vectors = QdrantVectorIndex(vman, vector_url, hnsw_ef=hnsw_ef, timeout_s=30.0)
        self._ext_cache: dict[int, str] = {}

    def ext_id(self, docid: int) -> str:
        res = self._ext_cache.get(docid)
        if res is None:
            res = self.reader.external_doc_id(docid)
            self._ext_cache[docid] = res
        return res

    def to_ext_list(self, pairs: list[tuple[int, float]], cutoff: int = 100) -> list[str]:
        return [self.ext_id(docid) for docid, _ in pairs[:cutoff]]


def _collect_split_primitives(
    ctx: DatasetContext,
    queries: list[QueryRecord],
    slm: SLMExpander,
) -> dict:
    """Run exact BM25, BM25(b=0), TF-IDF, IDF-RM3, Dense, and SLM primitives once per query."""
    data: dict[str, dict] = {}
    for idx, q in enumerate(queries):
        parsed = parser.parse(q.query)
        explicit = bool(parsed.get("explicit_constraints", False))
        terms = [tok.term for raw in parsed["terms"] for tok in analyzer.analyze(raw)]
        cand_docs = (
            scorers.boolean_docs(ctx.reader, parsed["ast"], analyzer.analyze)
            if explicit else None
        )

        # Base lexical
        bm25_200 = _bm25_custom_topk(ctx.reader, terms, CANDIDATE_K, k1=1.2, b=0.75, candidate_docs=cand_docs)
        bm25_b0_100 = _bm25_custom_topk(ctx.reader, terms, 100, k1=1.2, b=0.0, candidate_docs=cand_docs)
        if cand_docs is not None:
            tf_scores = scorers.tfidf(ctx.reader, terms, candidate_docs=cand_docs)
            tf_scores = {d: tf_scores.get(d, 0.0) for d in cand_docs}
            tfidf_100 = nsmallest(100, tf_scores.items(), key=lambda r: (-r[1], r[0]))
        else:
            tfidf_100 = scorers.topk("tfidf", ctx.reader, terms, 100, selector=nsmallest)

        # RM3
        if explicit:
            rm3_100 = bm25_200[:100]
        else:
            rm3_exp = expand_rm3(ctx.reader, q.query, terms)
            rm3_terms = terms + [it["term"] for it in rm3_exp]
            rm3_w = {t: 1.0 for t in terms}
            rm3_w.update({it["term"]: float(it["w"]) for it in rm3_exp})
            rm3_100 = _bm25_custom_topk(ctx.reader, rm3_terms, 100, term_weights=rm3_w)

        # Base dense
        if explicit:
            dense_only_200: list[tuple[int, float]] = []
            qvec = ctx.encoder.encode_query(q.query)
            hits = ctx.vectors.search(qvec, CANDIDATE_K)
            dense_for_hybrid_200 = sorted(
                ((h.docid, h.score) for h in hits if h.docid in cand_docs),
                key=lambda r: (-r[1], r[0]),
            )
            for h in hits:
                ctx._ext_cache[h.docid] = h.doc_id
        else:
            qvec = ctx.encoder.encode_query(q.query)
            hits = ctx.vectors.search(qvec, CANDIDATE_K)
            for h in hits:
                ctx._ext_cache[h.docid] = h.doc_id
            dense_only_200 = sorted(((h.docid, h.score) for h in hits), key=lambda r: (-r[1], r[0]))
            dense_for_hybrid_200 = dense_only_200

        # SLM variants (multiple weights for BM25, plus expanded Dense)
        slm_bm25_by_w: dict[float, list[tuple[int, float]]] = {}
        if explicit:
            slm_phrase = ""
            for w_val in (0.2, 0.35, 0.5, 1.0):
                slm_bm25_by_w[w_val] = bm25_200
            dense_slm_only_200 = dense_only_200
            dense_slm_hybrid_200 = dense_for_hybrid_200
        else:
            slm_items, slm_phrase = slm.expand_with_phrase(ctx.reader, q.query, terms)
            exp_toks = [it["term"] for it in slm_items]
            all_toks = terms + exp_toks
            for w_val in (0.2, 0.35, 0.5, 1.0):
                tw = {t: 1.0 for t in terms}
                for et in exp_toks:
                    tw[et] = w_val
                slm_bm25_by_w[w_val] = _bm25_custom_topk(ctx.reader, all_toks, CANDIDATE_K, term_weights=tw)
            if slm_phrase:
                qvec_slm = ctx.encoder.encode_query(f"{q.query} {slm_phrase}")
                hits_slm = ctx.vectors.search(qvec_slm, CANDIDATE_K)
                for h in hits_slm:
                    ctx._ext_cache[h.docid] = h.doc_id
                dense_slm_only_200 = sorted(((h.docid, h.score) for h in hits_slm), key=lambda r: (-r[1], r[0]))
            else:
                dense_slm_only_200 = dense_only_200
            dense_slm_hybrid_200 = dense_slm_only_200

        unique_t = set(terms)
        cov = (sum(ctx.reader.df(t) > 0 for t in unique_t) / len(unique_t)) if unique_t else 0.0
        gap = (
            (bm25_200[0][1] - bm25_200[1][1]) / max(abs(bm25_200[0][1]), 1e-12)
            if len(bm25_200) >= 2 else None
        )

        # Also router features if computed on expanded BM25 (w=0.35) for ablation comparison
        bm25_slm_def = slm_bm25_by_w[0.35]
        unique_exp = set(terms) | ({it["term"] for it in slm_items} if not explicit else set())
        cov_exp = (sum(ctx.reader.df(t) > 0 for t in unique_exp) / len(unique_exp)) if unique_exp else 0.0
        gap_exp = (
            (bm25_slm_def[0][1] - bm25_slm_def[1][1]) / max(abs(bm25_slm_def[0][1]), 1e-12)
            if len(bm25_slm_def) >= 2 else None
        )

        data[q.qid] = {
            "explicit": explicit,
            "terms": terms,
            "slm_phrase": slm_phrase,
            "features_orig": QueryFeatures(explicit, len(unique_t), cov, len(bm25_200), gap),
            "features_exp": QueryFeatures(explicit, len(unique_exp), cov_exp, len(bm25_slm_def), gap_exp),
            "bm25": bm25_200,
            "bm25_b0": bm25_b0_100,
            "tfidf": tfidf_100,
            "rm3": rm3_100,
            "dense_only": dense_only_200,
            "dense_hybrid": dense_for_hybrid_200,
            "slm_bm25": slm_bm25_by_w,
            "dense_slm_only": dense_slm_only_200,
            "dense_slm_hybrid": dense_slm_hybrid_200,
        }
        if (idx + 1) % 250 == 0:
            print(f"[{ctx.name}] primitives {idx + 1}/{len(queries)}", flush=True)
    return data


def _fuse_split(
    ctx: DatasetContext,
    primitives: dict,
    queries: list[QueryRecord],
    *,
    method: str = "rrf",
    c: float = 60.0,
    pool_k: int = 200,
    w_lex: float = 1.0,
    w_dense: float = 1.0,
    lex_key: str = "bm25",
    slm_w: float = 0.35,
    dense_key: str = "dense_hybrid",
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for q in queries:
        row = primitives[q.qid]
        lex_list = (row["slm_bm25"][slm_w] if lex_key == "slm_bm25" else row[lex_key])[:pool_k]
        den_list = row[dense_key][:pool_k]
        if method == "rrf":
            fused = rrf([[d for d, _ in lex_list], [d for d, _ in den_list]], c=c, weights=[w_lex, w_dense])
        else:
            fused = minmax_fusion([lex_list, den_list], weights=[w_lex, w_dense])
        out[q.qid] = ctx.to_ext_list(fused[:CANDIDATE_K], cutoff=100)
    return out


def _adaptive_split(
    ctx: DatasetContext,
    primitives: dict,
    queries: list[QueryRecord],
    *,
    min_cov: float = 0.7,
    min_gap: float = 0.1,
    fusion_method: str = "rrf",
    c: float = 60.0,
    w_lex: float = 1.0,
    w_dense: float = 1.0,
    lex_key: str = "bm25",
    slm_w: float = 0.35,
    dense_key: str = "dense_hybrid",
    router_feat_key: str = "features_orig",
) -> tuple[dict[str, list[str]], int]:
    router = RuleRouter(RetrievalConfig(min_vocab_coverage=min_cov, min_relative_gap=min_gap))
    out: dict[str, list[str]] = {}
    vec_calls = 0
    for q in queries:
        row = primitives[q.qid]
        lex_list = row["slm_bm25"][slm_w] if lex_key == "slm_bm25" else row[lex_key]
        if row["explicit"]:
            use_vec = False
        else:
            use_vec = router.decide(row[router_feat_key]).use_vector
        if not use_vec:
            out[q.qid] = ctx.to_ext_list(lex_list, cutoff=100)
        else:
            vec_calls += 1
            den_list = row[dense_key]
            if fusion_method == "rrf":
                fused = rrf([[d for d, _ in lex_list], [d for d, _ in den_list]], c=c, weights=[w_lex, w_dense])
            else:
                fused = minmax_fusion([lex_list, den_list], weights=[w_lex, w_dense])
            out[q.qid] = ctx.to_ext_list(fused[:CANDIDATE_K], cutoff=100)
    return out, vec_calls


def _measure_interleaved_http_latencies(endpoint_origin: str, queries: list[QueryRecord], sample_n: int = 64) -> dict:
    """Measure warm interleaved HTTP latencies on live server so all modes share identical cache/CPU state."""
    parsed = urlsplit(endpoint_origin)
    subset = [q for q in queries if not parser.parse(q.query).get("explicit_constraints", False)][:sample_n]
    arms = [
        ("bm25", {"mode": "lexical", "scorer": "bm25", "expander": "none", "k": 10}),
        ("tfidf", {"mode": "lexical", "scorer": "tfidf", "expander": "none", "k": 10}),
        ("bm25_rm3", {"mode": "lexical", "scorer": "bm25", "expander": "rm3", "k": 10}),
        ("dense", {"mode": "dense", "scorer": "bm25", "expander": "none", "k": 10}),
        ("adaptive", {"mode": "adaptive", "scorer": "bm25", "expander": "none", "k": 10}),
        ("hybrid", {"mode": "hybrid", "scorer": "bm25", "expander": "none", "k": 10}),
        ("bm25_slm_cached", {"mode": "lexical", "scorer": "bm25", "expander": "slm", "k": 10}),
        ("dense_slm_cached", {"mode": "dense", "scorer": "bm25", "expander": "slm", "k": 10}),
        ("hybrid_slm_cached", {"mode": "hybrid", "scorer": "bm25", "expander": "slm", "k": 10}),
        ("adaptive_slm_cached", {"mode": "adaptive", "scorer": "bm25", "expander": "slm", "k": 10}),
    ]
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=30.0)
    try:
        # Warmup 8 queries across all arms
        for q in subset[:8]:
            for _, spec in arms:
                body = json.dumps({"query": q.query, **spec}, ensure_ascii=False).encode("utf-8")
                conn.request("POST", "/search", body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
                resp = conn.getresponse()
                resp.read()

        timings: dict[str, list[float]] = defaultdict(list)
        rng = random.Random(20261130)
        for q in subset:
            shuffled = list(arms)
            rng.shuffle(shuffled)
            for name, spec in shuffled:
                body = json.dumps({"query": q.query, **spec}, ensure_ascii=False).encode("utf-8")
                t0 = time.perf_counter()
                conn.request("POST", "/search", body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
                resp = conn.getresponse()
                resp.read()
                ms = (time.perf_counter() - t0) * 1000.0
                if resp.status == 200:
                    timings[name].append(ms)
    finally:
        conn.close()
    return {name: _summarize_ms(vals) for name, vals in timings.items()}


def _run_truncation_and_seed_audit(
    news_corpus_path: Path,
    model_path: Path,
    source_seeds_path: Path,
    test_queries: list[QueryRecord],
    test_qrels: dict,
    bm25_rank: dict[str, list[str]],
    dense_rank: dict[str, list[str]],
    hybrid_rank: dict[str, list[str]],
    adaptive_rank: dict[str, list[str]],
    minmax_rank: dict[str, list[str]],
) -> dict:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    doc_tok_lens: dict[str, int] = {}
    all_lens: list[int] = []
    with news_corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            combined = f"{row.get('title', '')}\n{row.get('text', '')}"
            ids = tokenizer.encode(combined, add_special_tokens=True, truncation=False)
            tlen = len(ids)
            doc_tok_lens[row["doc_id"]] = tlen
            all_lens.append(tlen)

    over_512 = sum(1 for x in all_lens if x > 512)
    seed_map: dict[str, str] = {}
    with source_seeds_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                seed_map[str(row["query_id"])] = str(row["source_doc_id"])

    short_qs = [q for q in test_queries if doc_tok_lens.get(seed_map.get(q.qid, ""), 0) <= 512]
    long_qs = [q for q in test_queries if doc_tok_lens.get(seed_map.get(q.qid, ""), 0) > 512]
    short_bm25, _ = _score_summary(bm25_rank, short_qs, test_qrels)
    short_dense, _ = _score_summary(dense_rank, short_qs, test_qrels)
    long_bm25, _ = _score_summary(bm25_rank, long_qs, test_qrels)
    long_dense, _ = _score_summary(dense_rank, long_qs, test_qrels)

    # Exclude-source-seeds sensitivity
    no_seed_qrels: dict[str, dict[str, float]] = {}
    for q in test_queries:
        src_doc = seed_map.get(q.qid)
        filtered = {d: r for d, r in test_qrels.get(q.qid, {}).items() if d != src_doc and r > 0}
        if filtered:
            no_seed_qrels[q.qid] = filtered

    def filter_seed_rank(rmap: dict[str, list[str]]) -> dict[str, list[str]]:
        return {q.qid: [d for d in rmap.get(q.qid, []) if d != seed_map.get(q.qid)] for q in test_queries}

    ns_bm25, pq_ns_bm25 = _score_summary(filter_seed_rank(bm25_rank), test_queries, no_seed_qrels)
    ns_dense, _ = _score_summary(filter_seed_rank(dense_rank), test_queries, no_seed_qrels)
    ns_hyb, pq_ns_hyb = _score_summary(filter_seed_rank(hybrid_rank), test_queries, no_seed_qrels)
    ns_adap, pq_ns_adap = _score_summary(filter_seed_rank(adaptive_rank), test_queries, no_seed_qrels)
    ns_mm, pq_ns_mm = _score_summary(filter_seed_rank(minmax_rank), test_queries, no_seed_qrels)

    return {
        "bge_token_length_distribution": {
            "n_docs": len(all_lens),
            "over_512_count": over_512,
            "over_512_rate": round(over_512 / len(all_lens), 6),
            "median_tokens": int(_percentile([float(x) for x in all_lens], 0.50)),
            "p90_tokens": int(_percentile([float(x) for x in all_lens], 0.90)),
            "max_tokens": max(all_lens),
        },
        "stratified_by_source_doc_tokens": {
            "le_512": {
                "n_queries": len(short_qs),
                "bm25_ndcg10": short_bm25["nDCG@10"],
                "dense_ndcg10": short_dense["nDCG@10"],
                "gap_bm25_minus_dense": round(short_bm25["nDCG@10"] - short_dense["nDCG@10"], 6),
            },
            "gt_512": {
                "n_queries": len(long_qs),
                "bm25_ndcg10": long_bm25["nDCG@10"],
                "dense_ndcg10": long_dense["nDCG@10"],
                "gap_bm25_minus_dense": round(long_bm25["nDCG@10"] - long_dense["nDCG@10"], 6),
            },
        },
        "exclude_source_seeds_sensitivity": {
            "n_queries_total": len(test_queries),
            "n_queries_with_remaining_positives": len(no_seed_qrels),
            "bm25": ns_bm25,
            "dense": ns_dense,
            "hybrid": ns_hyb,
            "adaptive": ns_adap,
            "minmax_dev_tuned": ns_mm,
            "adaptive_minus_hybrid": _bootstrap_ci(pq_ns_adap, pq_ns_hyb),
            "minmax_minus_bm25": _bootstrap_ci(pq_ns_mm, pq_ns_bm25),
        },
    }


def _run_tokenizer_ablation(
    corpus_jsonl: Path,
    queries: list[QueryRecord],
    qrels: dict,
    bge_model_path: Path,
) -> dict:
    """In-memory BM25 comparison across 4 Chinese tokenization granularities."""
    from transformers import AutoTokenizer

    wp_tok = AutoTokenizer.from_pretrained(str(bge_model_path), local_files_only=True)
    docs: list[tuple[str, str]] = []
    with corpus_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                docs.append((row["doc_id"], row.get("text", "")))

    def tok_unigram(text: str) -> list[str]:
        out = [m.group(0).lower() for m in ASCII_RUN.finditer(text)]
        for m in CJK_RUN.finditer(text):
            out.extend(list(m.group(0)))
        return out

    def tok_bigram(text: str) -> list[str]:
        return [t.term for t in analyzer.analyze(text)]

    def tok_uni_bi(text: str) -> list[str]:
        out = [m.group(0).lower() for m in ASCII_RUN.finditer(text)]
        for m in CJK_RUN.finditer(text):
            s = m.group(0)
            out.extend(list(s))
            if len(s) >= 2:
                out.extend(s[i : i + 2] for i in range(len(s) - 1))
        return out

    def tok_wordpiece(text: str) -> list[str]:
        return wp_tok.tokenize(text)

    schemes = [
        ("unigram", tok_unigram),
        ("simple_bigram", tok_bigram),
        ("unigram_plus_bigram", tok_uni_bi),
        ("bge_wordpiece", tok_wordpiece),
    ]
    results: dict[str, dict] = {}
    pq_store: dict[str, dict] = {}
    n_docs = len(docs)
    k1, b = 1.2, 0.75

    for name, fn in schemes:
        t0 = time.perf_counter()
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        doc_lens = [0] * n_docs
        for docid, (_, text) in enumerate(docs):
            toks = fn(text)
            doc_lens[docid] = len(toks)
            for term, tf in Counter(toks).items():
                postings[term].append((docid, tf))
        avgdl = sum(doc_lens) / float(n_docs) if n_docs else 1.0
        rankings: dict[str, list[str]] = {}
        for q in queries:
            q_toks = fn(q.query)
            scores: defaultdict[int, float] = defaultdict(float)
            for term in q_toks:
                plist = postings.get(term)
                if not plist:
                    continue
                df = len(plist)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                for docid, tf in plist:
                    dl = doc_lens[docid]
                    scores[docid] += idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / avgdl))
            top = nsmallest(100, scores.items(), key=lambda r: (-r[1], r[0]))
            rankings[q.qid] = [docs[docid][0] for docid, _ in top]
        summary, pq = _score_summary(rankings, queries, qrels)
        summary["vocab_size"] = len(postings)
        summary["avgdl"] = round(avgdl, 2)
        summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
        results[name] = summary
        pq_store[name] = pq

    results["paired_vs_simple_bigram"] = {
        k: _bootstrap_ci(pq_store[k], pq_store["simple_bigram"])
        for k in ("unigram", "unigram_plus_bigram", "bge_wordpiece")
    }
    return results


def _evaluate_dataset_ablation_block(
    ctx: DatasetContext,
    primitives: dict,
    queries: list[QueryRecord],
    qrels: dict,
    slm_stats: dict,
    latencies: dict,
    *,
    frozen_rrf_c: float,
    frozen_w_dense: float,
    frozen_alpha_dense: float,
    frozen_slm_w: float,
    full_pool: dict[str, dict[str, int]] | None = None,
) -> tuple[dict, dict[str, dict[str, list[str]]]]:
    n_q = len(queries)
    ranks: dict[str, dict[str, list[str]]] = {}

    ranks["bm25"] = {q.qid: ctx.to_ext_list(primitives[q.qid]["bm25"], 100) for q in queries}
    ranks["bm25_b0"] = {q.qid: ctx.to_ext_list(primitives[q.qid]["bm25_b0"], 100) for q in queries}
    ranks["tfidf"] = {q.qid: ctx.to_ext_list(primitives[q.qid]["tfidf"], 100) for q in queries}
    ranks["bm25_rm3"] = {q.qid: ctx.to_ext_list(primitives[q.qid]["rm3"], 100) for q in queries}
    ranks["bm25_slm"] = {q.qid: ctx.to_ext_list(primitives[q.qid]["slm_bm25"][frozen_slm_w], 100) for q in queries}
    ranks["bm25_slm_unweighted"] = {q.qid: ctx.to_ext_list(primitives[q.qid]["slm_bm25"][1.0], 100) for q in queries}
    ranks["dense"] = {q.qid: ctx.to_ext_list(primitives[q.qid]["dense_only"], 100) for q in queries}
    ranks["dense_slm"] = {q.qid: ctx.to_ext_list(primitives[q.qid]["dense_slm_only"], 100) for q in queries}
    ranks["hybrid"] = _fuse_split(ctx, primitives, queries, method="rrf", c=60.0, w_lex=1.0, w_dense=1.0)
    ranks["hybrid_slm_sem"] = _fuse_split(
        ctx, primitives, queries, method="rrf", c=60.0, w_lex=1.0, w_dense=1.0,
        lex_key="bm25", dense_key="dense_slm_hybrid",
    )
    ranks["hybrid_slm_both"] = _fuse_split(
        ctx, primitives, queries, method="rrf", c=60.0, w_lex=1.0, w_dense=1.0,
        lex_key="slm_bm25", slm_w=frozen_slm_w, dense_key="dense_slm_hybrid",
    )
    ranks["adaptive"], vec_adap = _adaptive_split(ctx, primitives, queries)
    ranks["adaptive_slm_sem"], vec_adap_sem = _adaptive_split(
        ctx, primitives, queries, lex_key="bm25", dense_key="dense_slm_hybrid", router_feat_key="features_orig"
    )
    ranks["adaptive_slm_both"], vec_adap_both = _adaptive_split(
        ctx, primitives, queries, lex_key="slm_bm25", slm_w=frozen_slm_w,
        dense_key="dense_slm_hybrid", router_feat_key="features_orig",
    )
    ranks["adaptive_slm_router_drifted"], vec_adap_drift = _adaptive_split(
        ctx, primitives, queries, lex_key="slm_bm25", slm_w=frozen_slm_w,
        dense_key="dense_slm_hybrid", router_feat_key="features_exp",
    )
    ranks["hybrid_dev_weighted_rrf"] = _fuse_split(
        ctx, primitives, queries, method="rrf", c=frozen_rrf_c, w_lex=1.0, w_dense=frozen_w_dense
    )
    ranks["hybrid_dev_minmax"] = _fuse_split(
        ctx, primitives, queries, method="minmax", w_lex=round(1.0 - frozen_alpha_dense, 6), w_dense=frozen_alpha_dense
    )

    methods: dict[str, dict] = {}
    pqs: dict[str, dict] = {}
    vec_Meta = {
        "bm25": (0, 0.0),
        "bm25_b0": (0, 0.0),
        "tfidf": (0, 0.0),
        "bm25_rm3": (0, 0.0),
        "bm25_slm": (0, 0.0),
        "bm25_slm_unweighted": (0, 0.0),
        "dense": (sum(1 for q in queries if not primitives[q.qid]["explicit"]), None),
        "dense_slm": (sum(1 for q in queries if not primitives[q.qid]["explicit"]), None),
        "hybrid": (n_q, 1.0),
        "hybrid_slm_sem": (n_q, 1.0),
        "hybrid_slm_both": (n_q, 1.0),
        "adaptive": (vec_adap, round(vec_adap / n_q, 4)),
        "adaptive_slm_sem": (vec_adap_sem, round(vec_adap_sem / n_q, 4)),
        "adaptive_slm_both": (vec_adap_both, round(vec_adap_both / n_q, 4)),
        "adaptive_slm_router_drifted": (vec_adap_drift, round(vec_adap_drift / n_q, 4)),
        "hybrid_dev_weighted_rrf": (n_q, 1.0),
        "hybrid_dev_minmax": (n_q, 1.0),
    }

    gen_lat = (slm_stats.get("single_query_latency_ms") or {})
    gen_p50 = float(gen_lat.get("p50_ms", 0.0))

    for m_name, rmap in ranks.items():
        summ, pq = _score_summary(rmap, queries, qrels, full_pool=full_pool)
        vc, vr = vec_Meta[m_name]
        summ["vector_calls"] = vc
        summ["vector_rate"] = round(vc / n_q, 4) if vr is None else vr
        if m_name in latencies:
            summ["warm_http_latency_ms"] = latencies[m_name]
        elif m_name + "_cached" in latencies:
            cached_l = latencies[m_name + "_cached"]
            summ["warm_http_cached_latency_ms"] = cached_l
            if gen_p50 > 0:
                summ["warm_http_uncached_est_p50_ms"] = round(cached_l["p50_ms"] + gen_p50, 2)
        methods[m_name] = summ
        pqs[m_name] = pq

    # Sweeps (using exact same primitives -> 0.000000 baseline drift)
    rrf_c_sweep = {}
    for c_val in (10, 30, 60, 100, 200):
        s, _ = _score_summary(_fuse_split(ctx, primitives, queries, method="rrf", c=float(c_val)), queries, qrels)
        rrf_c_sweep[str(c_val)] = s

    pool_k_sweep = {}
    for k_val in (20, 50, 100, 200):
        s, _ = _score_summary(_fuse_split(ctx, primitives, queries, method="rrf", c=60.0, pool_k=k_val), queries, qrels)
        pool_k_sweep[str(k_val)] = s

    weighted_rrf_sweep = []
    for label, wl, wd in [
        ("BM25 only (1:0)", 1.0, 0.0),
        ("w_lex=1, w_dense=0.25", 1.0, 0.25),
        ("w_lex=1, w_dense=0.5", 1.0, 0.5),
        ("w_lex=1, w_dense=0.75", 1.0, 0.75),
        ("Equal RRF (1:1)", 1.0, 1.0),
        ("w_lex=1, w_dense=1.5", 1.0, 1.5),
        ("w_lex=1, w_dense=2.0", 1.0, 2.0),
        ("w_lex=1, w_dense=3.0", 1.0, 3.0),
        ("w_lex=1, w_dense=5.0", 1.0, 5.0),
        ("Dense only (0:1)", 0.0, 1.0),
    ]:
        rmap = _fuse_split(ctx, primitives, queries, method="rrf", c=60.0, w_lex=wl, w_dense=wd)
        s, pq_w = _score_summary(rmap, queries, qrels)
        s["label"] = label
        s["w_lex"] = wl
        s["w_dense"] = wd
        s["delta_vs_equal_rrf"] = _bootstrap_ci(pq_w, pqs["hybrid"])
        weighted_rrf_sweep.append(s)

    minmax_sweep = []
    for alpha in (0.0, 0.15, 0.25, 0.5, 0.75, 0.85, 1.0):
        rmap = _fuse_split(ctx, primitives, queries, method="minmax", w_lex=round(1.0 - alpha, 6), w_dense=alpha)
        s, pq_m = _score_summary(rmap, queries, qrels)
        s["alpha_dense"] = alpha
        s["delta_vs_equal_rrf"] = _bootstrap_ci(pq_m, pqs["hybrid"])
        s["delta_vs_bm25"] = _bootstrap_ci(pq_m, pqs["bm25"])
        s["delta_vs_dense"] = _bootstrap_ci(pq_m, pqs["dense"])
        minmax_sweep.append(s)

    router_sweep = []
    for label, mc, mg in [
        ("0% (Lexical only)", 0.0, 0.0),
        ("cov<0.5 | gap<0.02", 0.5, 0.02),
        ("cov<0.6 | gap<0.05", 0.6, 0.05),
        ("cov<0.7 | gap<0.05", 0.7, 0.05),
        ("Default rules-v1 (0.7 / 0.10)", 0.7, 0.10),
        ("cov<0.7 | gap<0.15", 0.7, 0.15),
        ("cov<0.7 | gap<0.20", 0.7, 0.20),
        ("cov<0.8 | gap<0.25", 0.8, 0.25),
        ("cov<0.9 | gap<0.35", 0.9, 0.35),
        ("cov<1.0 | gap<0.50", 1.0, 0.50),
        ("100% (Fixed Hybrid)", 1.0, 1.0),
    ]:
        if label == "100% (Fixed Hybrid)":
            r_eq = ranks["hybrid"]
            vc = n_q
            r_w = ranks["hybrid_dev_weighted_rrf"]
            r_mm = ranks["hybrid_dev_minmax"]
        else:
            r_eq, vc = _adaptive_split(ctx, primitives, queries, min_cov=mc, min_gap=mg)
            r_w, _ = _adaptive_split(
                ctx, primitives, queries, min_cov=mc, min_gap=mg,
                c=frozen_rrf_c, w_lex=1.0, w_dense=frozen_w_dense,
            )
            r_mm, _ = _adaptive_split(
                ctx, primitives, queries, min_cov=mc, min_gap=mg,
                fusion_method="minmax", w_lex=round(1.0 - frozen_alpha_dense, 6), w_dense=frozen_alpha_dense,
            )
        s_eq, _ = _score_summary(r_eq, queries, qrels)
        s_w, _ = _score_summary(r_w, queries, qrels)
        s_mm, _ = _score_summary(r_mm, queries, qrels)
        router_sweep.append({
            "label": label,
            "min_vocab_coverage": mc,
            "min_relative_gap": mg,
            "vector_calls": vc,
            "vector_rate": round(vc / n_q, 4),
            "equal_rrf_ndcg10": s_eq["nDCG@10"],
            "equal_rrf_recall10": s_eq["Recall@10"],
            "dev_weighted_rrf_ndcg10": s_w["nDCG@10"],
            "dev_minmax_ndcg10": s_mm["nDCG@10"],
        })

    oracle_bm25_hyb = statistics.fmean(
        max(pqs["bm25"][q.qid]["nDCG@10"], pqs["hybrid"][q.qid]["nDCG@10"]) for q in queries
    )
    oracle_three = statistics.fmean(
        max(pqs["bm25"][q.qid]["nDCG@10"], pqs["dense"][q.qid]["nDCG@10"], pqs["hybrid"][q.qid]["nDCG@10"])
        for q in queries
    )

    paired = {
        "bm25_b0_minus_bm25": _bootstrap_ci(pqs["bm25_b0"], pqs["bm25"]),
        "tfidf_minus_bm25": _bootstrap_ci(pqs["tfidf"], pqs["bm25"]),
        "tfidf_minus_bm25_b0": _bootstrap_ci(pqs["tfidf"], pqs["bm25_b0"]),
        "rm3_minus_bm25": _bootstrap_ci(pqs["bm25_rm3"], pqs["bm25"]),
        "bm25_slm_minus_bm25": _bootstrap_ci(pqs["bm25_slm"], pqs["bm25"]),
        "bm25_slm_damped_minus_unweighted": _bootstrap_ci(pqs["bm25_slm"], pqs["bm25_slm_unweighted"]),
        "dense_slm_minus_dense": _bootstrap_ci(pqs["dense_slm"], pqs["dense"]),
        "hybrid_slm_sem_minus_hybrid": _bootstrap_ci(pqs["hybrid_slm_sem"], pqs["hybrid"]),
        "hybrid_slm_both_minus_hybrid": _bootstrap_ci(pqs["hybrid_slm_both"], pqs["hybrid"]),
        "adaptive_slm_sem_minus_adaptive": _bootstrap_ci(pqs["adaptive_slm_sem"], pqs["adaptive"]),
        "adaptive_slm_both_minus_adaptive": _bootstrap_ci(pqs["adaptive_slm_both"], pqs["adaptive"]),
        "adaptive_minus_hybrid": _bootstrap_ci(pqs["adaptive"], pqs["hybrid"]),
        "dev_weighted_rrf_minus_hybrid": _bootstrap_ci(pqs["hybrid_dev_weighted_rrf"], pqs["hybrid"]),
        "dev_weighted_rrf_minus_bm25": _bootstrap_ci(pqs["hybrid_dev_weighted_rrf"], pqs["bm25"]),
        "dev_weighted_rrf_minus_dense": _bootstrap_ci(pqs["hybrid_dev_weighted_rrf"], pqs["dense"]),
        "dev_minmax_minus_hybrid": _bootstrap_ci(pqs["hybrid_dev_minmax"], pqs["hybrid"]),
        "dev_minmax_minus_bm25": _bootstrap_ci(pqs["hybrid_dev_minmax"], pqs["bm25"]),
        "dev_minmax_minus_dense": _bootstrap_ci(pqs["hybrid_dev_minmax"], pqs["dense"]),
    }

    block = {
        "n_queries": n_q,
        "slm_info": slm_stats,
        "dev_selected_hyperparameters": {
            "rrf_c": frozen_rrf_c,
            "w_dense": frozen_w_dense,
            "alpha_dense": frozen_alpha_dense,
            "slm_term_weight": frozen_slm_w,
        },
        "warm_interleaved_latencies_ms": latencies,
        "methods": methods,
        "paired_bootstrap_ndcg10": paired,
        "fusion_ablation": {
            "rrf_c_sweep": rrf_c_sweep,
            "pool_k_sweep": pool_k_sweep,
            "weighted_rrf_sweep": weighted_rrf_sweep,
            "minmax_fusion_sweep": minmax_sweep,
        },
        "router_threshold_sweep": router_sweep,
        "oracle_upper_bounds_ndcg10": {
            "bm25_or_equal_hybrid": round(oracle_bm25_hyb, 6),
            "bm25_or_dense_or_hybrid": round(oracle_three, 6),
        },
    }
    return block, ranks


def _select_hyperparams_on_dev(ctx: DatasetContext, primitives: dict, queries: list[QueryRecord], qrels: dict) -> dict:
    best_c = max(
        (10.0, 30.0, 60.0, 100.0),
        key=lambda c: _score_summary(_fuse_split(ctx, primitives, queries, method="rrf", c=c), queries, qrels)[0]["nDCG@10"],
    )
    best_w = max(
        (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
        key=lambda w: _score_summary(_fuse_split(ctx, primitives, queries, method="rrf", c=best_c, w_lex=1.0, w_dense=w), queries, qrels)[0]["nDCG@10"],
    )
    best_alpha = max(
        (0.15, 0.25, 0.5, 0.75, 0.85),
        key=lambda a: _score_summary(_fuse_split(ctx, primitives, queries, method="minmax", w_lex=round(1.0 - a, 6), w_dense=a), queries, qrels)[0]["nDCG@10"],
    )
    slm_w_scores = {}
    for sw in (0.2, 0.35, 0.5, 1.0):
        rmap = {q.qid: ctx.to_ext_list(primitives[q.qid]["slm_bm25"][sw], 100) for q in queries}
        slm_w_scores[str(sw)] = _score_summary(rmap, queries, qrels)[0]["nDCG@10"]
    best_slm_w = max((0.2, 0.35, 0.5, 1.0), key=lambda sw: slm_w_scores[str(sw)])
    return {
        "selected_rrf_c": best_c,
        "selected_w_dense": best_w,
        "selected_alpha_dense": best_alpha,
        "selected_slm_weight": best_slm_w,
        "dev_slm_weight_ndcg10": slm_w_scores,
    }


def _run_bm25_k1_b_grid(ctx: DatasetContext, queries: list[QueryRecord], qrels: dict) -> list[dict]:
    rows = []
    for k1 in (0.6, 1.2, 2.0):
        for b in (0.0, 0.25, 0.5, 0.75, 1.0):
            rmap = {}
            for q in queries:
                parsed = parser.parse(q.query)
                explicit = bool(parsed.get("explicit_constraints", False))
                terms = [tok.term for raw in parsed["terms"] for tok in analyzer.analyze(raw)]
                cand = scorers.boolean_docs(ctx.reader, parsed["ast"], analyzer.analyze) if explicit else None
                ranked = _bm25_custom_topk(ctx.reader, terms, 100, k1=k1, b=b, candidate_docs=cand)
                rmap[q.qid] = ctx.to_ext_list(ranked, 100)
            s, _ = _score_summary(rmap, queries, qrels)
            rows.append({"k1": k1, "b": b, **s})
    return rows


def _load_paths_config(args: argparse.Namespace) -> dict:
    if args.paths_config is not None:
        cfg = json.loads(args.paths_config.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError("--paths-config must be a JSON object")
        return cfg
    data_root = args.data_root
    art_root = args.artifacts_root
    return {
        "model_path": str(args.model_path),
        "qdrant_small_url": args.qdrant_small_url,
        "qdrant_8m_url": args.qdrant_8m_url,
        "news20k": {
            "endpoint": args.news_endpoint,
            "compact_dir": str(art_root / "news20k/compact"),
            "vector_manifest": str(art_root / "news20k/vector/vector_manifest.json"),
            "corpus": str(data_root / "news20k/corpus.jsonl"),
            "source_supported": str(data_root / "news20k/selected-200.source-supported.jsonl"),
            "dev_queries": str(data_root / "news20k/dev.queries.tsv"),
            "test_queries": str(data_root / "news20k/test.queries.tsv"),
            "dev_qrels": str(data_root / "news20k/dev.qrels.tsv"),
            "test_qrels": str(data_root / "news20k/test.qrels.tsv"),
            "judgments": str(data_root / "news20k/judgments.jsonl"),
        },
        "mini100k": {
            "endpoint": args.mini_endpoint,
            "compact_dir": str(art_root / "dureader-mini100k-v1/compact"),
            "vector_manifest": str(art_root / "dureader-mini100k-v1/vector/vector_manifest.json"),
            "corpus": str(data_root / "dureader-mini-100k-v1/corpus.jsonl"),
            "train_queries": str(data_root / "dureader-mini-100k-v1/queries.train.jsonl"),
            "dev_queries": str(data_root / "dureader-mini-100k-v1/queries.dev.jsonl"),
            "train_qrels": str(data_root / "dureader-mini-100k-v1/qrels.train.tsv"),
            "dev_qrels": str(data_root / "dureader-mini-100k-v1/qrels.dev.tsv"),
        },
        "official8m": {
            "endpoint": args.official_endpoint,
            "compact_dir": str(art_root / "official/compact"),
            "vector_manifest": str(art_root / "official/vector/vector_manifest.json"),
            "test_queries": str(data_root / "official-dev-frozen-splits/queries.test.jsonl"),
            "test_qrels": str(data_root / "official-dev-frozen-splits/qrels.test.tsv"),
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slm-cache", type=Path, required=True)
    ap.add_argument("--slm-stats", type=Path, required=True)
    ap.add_argument("--paths-config", type=Path, default=None,
                    help="Optional JSON mapping dataset corpus/queries/qrels/index/model paths")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    ap.add_argument("--model-path", type=Path, default=Path("models/bge-small-zh-v1.5"))
    ap.add_argument("--qdrant-small-url", default="http://127.0.0.1:16333")
    ap.add_argument("--qdrant-8m-url", default="http://127.0.0.1:26333")
    ap.add_argument("--news-endpoint", default="http://127.0.0.1:18180")
    ap.add_argument("--mini-endpoint", default="http://127.0.0.1:18181")
    ap.add_argument("--official-endpoint", default="http://127.0.0.1:18086")
    ap.add_argument("--out-ablations", type=Path, default=Path("docs/experiments/ablations-summary.json"))
    ap.add_argument("--out-audits", type=Path, default=Path("docs/experiments/methodology-audits.json"))
    ap.add_argument("--refresh-latencies-only", action="store_true",
                    help="Only re-measure warm interleaved HTTP latencies and update --out-ablations in place")
    args = ap.parse_args(argv)
    paths = _load_paths_config(args)

    if args.refresh_latencies_only:
        payload = json.loads(args.out_ablations.read_text(encoding="utf-8"))
        slm_stats_all = json.loads(args.slm_stats.read_text(encoding="utf-8"))["splits"]
        specs = [
            ("news20k_test", paths["news20k"]["endpoint"], Path(paths["news20k"]["test_queries"])),
            ("mini100k_dev", paths["mini100k"]["endpoint"], Path(paths["mini100k"]["dev_queries"])),
            ("official8m_holdout", paths["official8m"]["endpoint"], Path(paths["official8m"]["test_queries"])),
        ]
        for key, origin, qpath in specs:
            qs = load_queries(qpath)
            lat = _measure_interleaved_http_latencies(origin, qs, sample_n=64)
            ds_block = payload["datasets"][key]
            ds_block["warm_interleaved_latencies_ms"] = lat
            gen_p50 = float(((slm_stats_all.get(key) or {}).get("single_query_latency_ms") or {}).get("p50_ms", 0.0))
            for m_name, summ in ds_block["methods"].items():
                if m_name in lat:
                    summ["warm_http_latency_ms"] = lat[m_name]
                elif m_name + "_cached" in lat:
                    summ["warm_http_cached_latency_ms"] = lat[m_name + "_cached"]
                    if gen_p50 > 0:
                        summ["warm_http_uncached_est_p50_ms"] = round(lat[m_name + "_cached"]["p50_ms"] + gen_p50, 2)
            print(f"[{key}] refreshed warm HTTP latencies (TCP_NODELAY): bm25 p50={lat['bm25']['p50_ms']}ms, dense p50={lat['dense']['p50_ms']}ms", flush=True)
        args.out_ablations.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0

    slm_stats_all = json.loads(args.slm_stats.read_text(encoding="utf-8"))["splits"]
    slm = SLMExpander(cache_path=args.slm_cache, term_weight=0.35)
    model_path = Path(paths["model_path"])

    # 1. Load datasets & contexts
    print("=== Initializing news20k context ===", flush=True)
    news_cfg = paths["news20k"]
    ctx_news = DatasetContext(
        "news20k",
        Path(news_cfg["compact_dir"]),
        Path(news_cfg["vector_manifest"]),
        paths["qdrant_small_url"],
        model_path,
        hnsw_ef=256,
    )
    news_dev_q = load_queries(Path(news_cfg["dev_queries"]))
    news_test_q = load_queries(Path(news_cfg["test_queries"]))
    news_dev_qrels = load_qrels(Path(news_cfg["dev_qrels"]))
    news_test_qrels = load_qrels(Path(news_cfg["test_qrels"]))
    news_full_pool = _load_full_judgments(Path(news_cfg["judgments"]))

    prim_news_dev = _collect_split_primitives(ctx_news, news_dev_q, slm)
    news_dev_sel = _select_hyperparams_on_dev(ctx_news, prim_news_dev, news_dev_q, news_dev_qrels)
    print("News20k Dev selected:", news_dev_sel, flush=True)

    prim_news_test = _collect_split_primitives(ctx_news, news_test_q, slm)
    lat_news = _measure_interleaved_http_latencies(news_cfg["endpoint"], news_test_q, sample_n=64)
    block_news, ranks_news = _evaluate_dataset_ablation_block(
        ctx_news,
        prim_news_test,
        news_test_q,
        news_test_qrels,
        slm_stats_all["news20k_test"],
        lat_news,
        frozen_rrf_c=news_dev_sel["selected_rrf_c"],
        frozen_w_dense=news_dev_sel["selected_w_dense"],
        frozen_alpha_dense=news_dev_sel["selected_alpha_dense"],
        frozen_slm_w=0.35,  # unified damped SLM weight validated on dev
        full_pool=news_full_pool,
    )
    block_news["dev_selection_receipt"] = news_dev_sel

    print("=== Initializing mini100k context ===", flush=True)
    mini_cfg = paths["mini100k"]
    ctx_mini = DatasetContext(
        "mini100k",
        Path(mini_cfg["compact_dir"]),
        Path(mini_cfg["vector_manifest"]),
        paths["qdrant_small_url"],
        model_path,
        hnsw_ef=256,
    )
    mini_train_q = load_queries(Path(mini_cfg["train_queries"]))
    mini_dev_q = load_queries(Path(mini_cfg["dev_queries"]))
    mini_train_qrels = load_qrels(Path(mini_cfg["train_qrels"]))
    mini_dev_qrels = load_qrels(Path(mini_cfg["dev_qrels"]))

    prim_mini_train = _collect_split_primitives(ctx_mini, mini_train_q, slm)
    mini_train_sel = _select_hyperparams_on_dev(ctx_mini, prim_mini_train, mini_train_q, mini_train_qrels)
    print("Mini100k Train selected:", mini_train_sel, flush=True)

    prim_mini_dev = _collect_split_primitives(ctx_mini, mini_dev_q, slm)
    lat_mini = _measure_interleaved_http_latencies(mini_cfg["endpoint"], mini_dev_q, sample_n=64)
    block_mini, _ = _evaluate_dataset_ablation_block(
        ctx_mini,
        prim_mini_dev,
        mini_dev_q,
        mini_dev_qrels,
        slm_stats_all["mini100k_dev"],
        lat_mini,
        frozen_rrf_c=mini_train_sel["selected_rrf_c"],
        frozen_w_dense=mini_train_sel["selected_w_dense"],
        frozen_alpha_dense=mini_train_sel["selected_alpha_dense"],
        frozen_slm_w=0.35,
    )
    block_mini["train_selection_receipt"] = mini_train_sel

    print("=== Initializing official8m context ===", flush=True)
    off_cfg = paths["official8m"]
    ctx_off = DatasetContext(
        "official8m",
        Path(off_cfg["compact_dir"]),
        Path(off_cfg["vector_manifest"]),
        paths["qdrant_8m_url"],
        model_path,
        hnsw_ef=256,
    )
    off_test_q = load_queries(Path(off_cfg["test_queries"]))
    off_test_qrels = load_qrels(Path(off_cfg["test_qrels"]))

    prim_off_test = _collect_split_primitives(ctx_off, off_test_q, slm)
    lat_off = _measure_interleaved_http_latencies(off_cfg["endpoint"], off_test_q, sample_n=64)
    # Zero-shot transfer of DuReader hyperparameters onto 8M holdout!
    block_off, _ = _evaluate_dataset_ablation_block(
        ctx_off,
        prim_off_test,
        off_test_q,
        off_test_qrels,
        slm_stats_all["official8m_holdout"],
        lat_off,
        frozen_rrf_c=mini_train_sel["selected_rrf_c"],
        frozen_w_dense=mini_train_sel["selected_w_dense"],
        frozen_alpha_dense=mini_train_sel["selected_alpha_dense"],
        frozen_slm_w=0.35,
    )
    block_off["transferred_from"] = "mini100k_train (n=172)"

    ablations_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reproduction_script": "scripts/run_rigorous_ablations.py",
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "datasets": {
            "news20k_test": block_news,
            "mini100k_dev": block_mini,
            "official8m_holdout": block_off,
        },
    }
    args.out_ablations.parent.mkdir(parents=True, exist_ok=True)
    args.out_ablations.write_text(json.dumps(ablations_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved 3-scale ablations to {args.out_ablations}", flush=True)

    # 2. Run supplementary deep methodological audits
    print("=== Running truncation, seed exclusion, BM25 (k1,b), and tokenizer audits ===", flush=True)
    trunc_and_seed = _run_truncation_and_seed_audit(
        Path(news_cfg["corpus"]),
        model_path,
        Path(news_cfg["source_supported"]),
        news_test_q,
        news_test_qrels,
        ranks_news["bm25"],
        ranks_news["dense"],
        ranks_news["hybrid"],
        ranks_news["adaptive"],
        ranks_news["hybrid_dev_minmax"],
    )
    bm25_grid_news = _run_bm25_k1_b_grid(ctx_news, news_test_q, news_test_qrels)
    bm25_grid_mini = _run_bm25_k1_b_grid(ctx_mini, mini_dev_q, mini_dev_qrels)
    tok_news = _run_tokenizer_ablation(
        Path(news_cfg["corpus"]),
        news_test_q,
        news_test_qrels,
        model_path,
    )
    tok_mini = _run_tokenizer_ablation(
        Path(mini_cfg["corpus"]),
        mini_dev_q,
        mini_dev_qrels,
        model_path,
    )

    audits_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reproduction_script": "scripts/run_rigorous_ablations.py",
        "news20k_truncation_and_seed_audit": trunc_and_seed,
        "bm25_k1_b_grid": {
            "news20k_test": bm25_grid_news,
            "mini100k_dev": bm25_grid_mini,
        },
        "tokenizer_granularity_ablation": {
            "news20k_test": tok_news,
            "mini100k_dev": tok_mini,
        },
    }
    args.out_audits.parent.mkdir(parents=True, exist_ok=True)
    args.out_audits.write_text(json.dumps(audits_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved methodology audits to {args.out_audits}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
