"""在线混合检索引擎：parse -> BM25/TF-IDF -> router -> 可选向量召回 -> RRF/Min-Max 融合。

真实模型/数据库通过 contracts.retrieval 注入；词法模式不需要向量依赖。
支持：
- 四种检索模式：lexical / dense / hybrid / adaptive
- 查询扩写：RM3（词法伪相关反馈）与可选 SLM（全模式支持，阻尼权重防止词法漂移）
- 可配置融合：等权/非对称加权 RRF 与保序正下界线性 Min-Max 插值
- 动态命中窗口摘要（KWIC）与原词/短语/扩展词分层高亮
- O(1) / O(log N) 跨八百万级语料的全文反查
"""

from collections import OrderedDict
from dataclasses import asdict
from heapq import nsmallest
import math
from pathlib import Path
import threading
import time

from contracts import analyzer
from contracts.api import ApiError, ResultItem, RoutingInfo, SearchRequest, SearchResponse
from contracts.reader import IndexReader
from contracts.retrieval import (
    RetrievalConfig, RetrievalUnavailable, TextEncoder, VectorReader,
    check_alignment, valid_query_encoder_runtime, validate_vector,
)

from . import parser, scorers
from .docid_map import DiskDocIdMap, map_path_for
from .expanders import EXPANDERS, SLMExpander
from .fusion import minmax_fusion, rrf
from .highlight import build_highlights
from .router import QueryFeatures, RouteDecision, Router, RuleRouter, router_identity

SNIPPET_LEN = 220
DOCID_CACHE_MAX = 8192
_SNIPPET_BREAK_CHARS = frozenset("\n\r。！？?!；;，, ")


def _positive_phrases(node: dict | None, negated: bool = False) -> list[str]:
    if not isinstance(node, dict):
        return []
    op = node.get("op")
    if op == "phrase":
        return [] if negated else [node["value"]]
    if op == "term":
        return []
    if op == "not":
        return _positive_phrases(node.get("child"), not negated)
    out: list[str] = []
    for child in node.get("children", ()):
        out.extend(_positive_phrases(child, negated))
    return out


def _select_snippet_window(text: str, highlights: list) -> tuple[str, int]:
    """Select a clean context window around the earliest highlight when beyond the prefix."""
    if len(text) <= SNIPPET_LEN or not highlights:
        return text[:SNIPPET_LEN], 0
    first_start = highlights[0].start
    if first_start < SNIPPET_LEN - 24:
        return text[:SNIPPET_LEN], 0
    raw_start = max(0, first_start - 56)
    limit_snap = min(len(text), max(raw_start, first_start - 12))
    snapped = raw_start
    for pos in range(raw_start, limit_snap):
        if text[pos] in _SNIPPET_BREAK_CHARS:
            snapped = pos + 1
            if pos - raw_start >= 16:
                break
    while snapped < first_start and text[snapped].isspace():
        snapped += 1
    max_start = max(0, len(text) - SNIPPET_LEN)
    start = min(snapped, max_start)
    return text[start : start + SNIPPET_LEN], start


class SearchEngine:
    def __init__(
        self,
        reader: IndexReader,
        encoder: TextEncoder | None = None,
        vectors: VectorReader | None = None,
        config: RetrievalConfig | None = None,
        router: Router | None = None,
        *,
        slm_expander: SLMExpander | None = None,
        docid_map_dir: Path | None = None,
    ):
        self.reader = reader
        self.encoder = encoder
        self.vectors = vectors
        self.config = config or RetrievalConfig()
        if (encoder is None) != (vectors is None):
            raise ValueError("encoder 与 vectors 必须同时提供或同时省略")
        if vectors is not None:
            check_alignment(reader, vectors, encoder)
        runtime = getattr(encoder, "query_encoder_runtime", None)
        self._query_encoder_runtime = dict(runtime) if valid_query_encoder_runtime(runtime) else None
        self.router = RuleRouter(self.config) if router is None else router
        self.policy = router_identity(self.router)
        check_binding = getattr(self.router, "check_binding", None)
        if callable(check_binding):
            check_binding(reader, self.config)
        self.slm_expander = slm_expander
        self._docid_cache: OrderedDict[str, int] = OrderedDict()
        self._docid_lock = threading.Lock()
        self._docid_map_dir = docid_map_dir
        self._disk_docid_map: DiskDocIdMap | None | bool = None

    def _get_disk_docid_map(self) -> DiskDocIdMap | None:
        if self._disk_docid_map is False:
            return None
        if isinstance(self._disk_docid_map, DiskDocIdMap):
            return self._disk_docid_map
        with self._docid_lock:
            if self._disk_docid_map is False:
                return None
            if isinstance(self._disk_docid_map, DiskDocIdMap):
                return self._disk_docid_map
            try:
                dataset = (self.reader.manifest() or {}).get("dataset", "")
                candidate = map_path_for(dataset, self.reader.n_docs, self._docid_map_dir)
                if candidate.is_file():
                    self._disk_docid_map = DiskDocIdMap(candidate, self.reader.n_docs)
                    return self._disk_docid_map
            except Exception:
                pass
            self._disk_docid_map = False
            return None

    def _remember_docid(self, doc_id: str, docid: int) -> None:
        with self._docid_lock:
            self._docid_cache[doc_id] = docid
            self._docid_cache.move_to_end(doc_id)
            while len(self._docid_cache) > DOCID_CACHE_MAX:
                self._docid_cache.popitem(last=False)

    def _load_doc_text(self, docid: int):
        document_text = getattr(self.reader, "document_text", None)
        return document_text(docid) if callable(document_text) else self.reader.doc(docid)

    def _verify_candidate_docid(self, doc_id: str, candidate: int) -> int | None:
        if type(candidate) is not int or not 0 <= candidate < self.reader.n_docs:
            return None
        try:
            external = getattr(self.reader, "external_doc_id", None)
            actual = external(candidate) if callable(external) else self._load_doc_text(candidate).doc_id
            if actual == doc_id:
                self._remember_docid(doc_id, candidate)
                return candidate
        except Exception:
            return None
        return None

    def _resolve_internal_docid(self, doc_id: str, internal_hint: int | None = None) -> int | None:
        if not isinstance(doc_id, str) or not doc_id:
            return None
        if internal_hint is not None:
            verified = self._verify_candidate_docid(doc_id, internal_hint)
            if verified is not None:
                return verified
        with self._docid_lock:
            cached = self._docid_cache.get(doc_id)
            if cached is not None:
                self._docid_cache.move_to_end(doc_id)
                return cached
        # Fast O(1) guess for sequential crawl-NNNNNN IDs (news20k)
        if doc_id.startswith("crawl-") and doc_id[6:].isdigit():
            verified = self._verify_candidate_docid(doc_id, int(doc_id[6:]) - 1)
            if verified is not None:
                return verified
        # Fast O(log N) on-disk binary search map for large compact corpora (100k, 8M)
        disk_map = self._get_disk_docid_map()
        if disk_map is not None:
            for cand in disk_map.candidates(doc_id):
                verified = self._verify_candidate_docid(doc_id, cand)
                if verified is not None:
                    return verified
        # Bounded fallback scan for small/medium corpora without a sidecar map
        if self.reader.n_docs <= 120_000:
            external = getattr(self.reader, "external_doc_id", None)
            for idx in range(self.reader.n_docs):
                try:
                    ext = external(idx) if callable(external) else self.reader.doc(idx).doc_id
                except Exception:
                    continue
                if ext == doc_id:
                    self._remember_docid(doc_id, idx)
                    return idx
        return None

    def get_document(
        self,
        doc_id: str,
        query: str = "",
        *,
        internal_id: int | None = None,
        expander: str = "none",
    ) -> dict | None:
        """Fetch full document text and optional query/expansion highlights for the web reader."""
        internal = self._resolve_internal_docid(doc_id, internal_hint=internal_id)
        if internal is None:
            return None
        doc = self._load_doc_text(internal)
        terms: set[str] = set()
        exp_terms: set[str] = set()
        phrases: list[str] = []
        if isinstance(query, str) and query.strip():
            explicit = False
            ordered_terms: list[str] = []
            try:
                parsed = parser.parse(query)
                explicit = bool(parsed.get("explicit_constraints", False))
                ordered_terms = [token.term for raw in parsed["terms"] for token in analyzer.analyze(raw)]
                terms = set(ordered_terms)
                phrases = _positive_phrases(parsed.get("ast"))
            except Exception:
                ordered_terms = [token.term for token in analyzer.analyze(query)]
                terms = set(ordered_terms)
            if not explicit and expander in ("rm3", "slm"):
                try:
                    if expander == "slm" and self.slm_expander is not None:
                        exp_items, _ = self.slm_expander.expand_with_phrase(self.reader, query, ordered_terms)
                    elif expander == "rm3":
                        exp_items = EXPANDERS["rm3"](self.reader, query, ordered_terms)
                    else:
                        exp_items = []
                    exp_terms = {item["term"] for item in exp_items}
                except Exception:
                    exp_terms = set()
        highlights = (
            [h.to_dict() for h in build_highlights(doc, terms, exp_terms, phrases)]
            if (terms or exp_terms or phrases)
            else []
        )
        return {
            "doc_id": doc.doc_id,
            "internal_id": internal,
            "title": doc.title,
            "text": doc.text,
            "char_count": len(doc.text),
            "highlights": highlights,
        }

    def info(self) -> dict:
        """能力与配置回显，不把尚未实现的后端宣称为可用。"""
        manifest = self.reader.manifest()
        vector = self.vectors.manifest() if self.vectors is not None else None
        if vector is not None:
            vector_identity = vector.to_dict()
            search_config = getattr(self.vectors, "search_config", None)
            vector_identity["search"] = (dict(search_config)
                                         if isinstance(search_config, dict) else None)
        else:
            vector_identity = None
        config_echo = {**asdict(self.config),
                       "policy_version": self.policy["policy_version"]}
        runtime_info = getattr(self.reader, "runtime_info", None)
        index_runtime = runtime_info() if callable(runtime_info) else None
        return {
            "vector_ready": self.vectors is not None,
            "slm_ready": self.slm_expander is not None,
            "config": config_echo,
            "vector_manifest": vector.to_dict() if vector is not None else None,
            "index_identity": {
                "dataset": manifest["dataset"],
                "n_docs": manifest["n_docs"],
                "schema_version": manifest["schema_version"],
                "analyzer_hash": manifest["analyzer"]["config_hash"],
                "corpus_sha256": vector.corpus_sha256 if vector is not None else None,
                "bm25": manifest.get("bm25"),
            },
            "vector_identity": vector_identity,
            **({"query_encoder_runtime": dict(self._query_encoder_runtime)}
               if self._query_encoder_runtime is not None else {}),
            "search_config": {
                "candidate_k": self.config.candidate_k,
                "rrf_c": self.config.rrf_c,
            },
            "policy": dict(self.policy),
            **({"index_runtime": index_runtime} if index_runtime is not None else {}),
        }

    def _decide(self, features: QueryFeatures) -> RouteDecision:
        decision = self.router.decide(features)
        if (not isinstance(decision, RouteDecision)
                or type(decision.use_vector) is not bool
                or not isinstance(decision.reason, str) or not decision.reason):
            raise ValueError("路由策略 decide 必须返回 use_vector 布尔值与非空 reason 的 RouteDecision")
        return decision

    def _features(self, explicit: bool, terms: list, ranked: list) -> QueryFeatures:
        unique_terms = set(terms)
        coverage = (sum(self.reader.df(t) > 0 for t in unique_terms) / len(unique_terms)
                    if unique_terms else 0.0)
        gap = ((ranked[0][1] - ranked[1][1]) / max(abs(ranked[0][1]), 1e-12)
               if len(ranked) >= 2 else None)
        statistics = {}
        if self.policy["requires_statistics"]:
            statistics = self.router.statistics(self.reader, tuple(terms), tuple(ranked))
            if not isinstance(statistics, dict):
                raise ValueError("路由策略 statistics 必须返回 dict")
        return QueryFeatures(explicit, len(unique_terms), coverage, len(ranked), gap,
                             statistics)

    def _vector_search(self, query: str, timings: dict) -> tuple[list[tuple[int, float]], dict[int, str]]:
        if self.encoder is None or self.vectors is None:
            raise RetrievalUnavailable("未配置编码器与向量库")
        start = time.perf_counter()
        try:
            vector = self.encoder.encode_query(query)
            validate_vector(vector, self.encoder.spec)
        except ValueError as error:
            raise RetrievalUnavailable(f"查询编码器违反向量契约: {error}") from error
        finally:
            timings["encode"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        try:
            hits = self.vectors.search(vector, self.config.candidate_k)
            if len(hits) > self.config.candidate_k or len({h.docid for h in hits}) != len(hits):
                raise ValueError("向量结果数量超限或 docid 重复")
            for hit in hits:
                if type(hit.docid) is not int or not 0 <= hit.docid < self.reader.n_docs:
                    raise ValueError("向量结果包含未知 docid")
                if not math.isfinite(hit.score) or not -1.0001 <= hit.score <= 1.0001:
                    raise ValueError("向量结果不是合法 cosine 分数")
            ranked = sorted(((h.docid, h.score) for h in hits), key=lambda row: (-row[1], row[0]))
            return ranked, {hit.docid: hit.doc_id for hit in hits}
        except ValueError as error:
            raise RetrievalUnavailable(f"向量后端违反契约: {error}") from error
        finally:
            timings["vector"] = (time.perf_counter() - start) * 1000

    def _expand(self, req: SearchRequest, terms: list[str]) -> tuple[list[dict], str]:
        if req.expander == "none":
            return [], ""
        if req.expander == "slm":
            if self.slm_expander is not None:
                return self.slm_expander.expand_with_phrase(self.reader, req.query, terms)
            return EXPANDERS["slm"](self.reader, req.query, terms), ""
        return EXPANDERS[req.expander](self.reader, req.query, terms), ""

    def search(self, req: SearchRequest) -> SearchResponse:
        t0 = time.perf_counter()
        timings = {name: 0.0 for name in ("lexical", "router", "encode", "vector", "fusion")}
        if req.mode != "lexical" and req.offset + req.k > self.config.candidate_k:
            raise ApiError("非 lexical 模式 offset + k 不得超过服务 candidate_k")
        parsed = parser.parse(req.query)  # 语法错误必须报 400，不能静默放松约束
        explicit = parsed.get("explicit_constraints", False)
        if explicit and req.mode == "dense":
            raise ApiError("dense 模式无法保证显式词法约束，请使用 lexical、hybrid 或 adaptive")
        terms = [token.term for raw in parsed["terms"] for token in analyzer.analyze(raw)]
        positive_phrases = _positive_phrases(parsed.get("ast")) if explicit else []
        candidate_docs = None
        if explicit:
            candidate_docs = scorers.boolean_docs(self.reader, parsed["ast"], analyzer.analyze)
        if explicit and req.expander != "none":
            raise ApiError("显式布尔/短语约束不支持 query expansion")

        expanded, slm_phrase = self._expand(req, terms)
        expanded_terms = [item["term"] for item in expanded]
        scoring_terms = terms + expanded_terms
        term_weights = {term: 1.0 for term in terms}
        term_weights.update({item["term"]: float(item["w"]) for item in expanded})

        ranked = []
        base_lexical_for_router = None
        if req.mode != "dense":
            start = time.perf_counter()
            limit = max(req.offset + req.k + 1, self.config.candidate_k) if req.mode == "lexical" else self.config.candidate_k
            if candidate_docs:
                scores = scorers.SCORERS[req.scorer](self.reader, scoring_terms,
                                                     candidate_docs=candidate_docs,
                                                     term_weights=term_weights)
                scores = {docid: scores.get(docid, 0.0) for docid in candidate_docs}
                ranked = nsmallest(limit, scores.items(), key=lambda row: (-row[1], row[0]))
            else:
                ranked = scorers.topk(req.scorer, self.reader, scoring_terms, limit,
                                      candidate_docs=candidate_docs,
                                      term_weights=term_weights, selector=nsmallest)
                # Keep router features anchored on unexpanded query terms when SLM is active
                if req.mode == "adaptive" and expanded_terms and not explicit:
                    base_lexical_for_router = scorers.topk(
                        req.scorer, self.reader, terms, min(limit, self.config.candidate_k),
                        selector=nsmallest,
                    )
            timings["lexical"] = (time.perf_counter() - start) * 1000
        if req.mode != "lexical":
            ranked = ranked[:self.config.candidate_k]

        reason = f"forced_{req.mode}"
        use_vector = req.mode in ("dense", "hybrid")
        features_echo = None
        df_fn = getattr(self.reader, "df", None)
        if req.mode != "dense" and callable(df_fn):
            probe_ranked = base_lexical_for_router if base_lexical_for_router is not None else ranked
            unique_orig = set(terms)
            cov_val = (sum(df_fn(t) > 0 for t in unique_orig) / len(unique_orig)
                       if unique_orig else 0.0)
            gap_val = ((probe_ranked[0][1] - probe_ranked[1][1]) / max(abs(probe_ranked[0][1]), 1e-12)
                       if len(probe_ranked) >= 2 else None)
            features_echo = {
                "query_term_count": len(unique_orig),
                "vocab_coverage": round(cov_val, 4),
                "lexical_hits": len(probe_ranked),
                "relative_gap": round(gap_val, 4) if gap_val is not None else None,
                "min_vocab_coverage": self.config.min_vocab_coverage,
                "min_relative_gap": self.config.min_relative_gap,
            }
        if req.mode == "adaptive":
            start = time.perf_counter()
            if explicit:
                use_vector, reason = False, "explicit_constraints"
            else:
                probe_ranked = base_lexical_for_router if base_lexical_for_router is not None else ranked
                q_feats = self._features(explicit, terms, probe_ranked)
                decision = self._decide(q_feats)
                use_vector, reason = decision.use_vector, decision.reason
            timings["router"] = (time.perf_counter() - start) * 1000

        eff_fusion = req.fusion if req.fusion is not None else self.config.fusion
        eff_rrf_c = float(req.rrf_c) if req.rrf_c is not None else float(self.config.rrf_c)
        if req.dense_weight is not None:
            eff_dense_w = float(req.dense_weight)
        elif req.fusion == "minmax" and self.config.fusion != "minmax":
            eff_dense_w = 0.5
        else:
            eff_dense_w = float(self.config.dense_weight)

        lexical_ranked = ranked
        vector_doc_ids = {}
        executed = "lexical"
        score_kind = req.scorer
        fallback = False
        vector_used = False
        fusion_echo = None
        if use_vector:
            vector_query = f"{req.query} {slm_phrase}".strip() if slm_phrase else req.query
            try:
                dense_ranked, vector_doc_ids = self._vector_search(vector_query, timings)
                if candidate_docs is not None:
                    dense_ranked = [(docid, score) for docid, score in dense_ranked
                                    if docid in candidate_docs]
            except RetrievalUnavailable:
                if req.mode != "adaptive":
                    raise
                fallback, reason = True, "vector_unavailable"
            else:
                vector_used = True
                if req.mode == "dense":
                    ranked, executed, score_kind = dense_ranked, "dense", "cosine"
                else:
                    start = time.perf_counter()
                    if eff_fusion == "minmax":
                        w_lex = round(1.0 - eff_dense_w, 6)
                        ranked = minmax_fusion([ranked, dense_ranked], weights=[w_lex, eff_dense_w])
                        score_kind = "minmax"
                        fusion_echo = {"method": "minmax", "alpha_dense": round(eff_dense_w, 4), "w_lexical": w_lex}
                    else:
                        ranked = rrf(
                            [[d for d, _ in ranked], [d for d, _ in dense_ranked]],
                            c=eff_rrf_c,
                            weights=[1.0, eff_dense_w],
                        )
                        score_kind = "rrf"
                        fusion_echo = {"method": "rrf", "rrf_c": eff_rrf_c, "w_lexical": 1.0, "w_dense": eff_dense_w}
                    ranked = ranked[:self.config.candidate_k]
                    timings["fusion"] = (time.perf_counter() - start) * 1000
                    executed = "hybrid"

        results = []
        documents = {}
        document_text = getattr(self.reader, "document_text", None)

        def load_document(docid):
            if docid not in documents:
                documents[docid] = (document_text(docid) if callable(document_text)
                                    else self.reader.doc(docid))
            return documents[docid]

        page = ranked[req.offset:req.offset + req.k]
        if vector_used:
            try:
                for docid, _ in page:
                    if docid in vector_doc_ids and load_document(docid).doc_id != vector_doc_ids[docid]:
                        raise RetrievalUnavailable("向量结果外部 doc_id 与倒排索引不一致")
            except RetrievalUnavailable:
                if req.mode != "adaptive":
                    raise
                fallback, reason = True, "vector_unavailable"
                vector_used = False
                fusion_echo = None
                executed, score_kind = "lexical", req.scorer
                ranked = lexical_ranked
                page = ranked[req.offset:req.offset + req.k]

        orig_term_set = set(terms)
        exp_term_set = set(expanded_terms)
        for rank, (docid, score) in enumerate(page, req.offset + 1):
            doc = load_document(docid)
            self._remember_docid(doc.doc_id, docid)
            highlights = build_highlights(doc, orig_term_set, exp_term_set, positive_phrases)
            snippet_text, snippet_start = _select_snippet_window(doc.text, highlights)
            results.append(ResultItem(
                doc_id=doc.doc_id,
                rank=rank,
                score=score,
                title=doc.title,
                snippet=snippet_text,
                highlights=highlights,
                snippet_start=snippet_start,
                internal_id=docid,
            ))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        took_ms = max(1, round(elapsed_ms)) if elapsed_ms >= 0.4 else int(elapsed_ms)
        has_more = (req.offset + len(results)) < len(ranked)
        expansion_echo = None
        if req.expander != "none":
            phrase_text = slm_phrase.strip() if isinstance(slm_phrase, str) else ""
            expansion_echo = {
                "expander": req.expander,
                "phrase": phrase_text,
                "expanded_query": f"{req.query} {phrase_text}".strip() if phrase_text else req.query,
                "terms": list(expanded_terms),
            }
        routing = RoutingInfo(
            req.mode,
            executed,
            reason,
            vector_used,
            use_vector,
            fallback,
            score_kind,
            self.config.candidate_k,
            self.policy["policy_version"],
            features=features_echo,
            fusion=fusion_echo,
            expansion=expansion_echo,
            total_hits=len(ranked),
            has_more=has_more,
        )
        return SearchResponse(
            took_ms,
            parsed,
            expanded,
            results,
            routing,
            {k: round(v, 3) for k, v in timings.items()},
        )
