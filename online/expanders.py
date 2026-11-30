"""Query expansion implementations (RM3 pseudo-relevance feedback & SLM expansion).

Expansion never relaxes explicit AND/NOT or phrase constraints.
1. ``expand_rm3`` implements deterministic Relevance-Model feedback over Top-8 BM25
   documents using softmax score posteriors and Lucene IDF background suppression,
   preventing high-frequency stopword bigrams from dominating expansion.
2. ``SLMExpander`` supports deterministic JSONL cache lookup and/or live loopback
   inference against a pinned local Small Language Model service (``Qwen2.5-1.5B-Instruct``),
   with damped expansion weights to prevent BM25 query drift. When unconfigured,
   ``expand_slm`` raises ``ExpanderNotReady`` (HTTP 501).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import http.client
import json
import math
from pathlib import Path
import re
import threading
from urllib.parse import urlsplit

from contracts import analyzer
from contracts.reader import IndexReader


class ExpanderNotReady(NotImplementedError):
    pass


# 高频功能/疑问二元组：在大规模中文语料（N >= 20）伪相关反馈与扩写分词时抑制
_PRF_STOP_BIGRAMS = frozenset({
    "的是", "是在", "在一", "一个", "可以", "也是", "都是", "没有", "这个", "那个",
    "什么", "为什", "怎么", "如何", "我们", "他们", "自己", "因为", "所以", "如果",
    "但是", "而且", "以及", "进行", "通过", "或者", "其中", "已经", "需要", "能够",
})

_SPACE_RE = re.compile(r"\s+")


def normalize_query_key(query: str) -> str:
    return _SPACE_RE.sub(" ", (query or "").strip())


def expand_none(reader: IndexReader, query: str, terms: list) -> list:
    """不扩展。"""
    return []


def expand_rm3(
    reader: IndexReader,
    query: str,
    terms: list,
    *,
    fb_docs: int = 8,
    fb_terms: int = 5,
    max_weight: float = 0.45,
) -> list:
    """Return deterministic IDF-regularized RM3 feedback terms from Top-M BM25 hits."""
    if not terms:
        return []
    from .scorers import topk
    ranked = topk("bm25", reader, terms, fb_docs)
    if not ranked:
        return []

    n_docs = reader.n_docs
    max_score = ranked[0][1]
    min_score = ranked[-1][1]
    temp = max(0.35 * (max_score - min_score), 1.0)
    raw_posteriors = [math.exp((score - max_score) / temp) for _, score in ranked]
    norm_z = sum(raw_posteriors) or 1.0
    posteriors = [w / norm_z for w in raw_posteriors]

    document_text = getattr(reader, "document_text", None)
    original = set(terms)
    estimates: defaultdict[str, float] = defaultdict(float)

    for (docid, _), doc_prob in zip(ranked, posteriors):
        doc = document_text(docid) if callable(document_text) else reader.doc(docid)
        tokens = analyzer.analyze(doc.text)
        if not tokens:
            continue
        counts = Counter(token.term for token in tokens)
        denom = float(len(tokens))
        for term, count in counts.items():
            if term in original:
                continue
            if n_docs >= 20 and term in _PRF_STOP_BIGRAMS:
                continue
            df = reader.df(term)
            if df <= 0:
                continue
            if n_docs >= 20 and df > 0.45 * n_docs:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            if idf <= 0:
                continue
            estimates[term] += doc_prob * (count / denom) * idf

    if not estimates:
        return []
    top = sorted(estimates.items(), key=lambda row: (-row[1], row[0]))[:fb_terms]
    maximum = top[0][1]
    if maximum <= 0:
        return []
    return [
        {"term": term, "w": round(min(max_weight, (value / maximum) * max_weight), 6), "src": "rm3"}
        for term, value in top
        if value > 0
    ]


class SLMExpander:
    """Cached and/or loopback-served SLM query expander."""

    def __init__(
        self,
        *,
        cache_path: str | Path | None = None,
        endpoint: str | None = None,
        timeout_s: float = 4.0,
        term_weight: float = 0.35,
        max_terms: int = 12,
    ):
        if cache_path is None and not endpoint:
            raise ValueError("SLMExpander 需要至少配置 cache_path 或 endpoint")
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.endpoint = endpoint.rstrip("/") if endpoint else None
        self.timeout_s = float(timeout_s)
        self.term_weight = float(term_weight)
        self.max_terms = int(max_terms)
        self._lock = threading.Lock()
        self._cache: dict[str, str] = {}
        if self.cache_path is not None and self.cache_path.is_file():
            self._load_cache(self.cache_path)

    def _load_cache(self, path: Path) -> None:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                q = normalize_query_key(row.get("query", ""))
                exp = str(row.get("expansion", "")).strip()
                if q:
                    self._cache[q] = exp

    def expand_phrase(self, query: str) -> str:
        key = normalize_query_key(query)
        if not key:
            return ""
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        if not self.endpoint:
            raise ExpanderNotReady("当前查询未命中离线 SLM 缓存，且未配置在线 SLM 推理端点")
        parsed = urlsplit(self.endpoint)
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(parsed.hostname, parsed.port, timeout=self.timeout_s)
        body = json.dumps({"query": key}, ensure_ascii=False).encode("utf-8")
        path = (parsed.path.rstrip("/") or "") + "/expand"
        try:
            conn.request(
                "POST",
                path,
                body=body,
                headers={"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(body))},
            )
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise ExpanderNotReady(f"SLM 推理服务不可用（HTTP {resp.status}）")
            payload = json.loads(raw.decode("utf-8"))
            expansion = str(payload.get("expansion", "")).strip()
        except ExpanderNotReady:
            raise
        except Exception as error:
            raise ExpanderNotReady(f"SLM 推理服务暂不可达: {error}") from error
        finally:
            conn.close()
        with self._lock:
            self._cache[key] = expansion
        return expansion

    def expand_with_phrase(self, reader: IndexReader, query: str, terms: list) -> tuple[list[dict], str]:
        expansion = self.expand_phrase(query)
        if not expansion:
            return [], ""
        original = set(terms)
        n_docs = reader.n_docs
        seen: set[str] = set()
        items: list[dict] = []
        # Preserve raw phrase chunks for display on the first item or clean tokens
        for token in analyzer.analyze(expansion):
            term = token.term
            if term in original or term in seen:
                continue
            if n_docs >= 20 and term in _PRF_STOP_BIGRAMS:
                continue
            seen.add(term)
            items.append({"term": term, "w": round(self.term_weight, 6), "src": "slm"})
            if len(items) >= self.max_terms:
                break
        return items, expansion

    def __call__(self, reader: IndexReader, query: str, terms: list) -> list[dict]:
        items, _ = self.expand_with_phrase(reader, query, terms)
        return items


def expand_slm(reader: IndexReader, query: str, terms: list) -> list:
    """SLM expansion requires a pinned model and/or offline cache."""
    raise ExpanderNotReady("SLM 需要外部固定模型与离线缓存，当前未启用")


EXPANDERS = {"none": expand_none, "rm3": expand_rm3, "slm": expand_slm}
