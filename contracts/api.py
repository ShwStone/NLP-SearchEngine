"""接口 B：在线服务对外的 HTTP API（在线 → UI / 评测器）。

    GET  /health      -> {"status": "ok", "index": {"dataset", "n_docs", "schema_version", "analyzer_hash"}}
    GET  /index/info  -> manifest + retrieval 能力/配置
    POST /search      -> SearchRequest 进，SearchResponse 出

三条硬规则（contracts/RETRIEVAL.md）：
1. highlights 的 start/end 是 doc.text 上的字符下标，UI 只做合并与 HTML 转义；
2. 评测器只走 HTTP，不许 import 内部模块；输出 TREC run 文件；
3. 同分按 docid 升序，保证结果可复现。
"""

from dataclasses import asdict, dataclass, field
import math

API_VERSION = "2.0"
SEARCH_INSTANCE_HEADER = "X-Search-Instance"
MODES = ("lexical", "dense", "hybrid", "adaptive")
SCORERS = ("bm25", "tfidf")
EXPANDERS = ("none", "rm3", "slm")
FUSIONS = ("rrf", "minmax")


class ApiError(ValueError):
    """请求参数不合法。server 层转成 HTTP 400。"""


@dataclass(frozen=True)
class SearchRequest:
    query: str
    k: int = 10
    offset: int = 0
    scorer: str = "bm25"
    expander: str = "none"
    run_tag: str = ""

    mode: str = "lexical"     # 默认保留无向量依赖的原调用方式
    fusion: str | None = None
    rrf_c: float | None = None
    dense_weight: float | None = None

    def __post_init__(self):
        if not isinstance(self.query, str) or not self.query.strip():
            raise ApiError("query 必须是非空字符串")
        if type(self.k) is not int or not 1 <= self.k <= 200:
            raise ApiError("k 必须是 1..200 的整数")
        if type(self.offset) is not int or self.offset < 0:
            raise ApiError("offset 必须是非负整数")
        if self.scorer not in SCORERS:
            raise ApiError(f"scorer 只能是 {SCORERS}")
        if self.expander not in EXPANDERS:
            raise ApiError(f"expander 只能是 {EXPANDERS}")
        if self.mode not in MODES:
            raise ApiError(f"mode 只能是 {MODES}")
        if not isinstance(self.run_tag, str):
            raise ApiError("run_tag 必须是字符串")
        if self.mode != "lexical":
            if self.scorer != "bm25":
                raise ApiError("非 lexical 模式仅支持 scorer=bm25")
            if self.expander == "rm3":
                raise ApiError("非 lexical 模式不支持 expander=rm3（仅支持 none 或 slm）")
        if self.fusion is not None:
            if self.fusion not in FUSIONS:
                raise ApiError(f"fusion 只能是 {FUSIONS}")
            if self.mode in ("lexical", "dense"):
                raise ApiError("lexical/dense 模式不支持融合参数 fusion")
        if self.rrf_c is not None:
            if (type(self.rrf_c) is bool or not isinstance(self.rrf_c, (int, float))
                    or not math.isfinite(self.rrf_c) or not 0 < float(self.rrf_c) <= 1000.0):
                raise ApiError("rrf_c 必须是 (0, 1000] 的有限正数")
            if self.mode in ("lexical", "dense"):
                raise ApiError("lexical/dense 模式不支持 rrf_c")
        if self.dense_weight is not None:
            if (type(self.dense_weight) is bool or not isinstance(self.dense_weight, (int, float))
                    or not math.isfinite(self.dense_weight)):
                raise ApiError("dense_weight 必须是有限数值")
            if self.mode in ("lexical", "dense"):
                raise ApiError("lexical/dense 模式不支持 dense_weight")
            eff_fusion = self.fusion or "rrf"
            if eff_fusion == "minmax" and not 0.0 <= float(self.dense_weight) <= 1.0:
                raise ApiError("minmax 融合下 dense_weight 必须在 [0, 1]")
            if eff_fusion == "rrf" and not 0.0 <= float(self.dense_weight) <= 20.0:
                raise ApiError("rrf 融合下 dense_weight 必须在 [0, 20]")

    @staticmethod
    def from_dict(d: dict) -> "SearchRequest":
        if not isinstance(d, dict):
            raise ApiError("请求必须是 JSON 对象")
        unknown = set(d) - set(SearchRequest.__dataclass_fields__)
        if unknown or "query" not in d:
            raise ApiError(f"请求缺 query 或包含未知字段: {sorted(unknown)}")
        return SearchRequest(**d)


@dataclass(frozen=True)
class Highlight:
    start: int   # doc.text 字符下标（含）
    end: int     # doc.text 字符下标（不含）
    kind: str    # "original" | "expanded"

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "kind": self.kind}


@dataclass(frozen=True)
class ResultItem:
    doc_id: str
    rank: int
    score: float
    title: str
    snippet: str
    highlights: list = field(default_factory=list)
    snippet_start: int = 0
    internal_id: int | None = None

    def to_dict(self) -> dict:
        payload = {
            "doc_id": self.doc_id,
            "rank": self.rank,
            "score": round(self.score, 6),
            "title": self.title,
            "snippet": self.snippet,
            "highlights": [h.to_dict() for h in self.highlights],
        }
        if self.snippet_start:
            payload["snippet_start"] = int(self.snippet_start)
        if self.internal_id is not None:
            payload["internal_id"] = int(self.internal_id)
        return payload


@dataclass(frozen=True)
class RoutingInfo:
    requested_mode: str
    executed_mode: str
    reason: str
    vector_used: bool
    vector_attempted: bool
    fallback: bool
    score_kind: str
    candidate_k: int
    policy_version: str
    features: dict | None = None
    fusion: dict | None = None
    expansion: dict | None = None
    total_hits: int | None = None
    has_more: bool | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        for optional_key in ("features", "fusion", "expansion", "total_hits", "has_more"):
            if data.get(optional_key) is None:
                data.pop(optional_key, None)
        return data


@dataclass(frozen=True)
class SearchResponse:
    took_ms: int
    parsed: dict          # 查询解析回显，如 {"type": "terms", "terms": [...]}
    expanded: list        # [{"term": str, "w": float, "src": "rm3"|"slm"}]
    results: list         # [ResultItem]
    routing: RoutingInfo
    timings_ms: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        routing_dict = (self.routing.to_dict() if hasattr(self.routing, "to_dict")
                        else asdict(self.routing))
        return {
            "api_version": API_VERSION,
            "routing": routing_dict,
            "timings_ms": self.timings_ms,
            "took_ms": self.took_ms,
            "parsed": self.parsed,
            "expanded": self.expanded,
            "results": [r.to_dict() for r in self.results],
        }


# 给 AI 生成的 UI / 评测器做契约测试用
REQUEST_JSON_SCHEMA = {
    "type": "object",
    "required": ["query"],
    "additionalProperties": False,
    "allOf": [{
        "if": {"required": ["mode"], "properties": {"mode": {"enum": ["dense", "hybrid", "adaptive"]}}},
        "then": {"properties": {"scorer": {"const": "bm25"}, "expander": {"enum": ["none", "slm"]}}},
    }],
    "properties": {
        "query": {"type": "string", "minLength": 1, "pattern": "\\S"},
        "k": {"type": "integer", "minimum": 1, "maximum": 200, "default": 10},
        "offset": {"type": "integer", "minimum": 0, "default": 0},
        "scorer": {"enum": list(SCORERS), "default": "bm25"},
        "expander": {"enum": list(EXPANDERS), "default": "none"},
        "run_tag": {"type": "string", "default": ""},
        "mode": {"enum": list(MODES), "default": "lexical"},
        "fusion": {"enum": list(FUSIONS)},
        "rrf_c": {"type": "number", "exclusiveMinimum": 0, "maximum": 1000},
        "dense_weight": {"type": "number", "minimum": 0, "maximum": 20},
    },
}

RESPONSE_JSON_SCHEMA = {
    "type": "object",
    "required": ["api_version", "took_ms", "parsed", "expanded", "results", "routing", "timings_ms"],
    "properties": {
        "api_version": {"const": API_VERSION},
        "routing": {
            "type": "object",
            "required": ["requested_mode", "executed_mode", "reason", "vector_used", "vector_attempted", "fallback", "score_kind", "candidate_k", "policy_version"],
            "properties": {
                "requested_mode": {"enum": list(MODES)},
                "executed_mode": {"enum": ["lexical", "dense", "hybrid"]},
                "reason": {"type": "string"},
                "vector_used": {"type": "boolean"},
                "vector_attempted": {"type": "boolean"},
                "fallback": {"type": "boolean"},
                "score_kind": {"enum": ["bm25", "tfidf", "cosine", "rrf", "minmax"]},
                "candidate_k": {"type": "integer", "minimum": 1},
                "policy_version": {"type": "string"},
                "features": {"type": "object"},
                "fusion": {"type": "object"},
                "expansion": {"type": "object"},
                "total_hits": {"type": "integer", "minimum": 0},
                "has_more": {"type": "boolean"},
            },
        },
        "timings_ms": {
            "type": "object",
            "required": ["lexical", "router", "encode", "vector", "fusion"],
            "properties": {name: {"type": "number", "minimum": 0}
                           for name in ("lexical", "router", "encode", "vector", "fusion")},
            "additionalProperties": False,
        },
        "took_ms": {"type": "integer", "minimum": 0},
        "parsed": {"type": "object"},
        "expanded": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["term", "w", "src"],
                "properties": {
                    "term": {"type": "string"},
                    "w": {"type": "number"},
                    "src": {"enum": ["rm3", "slm"]},
                },
            },
        },
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["doc_id", "rank", "score", "title", "snippet", "highlights"],
                "properties": {
                    "doc_id": {"type": "string"},
                    "rank": {"type": "integer"},
                    "score": {"type": "number"},
                    "title": {"type": "string"},
                    "snippet": {"type": "string"},
                    "snippet_start": {"type": "integer", "minimum": 0},
                    "internal_id": {"type": "integer", "minimum": 0},
                    "highlights": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["start", "end", "kind"],
                            "properties": {
                                "start": {"type": "integer", "minimum": 0},
                                "end": {"type": "integer", "minimum": 0},
                                "kind": {"enum": ["original", "expanded"]},
                            },
                        },
                    },
                },
            },
        },
    },
}
