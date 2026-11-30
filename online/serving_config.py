"""Strict ServingConfig v1 loader for the online HTTP service.

The configuration is a versioned service profile, not a bag of overrides:
unknown fields, wrong-but-coercible types, non-finite numbers and blank paths
are rejected. Paths are interpreted literally relative to the configuration
file's directory (no ``~``/``$VAR`` interpolation), so a copied profile cannot
silently point at a different artifact set.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

from contracts.retrieval import RetrievalConfig

SCHEMA_VERSION = 1
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_MAX_BODY_BYTES = 65536
DEFAULT_REQUEST_TIMEOUT_S = 10.0
DEFAULT_VECTOR_TIMEOUT_S = 30.0
DEFAULT_CANDIDATE_K = 200
DEFAULT_RRF_C = 60.0
DEFAULT_ROUTER_FACTORY = "rule"
DEFAULT_DEVICE = "cpu"
DEFAULT_LEXICAL_CACHE_BYTES = 64 * 1024 * 1024

_TOP_LEVEL_KEYS = frozenset({
    "schema_version", "dataset", "index", "vector", "embedding",
    "retrieval", "serve", "policy", "slm",
})
_VECTOR_KEYS = frozenset({"url", "manifest", "hnsw_ef", "timeout_s"})
_EMBEDDING_KEYS = frozenset({"model_path", "device"})
_RETRIEVAL_KEYS = frozenset({
    "candidate_k", "rrf_c", "lexical_cache_bytes",
    "min_vocab_coverage", "min_relative_gap", "fusion", "dense_weight",
})
_SERVE_KEYS = frozenset({"host", "port", "max_body_bytes", "request_timeout_s"})
_POLICY_KEYS = frozenset({"factory"})
_SLM_KEYS = frozenset({"endpoint", "cache_path", "timeout_s", "term_weight", "max_terms"})


class ServingConfigError(ValueError):
    """The serving profile violates the frozen v1 schema."""


@dataclass(frozen=True)
class VectorConfig:
    url: str
    manifest: Path
    hnsw_ef: int | None = None
    timeout_s: float = DEFAULT_VECTOR_TIMEOUT_S


@dataclass(frozen=True)
class EmbeddingConfig:
    model_path: Path | None = None
    device: str | None = None


@dataclass(frozen=True)
class RetrievalSettings:
    candidate_k: int = DEFAULT_CANDIDATE_K
    rrf_c: float = DEFAULT_RRF_C
    lexical_cache_bytes: int | None = None
    min_vocab_coverage: float = 0.7
    min_relative_gap: float = 0.1
    fusion: str = "rrf"
    dense_weight: float = 1.0


@dataclass(frozen=True)
class SLMSettings:
    endpoint: str | None = None
    cache_path: Path | None = None
    timeout_s: float = 4.0
    term_weight: float = 0.35
    max_terms: int = 12


@dataclass(frozen=True)
class ServeSettings:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S


@dataclass(frozen=True)
class ServingConfig:
    schema_version: int
    dataset: str
    index: Path
    vector: VectorConfig | None
    embedding: EmbeddingConfig | None
    retrieval: RetrievalSettings
    serve: ServeSettings
    policy_factory: str
    slm: SLMSettings | None = None

    def retrieval_config(self) -> RetrievalConfig:
        return RetrievalConfig(
            candidate_k=self.retrieval.candidate_k,
            rrf_c=self.retrieval.rrf_c,
            min_vocab_coverage=self.retrieval.min_vocab_coverage,
            min_relative_gap=self.retrieval.min_relative_gap,
            fusion=self.retrieval.fusion,
            dense_weight=self.retrieval.dense_weight,
        )

    def serving_info(self) -> dict:
        """The frozen ``retrieval.serving`` block for ``/index/info``."""
        return {
            "schema_version": SCHEMA_VERSION,
            "profile": self.dataset,
            "host": self.serve.host,
            "port": self.serve.port,
            "max_body_bytes": self.serve.max_body_bytes,
            "request_timeout_s": self.serve.request_timeout_s,
            "router_factory": self.policy_factory,
        }


def _reject_json_constant(value: str):
    raise ServingConfigError(f"配置包含非有限数值: {value}")


def _load_json(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        reason = error.strerror or type(error).__name__
        raise ServingConfigError(f"无法读取配置文件 {path}: {reason}") from error
    try:
        value = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as error:
        raise ServingConfigError(
            f"配置文件不是合法 JSON（第 {error.lineno} 行第 {error.colno} 列）"
        ) from error
    if not isinstance(value, dict):
        raise ServingConfigError("配置顶层必须是 JSON 对象")
    return value


def _object(value, label: str) -> dict:
    if not isinstance(value, dict):
        raise ServingConfigError(f"{label} 必须是 JSON 对象")
    return value


def _reject_unknown(value: dict, allowed: frozenset, label: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ServingConfigError(f"{label} 包含未知字段: {unknown}")


def _require(block: dict, names: tuple, label: str) -> None:
    missing = [name for name in names if name not in block]
    if missing:
        raise ServingConfigError(f"{label} 缺少必填字段: {missing}")


def _text(value, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ServingConfigError(f"{label} 必须是非空字符串")
    if value != value.strip():
        raise ServingConfigError(f"{label} 不能包含首尾空白")
    if any(ord(char) < 32 for char in value):
        raise ServingConfigError(f"{label} 不能包含控制字符")
    return value


def _integer(value, label: str, minimum: int, maximum: int | None = None) -> int:
    if type(value) is not int:
        raise ServingConfigError(f"{label} 必须是整数（不接受布尔值或字符串）")
    if value < minimum or (maximum is not None and value > maximum):
        if maximum is None:
            raise ServingConfigError(f"{label} 必须 >= {minimum}")
        raise ServingConfigError(f"{label} 必须在 {minimum}..{maximum} 之间")
    return value


def _positive_number(value, label: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ServingConfigError(f"{label} 必须是有限正数")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ServingConfigError(f"{label} 必须是有限正数")
    return number


def _nonnegative_number(value, label: str, maximum: float | None = None) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ServingConfigError(f"{label} 必须是有限非负数")
    number = float(value)
    if not math.isfinite(number) or number < 0 or (maximum is not None and number > maximum):
        raise ServingConfigError(f"{label} 超出允许范围")
    return number


def _resolve_path(base: Path, value, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ServingConfigError(f"{label} 必须是非空路径字符串")
    if "\x00" in value:
        raise ServingConfigError(f"{label} 不能包含 NUL 字符")
    path = Path(value)
    # Absolute paths are kept absolute; everything else is config-relative.
    # ``Path`` never expands ``~`` or ``$VAR``, which is exactly the contract.
    return (path if path.is_absolute() else base / path).resolve()


def validate_vector_url(value, label: str = "vector.url") -> str:
    """Accept only credential-free ``http(s)`` URLs; never echo the value."""
    text = _text(value, label)
    if any(char.isspace() for char in text):
        raise ServingConfigError(f"{label} 不能包含空白字符")
    try:
        parts = urlsplit(text)
    except ValueError as error:
        raise ServingConfigError(f"{label} 不是合法的 http(s) 服务地址") from error
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ServingConfigError(f"{label} 必须是 http(s) 服务地址")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ServingConfigError(f"{label} 不能包含 userinfo；请勿把凭据写入配置")
    if parts.query or parts.fragment or "?" in text or "#" in text:
        raise ServingConfigError(f"{label} 不能包含 query 或 fragment")
    return text


def load_serving_config(path) -> ServingConfig:
    """Load and strictly validate one ServingConfig v1 JSON profile."""
    config_path = Path(path).resolve()
    value = _load_json(config_path)
    base = config_path.parent
    _reject_unknown(value, _TOP_LEVEL_KEYS, "配置")
    _require(value, ("schema_version", "dataset", "index"), "配置")

    schema_version = _integer(value["schema_version"], "schema_version",
                              SCHEMA_VERSION, SCHEMA_VERSION)
    dataset = _text(value["dataset"], "dataset")
    index = _resolve_path(base, value["index"], "index")

    vector = None
    if "vector" in value:
        block = _object(value["vector"], "vector")
        _reject_unknown(block, _VECTOR_KEYS, "vector")
        _require(block, ("url", "manifest"), "vector")
        vector = VectorConfig(
            url=validate_vector_url(block["url"]),
            manifest=_resolve_path(base, block["manifest"], "vector.manifest"),
            hnsw_ef=(_integer(block["hnsw_ef"], "vector.hnsw_ef", 1)
                     if "hnsw_ef" in block else None),
            timeout_s=(_positive_number(block["timeout_s"], "vector.timeout_s")
                       if "timeout_s" in block else DEFAULT_VECTOR_TIMEOUT_S),
        )

    embedding = None
    if "embedding" in value:
        if vector is None:
            raise ServingConfigError("embedding 不能脱离 vector 单独出现")
        block = _object(value["embedding"], "embedding")
        _reject_unknown(block, _EMBEDDING_KEYS, "embedding")
        model_path = (_resolve_path(base, block["model_path"], "embedding.model_path")
                      if "model_path" in block else None)
        device = None
        if "device" in block:
            if model_path is None:
                raise ServingConfigError("embedding.device 只在提供 embedding.model_path 时有意义")
            device = _text(block["device"], "embedding.device")
        if model_path is not None and device is None:
            device = DEFAULT_DEVICE
        embedding = EmbeddingConfig(model_path=model_path, device=device)

    retrieval = RetrievalSettings()
    if "retrieval" in value:
        block = _object(value["retrieval"], "retrieval")
        _reject_unknown(block, _RETRIEVAL_KEYS, "retrieval")
        fusion = _text(block["fusion"], "retrieval.fusion") if "fusion" in block else "rrf"
        if fusion not in ("rrf", "minmax"):
            raise ServingConfigError("retrieval.fusion 只能是 rrf 或 minmax")
        default_dw = 0.5 if (fusion == "minmax" and "dense_weight" not in block) else 1.0
        max_dw = 1.0 if fusion == "minmax" else 20.0
        retrieval = RetrievalSettings(
            candidate_k=(_integer(block["candidate_k"], "retrieval.candidate_k", 1)
                         if "candidate_k" in block else DEFAULT_CANDIDATE_K),
            rrf_c=(_positive_number(block["rrf_c"], "retrieval.rrf_c")
                   if "rrf_c" in block else DEFAULT_RRF_C),
            lexical_cache_bytes=(_integer(block["lexical_cache_bytes"],
                                          "retrieval.lexical_cache_bytes", 0)
                                 if "lexical_cache_bytes" in block else None),
            min_vocab_coverage=(_nonnegative_number(block["min_vocab_coverage"],
                                                    "retrieval.min_vocab_coverage", 1.0)
                                if "min_vocab_coverage" in block else 0.7),
            min_relative_gap=(_nonnegative_number(block["min_relative_gap"],
                                                  "retrieval.min_relative_gap", 1.0)
                              if "min_relative_gap" in block else 0.1),
            fusion=fusion,
            dense_weight=(_nonnegative_number(block["dense_weight"],
                                              "retrieval.dense_weight", max_dw)
                          if "dense_weight" in block else default_dw),
        )
    # Reuse the frozen retrieval contract for its range checks as well.
    retrieval_cfg = RetrievalConfig(
        candidate_k=retrieval.candidate_k,
        rrf_c=retrieval.rrf_c,
        min_vocab_coverage=retrieval.min_vocab_coverage,
        min_relative_gap=retrieval.min_relative_gap,
        fusion=retrieval.fusion,
        dense_weight=retrieval.dense_weight,
    )
    _ = retrieval_cfg

    slm = None
    if "slm" in value:
        block = _object(value["slm"], "slm")
        _reject_unknown(block, _SLM_KEYS, "slm")
        endpoint = (validate_vector_url(block["endpoint"], "slm.endpoint")
                    if "endpoint" in block else None)
        cache_path = (_resolve_path(base, block["cache_path"], "slm.cache_path")
                      if "cache_path" in block else None)
        if endpoint is None and cache_path is None:
            raise ServingConfigError("slm 块必须至少包含 endpoint 或 cache_path")
        slm = SLMSettings(
            endpoint=endpoint,
            cache_path=cache_path,
            timeout_s=(_positive_number(block["timeout_s"], "slm.timeout_s")
                       if "timeout_s" in block else 4.0),
            term_weight=(_positive_number(block["term_weight"], "slm.term_weight")
                         if "term_weight" in block else 0.35),
            max_terms=(_integer(block["max_terms"], "slm.max_terms", 1, 32)
                       if "max_terms" in block else 12),
        )

    serve = ServeSettings()
    if "serve" in value:
        block = _object(value["serve"], "serve")
        _reject_unknown(block, _SERVE_KEYS, "serve")
        serve = ServeSettings(
            host=(_text(block["host"], "serve.host") if "host" in block else DEFAULT_HOST),
            port=(_integer(block["port"], "serve.port", 0, 65535)
                  if "port" in block else DEFAULT_PORT),
            max_body_bytes=(_integer(block["max_body_bytes"], "serve.max_body_bytes", 1)
                            if "max_body_bytes" in block else DEFAULT_MAX_BODY_BYTES),
            request_timeout_s=(_positive_number(block["request_timeout_s"],
                                                "serve.request_timeout_s")
                               if "request_timeout_s" in block
                               else DEFAULT_REQUEST_TIMEOUT_S),
        )

    policy_factory = DEFAULT_ROUTER_FACTORY
    if "policy" in value:
        block = _object(value["policy"], "policy")
        _reject_unknown(block, _POLICY_KEYS, "policy")
        if "factory" in block:
            policy_factory = _text(block["factory"], "policy.factory")

    return ServingConfig(
        schema_version=schema_version,
        dataset=dataset,
        index=index,
        vector=vector,
        embedding=embedding,
        retrieval=retrieval,
        serve=serve,
        policy_factory=policy_factory,
        slm=slm,
    )
