"""Loopback Small Language Model (SLM) query expansion daemon.

Serves ``POST /expand`` and ``GET /health`` on ``127.0.0.1`` using a pinned local
``Qwen/Qwen2.5-1.5B-Instruct`` checkpoint with deterministic greedy decoding and a
persistent write-through JSONL cache. All three online dataset processes can share
one warm model instance over loopback HTTP.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import socket
import sys
import threading
import time

from .expanders import normalize_query_key

SYSTEM_PROMPT = (
    "你是一个严谨的中文搜索引擎查询扩写助手。"
    "给定用户检索查询，请仅输出 3 到 5 个最相关的中文同义词、上下位概念或核心实体检索词，"
    "词与词之间用单个空格分隔。严禁输出标点符号、编号、解释说明或重复原查询整句。"
)

_CLEAN_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def sanitize_expansion(query: str, raw_output: str, max_terms: int = 5) -> str:
    """Deterministic post-filter stripping punctuation, numbering, and exact duplicates."""
    first_line = (raw_output or "").strip().splitlines()[0] if (raw_output or "").strip() else ""
    cleaned = _CLEAN_RE.sub(" ", first_line)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""
    norm_q = normalize_query_key(query).lower()
    kept: list[str] = []
    seen: set[str] = set()
    for part in cleaned.split(" "):
        token = part.strip()
        if len(token) < 2 or len(token) > 14:
            continue
        low = token.lower()
        if low == norm_q or low in seen:
            continue
        seen.add(low)
        kept.append(token)
        if len(kept) >= max_terms:
            break
    return " ".join(kept)


class LocalQwenGenerator:
    """Thread-serialized greedy generator for Qwen2.5-1.5B-Instruct."""

    def __init__(self, model_path: str, device: str = "cuda:0", max_new_tokens: int = 28):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.max_new_tokens = int(max_new_tokens)
        self._lock = threading.Lock()
        self._torch = torch
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            local_files_only=True,
            trust_remote_code=False,
        ).to(self.device)
        self.model.eval()

    def generate(self, query: str) -> tuple[str, float]:
        t0 = time.perf_counter()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"查询：{query}"},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        with self._lock, self._torch.inference_mode():
            inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            gen_ids = output_ids[0][inputs.input_ids.shape[1]:]
            raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return sanitize_expansion(query, raw_text), elapsed_ms


def make_slm_handler(
    cache: dict[str, dict],
    cache_file: Path | None,
    generator: LocalQwenGenerator | None,
    model_label: str,
):
    cache_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 10.0

        def setup(self):
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except (AttributeError, OSError):
                pass

        def log_message(self, fmt, *args):
            pass

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                with cache_lock:
                    n_cached = len(cache)
                self._send(200, {
                    "status": "ok",
                    "model": model_label,
                    "live_generation": generator is not None,
                    "device": generator.device if generator is not None else "cache-only",
                    "cached_queries": n_cached,
                })
                return
            self._send(404, {"error": "unknown path"})

        def do_POST(self):
            if self.path != "/expand":
                self._send(404, {"error": "unknown path"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 16384:
                    self.close_connection = True
                    self._send(400, {"error": "invalid Content-Length"})
                    return
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                query = normalize_query_key(str(payload.get("query", "")))
                if not query:
                    self._send(400, {"error": "empty query"})
                    return
            except Exception:
                self.close_connection = True
                self._send(400, {"error": "invalid JSON request"})
                return

            with cache_lock:
                hit = cache.get(query)
            if hit is not None:
                self._send(200, {
                    "query": query,
                    "expansion": hit["expansion"],
                    "cached": True,
                    "gen_ms": 0.0,
                    "orig_gen_ms": hit.get("gen_ms", 0.0),
                    "model": model_label,
                })
                return

            if generator is None:
                self._send(501, {"error": "query not in offline cache and live model disabled"})
                return

            try:
                expansion, gen_ms = generator.generate(query)
            except Exception as exc:
                self._send(503, {"error": f"generation failed: {type(exc).__name__}"})
                return

            record = {"query": query, "expansion": expansion, "gen_ms": round(gen_ms, 2)}
            with cache_lock:
                cache[query] = record
                if cache_file is not None:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    with cache_file.open("a", encoding="utf-8") as out:
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")

            self._send(200, {
                "query": query,
                "expansion": expansion,
                "cached": False,
                "gen_ms": round(gen_ms, 2),
                "model": model_label,
            })

    return Handler


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18190)
    ap.add_argument("--cache", type=Path, required=True, help="Persistent JSONL cache file")
    ap.add_argument("--model-path", default="", help="Local HuggingFace snapshot directory for Qwen2.5-1.5B-Instruct")
    ap.add_argument("--model-label", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-new-tokens", type=int, default=28)
    args = ap.parse_args(argv)

    cache: dict[str, dict] = {}
    if args.cache.is_file():
        with args.cache.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                q = normalize_query_key(row.get("query", ""))
                if q:
                    cache[q] = {
                        "expansion": str(row.get("expansion", "")).strip(),
                        "gen_ms": float(row.get("gen_ms", 0.0)),
                    }

    generator = None
    if args.model_path:
        generator = LocalQwenGenerator(
            args.model_path, device=args.device, max_new_tokens=args.max_new_tokens
        )
        # Warmup one short inference so CUDA kernels compile before listening
        generator.generate("测试预热")

    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_slm_handler(cache, args.cache, generator, args.model_label),
    )
    print(json.dumps({
        "event": "slm_server_startup",
        "host": args.host,
        "port": server.server_port,
        "model": args.model_label,
        "device": generator.device if generator else "cache-only",
        "cached_queries": len(cache),
    }, ensure_ascii=False), file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
