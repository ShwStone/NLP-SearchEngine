"""Zero-RAM on-disk binary search map from external ``doc_id`` to internal ``docid``.

Format: sorted array of fixed 12-byte little-endian records ``<QI``:
``(sha256_prefix_u64, internal_docid_u32)``.
Stored outside the immutable compact index directory so artifact checksums are
never modified. Lookups take <= 24 positional ``pread`` calls (< 0.1 ms on 8M docs)
and always verify exact ``doc_id`` equality against the authoritative reader.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import struct
import tempfile

RECORD = struct.Struct("<QI")


def _hash64(doc_id: str) -> int:
    digest = hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def default_map_dir() -> Path:
    override = os.environ.get("NLP_SEARCH_DOCID_MAP_DIR", "").strip()
    if override:
        return Path(override)
    runtime_candidate = Path("/data/shwstone/Workspace/NLP-search-site-runtime/artifacts/docid-maps")
    if runtime_candidate.parent.exists():
        return runtime_candidate
    return Path.home() / ".cache" / "nlp-search-engine" / "docid-maps"


def map_path_for(dataset: str, n_docs: int, base_dir: Path | None = None) -> Path:
    safe_ds = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (dataset or "unknown"))
    folder = base_dir or default_map_dir()
    return folder / f"{safe_ds}-{int(n_docs)}.docidmap.bin"


def build_docid_map(docs_jsonl_path: str | Path, n_docs: int, out_path: str | Path) -> Path:
    """Build a sorted 12-byte ``(hash64, docid)`` lookup file from ``docs.jsonl``."""
    import json

    src = Path(docs_jsonl_path)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[int, int]] = []
    with src.open("rb") as stream:
        for expected_docid, raw_line in enumerate(stream):
            row = json.loads(raw_line)
            doc_id = row["doc_id"]
            docid = int(row["docid"])
            if docid != expected_docid:
                raise ValueError(f"docid mismatch at row {expected_docid}: {docid}")
            pairs.append((_hash64(doc_id), docid))
    if len(pairs) != n_docs:
        raise ValueError(f"expected {n_docs} rows, got {len(pairs)}")
    pairs.sort()

    with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=".docidmap-", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        buf = bytearray(RECORD.size * 65536)
        idx = 0
        for h64, docid in pairs:
            RECORD.pack_into(buf, idx * RECORD.size, h64, docid)
            idx += 1
            if idx == 65536:
                tmp.write(buf)
                idx = 0
        if idx:
            tmp.write(memoryview(buf)[: idx * RECORD.size])
    tmp_path.replace(dst)
    return dst


class DiskDocIdMap:
    """Read-only positional binary search over a ``.docidmap.bin`` file."""

    def __init__(self, path: str | Path, n_docs: int):
        self.path = Path(path)
        self.n_docs = int(n_docs)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        size = self.path.stat().st_size
        if size != self.n_docs * RECORD.size:
            raise ValueError(f"docid map size mismatch: {size} != {self.n_docs * RECORD.size}")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        self._fd = os.open(self.path, flags)

    def _read_at(self, index: int) -> tuple[int, int]:
        offset = index * RECORD.size
        raw = os.pread(self._fd, RECORD.size, offset) if hasattr(os, "pread") else self._lseek_read(offset)
        return RECORD.unpack(raw)

    def _lseek_read(self, offset: int) -> bytes:
        os.lseek(self._fd, offset, os.SEEK_SET)
        return os.read(self._fd, RECORD.size)

    def candidates(self, doc_id: str) -> list[int]:
        if self.n_docs <= 0:
            return []
        target = _hash64(doc_id)
        lo, hi = 0, self.n_docs
        while lo < hi:
            mid = (lo + hi) // 2
            h64, _ = self._read_at(mid)
            if h64 < target:
                lo = mid + 1
            else:
                hi = mid
        matches: list[int] = []
        pos = lo
        while pos < self.n_docs:
            h64, docid = self._read_at(pos)
            if h64 != target:
                break
            matches.append(docid)
            pos += 1
        return matches

    def close(self) -> None:
        if getattr(self, "_fd", None) is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
