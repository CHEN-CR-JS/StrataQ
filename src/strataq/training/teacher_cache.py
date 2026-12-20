"""Offline Top-K Teacher Logit Cache for single-GPU Stage 2 MemT-1.0 distillation.

Eliminates holding both teacher and student activations in Colab VRAM simultaneously by
persisting compact, CRC32-verified, zlib-compressed binary Top-K `(indices, logits)` batches
on Google Drive or Colab ephemeral `/content` SSD. Pure Python 3.12 stdlib only.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import tempfile
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

CACHE_MAGIC: Final[bytes] = b"MTKC01\x00\x00"
CACHE_EXT: Final[str] = ".mtkc"
_HEADER_STRUCT: Final[struct.Struct] = struct.Struct("<8sIIII")
_SAFE_BATCH_ID_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9._-]{1,128}\Z")


def _validate_batch_id(batch_id: str | int) -> str:
    if isinstance(batch_id, bool):
        raise ValueError("batch_id cannot be bool")
    if isinstance(batch_id, int):
        if batch_id < 0:
            raise ValueError(f"Integer batch_id must be >= 0, got {batch_id}")
        raw = f"batch_{batch_id:06d}"
    elif isinstance(batch_id, str):
        raw = batch_id
    else:
        raise ValueError(f"batch_id must be str or int, got {type(batch_id).__name__}")
    if not raw or raw in (".", "..") or "/" in raw or "\\" in raw or not _SAFE_BATCH_ID_RE.fullmatch(raw):
        raise ValueError(
            f"Invalid batch_id {batch_id!r}; must match [A-Za-z0-9._-]{{1,128}} with no path separators"
        )
    return raw


@dataclass(frozen=True)
class TeacherTopKBatch:
    """Deserialized offline Top-K teacher batch."""

    batch_id: str
    indices: list[list[int]]
    logits: list[list[float]]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_positions(self) -> int:
        return len(self.indices)

    @property
    def top_k(self) -> int:
        return len(self.indices[0]) if self.indices else 0


class TeacherTopKCache:
    """Disk-backed compressed binary Top-K teacher logit cache with strict integrity checks."""

    def __init__(self, cache_dir: str | Path) -> None:
        if not isinstance(cache_dir, (str, Path)) or not str(cache_dir).strip():
            raise ValueError(f"cache_dir must be a non-empty path, got {cache_dir!r}")
        self.cache_dir = Path(cache_dir)

    def batch_path(self, batch_id: str | int) -> Path:
        safe_id = _validate_batch_id(batch_id)
        return self.cache_dir / f"{safe_id}{CACHE_EXT}"

    def has_batch(self, batch_id: str | int) -> bool:
        try:
            return self.batch_path(batch_id).is_file()
        except ValueError:
            return False

    def list_batches(self) -> list[str]:
        if not self.cache_dir.is_dir():
            return []
        return sorted(
            p.name[: -len(CACHE_EXT)]
            for p in self.cache_dir.iterdir()
            if p.is_file() and p.name.endswith(CACHE_EXT)
        )

    def save_batch(
        self,
        batch_id: str | int,
        indices: Sequence[Sequence[int]],
        logits: Sequence[Sequence[float]],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Atomically persist Top-K `(indices, logits)` for a batch with CRC32 verification."""
        safe_id = _validate_batch_id(batch_id)
        if isinstance(indices, (str, bytes)) or not isinstance(indices, Sequence):
            raise ValueError("indices must be a 2D sequence of ints")
        if isinstance(logits, (str, bytes)) or not isinstance(logits, Sequence):
            raise ValueError("logits must be a 2D sequence of floats")
        if len(indices) != len(logits):
            raise ValueError(
                f"indices row count {len(indices)} != logits row count {len(logits)}"
            )
        num_pos = len(indices)
        if num_pos == 0:
            raise ValueError("Cannot save an empty batch (num_positions == 0)")

        top_k = len(indices[0])
        if top_k <= 0:
            raise ValueError("Each position must have top_k >= 1")

        flat_indices: list[int] = []
        flat_logits: list[float] = []
        for r_idx, (i_row, l_row) in enumerate(zip(indices, logits, strict=True)):
            if len(i_row) != top_k or len(l_row) != top_k:
                raise ValueError(
                    f"Non-uniform top_k at row {r_idx}: expected {top_k}, "
                    f"got indices={len(i_row)}, logits={len(l_row)}"
                )
            for c_idx, (tok, val) in enumerate(zip(i_row, l_row, strict=True)):
                if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0 or tok >= (1 << 31):
                    raise ValueError(
                        f"indices[{r_idx}][{c_idx}] must be int in [0, 2^31-1], got {tok!r}"
                    )
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"logits[{r_idx}][{c_idx}] must be numeric, got {val!r}")
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"Non-finite logit at [{r_idx}][{c_idx}]: {val!r}")
                flat_indices.append(tok)
                flat_logits.append(fval)

        meta_dict = dict(metadata) if metadata is not None else {}
        meta_dict.setdefault("batch_id", safe_id)
        meta_bytes = json.dumps(meta_dict, sort_keys=True, ensure_ascii=False).encode("utf-8")

        n_elems = num_pos * top_k
        raw_payload = (
            struct.pack("<I", len(meta_bytes))
            + meta_bytes
            + struct.pack(f"<{n_elems}i", *flat_indices)
            + struct.pack(f"<{n_elems}f", *flat_logits)
        )
        compressed = zlib.compress(raw_payload, level=6)
        checksum = zlib.crc32(compressed) & 0xFFFFFFFF
        header = _HEADER_STRUCT.pack(CACHE_MAGIC, num_pos, top_k, checksum, len(compressed))
        blob = header + compressed

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.batch_path(safe_id)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{safe_id}.", suffix=".tmp", dir=self.cache_dir)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return target

    def load_batch(self, batch_id: str | int) -> TeacherTopKBatch:
        """Load and strictly verify a cached Top-K teacher batch."""
        safe_id = _validate_batch_id(batch_id)
        target = self.batch_path(safe_id)
        if not target.is_file():
            raise FileNotFoundError(f"Cached teacher batch not found: {target}")

        raw = target.read_bytes()
        if len(raw) < _HEADER_STRUCT.size:
            raise ValueError(
                f"Corrupt teacher cache file {target}: too short ({len(raw)} bytes)"
            )

        magic, num_pos, top_k, expected_crc, comp_len = _HEADER_STRUCT.unpack_from(raw, 0)
        if magic != CACHE_MAGIC:
            raise ValueError(f"Corrupt teacher cache file {target}: bad magic {magic!r}")
        if num_pos == 0 or top_k == 0:
            raise ValueError(f"Corrupt teacher cache file {target}: invalid shape {(num_pos, top_k)}")

        compressed = raw[_HEADER_STRUCT.size :]
        if len(compressed) != comp_len:
            raise ValueError(
                f"Truncated teacher cache file {target}: expected {comp_len} payload bytes, "
                f"got {len(compressed)}"
            )
        actual_crc = zlib.crc32(compressed) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(
                f"CRC32 mismatch in teacher cache file {target}: "
                f"expected {expected_crc:#010x}, got {actual_crc:#010x}"
            )

        try:
            payload = zlib.decompress(compressed)
        except zlib.error as exc:
            raise ValueError(f"Decompression failed for teacher cache file {target}: {exc}") from exc

        if len(payload) < 4:
            raise ValueError(f"Corrupt teacher cache payload in {target}: missing metadata length")
        (meta_len,) = struct.unpack_from("<I", payload, 0)
        offset = 4
        n_elems = num_pos * top_k
        expected_total = offset + meta_len + n_elems * 4 + n_elems * 4
        if len(payload) != expected_total:
            raise ValueError(
                f"Corrupt teacher cache payload size in {target}: "
                f"expected {expected_total}, got {len(payload)}"
            )

        try:
            meta = json.loads(payload[offset : offset + meta_len].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupt metadata JSON in {target}: {exc}") from exc
        if not isinstance(meta, dict):
            raise ValueError(f"Metadata in {target} must be a JSON object")
        offset += meta_len

        flat_indices = struct.unpack_from(f"<{n_elems}i", payload, offset)
        offset += n_elems * 4
        flat_logits = struct.unpack_from(f"<{n_elems}f", payload, offset)

        indices: list[list[int]] = []
        logits: list[list[float]] = []
        for r in range(num_pos):
            base = r * top_k
            row_i = list(flat_indices[base : base + top_k])
            row_l = list(flat_logits[base : base + top_k])
            if any(tok < 0 for tok in row_i) or any(not math.isfinite(v) for v in row_l):
                raise ValueError(f"Corrupt negative index or non-finite logit in {target} row {r}")
            indices.append(row_i)
            logits.append(row_l)

        return TeacherTopKBatch(
            batch_id=safe_id,
            indices=indices,
            logits=logits,
            metadata=meta,
        )
