"""Pure-Python .safetensors container codec and strataq-memory-v1 / memt-memory-v1 snapshot manager.

Clean-room MIT implementation derived strictly from the public Apache-2.0 Hugging Face
.safetensors binary wire specification and MemT-1.0 (arXiv:2610.26825v3) snapshot identity contracts.
Zero runtime dependencies outside Python 3.11+ standard library.
"""

from __future__ import annotations

import array
import contextlib
import ctypes
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Final, Protocol

if TYPE_CHECKING:
    from strataq.config import MemTQwen4Config


class _WritableBinaryStream(Protocol):
    def write(self, b: bytes | bytearray | memoryview) -> int: ...
    def flush(self) -> None: ...
    def fileno(self) -> int: ...

__all__ = [
    "ALLOWED_SNAPSHOT_FORMATS",
    "DTYPE_BYTE_SIZES",
    "LEGACY_SNAPSHOT_FORMATS",
    "MAX_HEADER_SIZE",
    "MAX_TENSOR_BYTES",
    "MEMORY_TENSOR_KEY_RE",
    "REQUIRED_TENSOR_DESC_KEYS",
    "RESERVED_METADATA_KEYS",
    "SAFETENSORS_HEADER_ALIGN",
    "SAFETENSORS_HEADER_LEN_BYTES",
    "SAFETENSORS_TO_TORCH_DTYPE_ATTR",
    "SNAPSHOT_CODEC",
    "SNAPSHOT_FORMAT",
    "TORCH_DTYPE_NAME_TO_SAFETENSORS",
    "SafeTensorRecord",
    "SnapshotError",
    "compute_legacy_snapshot_identity",
    "compute_snapshot_identity",
    "hash_tokenizer_template",
    "inspect_memory_snapshot",
    "load_memory_snapshot",
    "pack_fp32_tensor",
    "read_safetensors_file",
    "read_safetensors_header",
    "safetensor_record_to_torch",
    "save_memory_snapshot",
    "tensor_to_safetensor_record",
    "unpack_fp32_tensor",
    "write_safetensors_file",
]

SNAPSHOT_FORMAT: Final[str] = "strataq-memory-v1"
LEGACY_SNAPSHOT_FORMATS: Final[frozenset[str]] = frozenset({"memt-memory-v1"})
ALLOWED_SNAPSHOT_FORMATS: Final[frozenset[str]] = frozenset({SNAPSHOT_FORMAT, *LEGACY_SNAPSHOT_FORMATS})
SNAPSHOT_CODEC: Final[str] = "qwen4-text-raw-v1"

SAFETENSORS_HEADER_LEN_BYTES: Final[int] = 8
SAFETENSORS_HEADER_ALIGN: Final[int] = 8
MAX_HEADER_SIZE: Final[int] = 100_000_000  # 100 MB, matching upstream safetensors spec
MAX_TENSOR_BYTES: Final[int] = (1 << 63) - 1

RESERVED_METADATA_KEYS: Final[frozenset[str]] = frozenset({"format", "identity", "codec"})
REQUIRED_TENSOR_DESC_KEYS: Final[frozenset[str]] = frozenset({"dtype", "shape", "data_offsets"})

# Strict ASCII canonical layer key: accepts memory.0, memory.3, memory.39;
# rejects leading zeros (memory.03), negative indices, and non-ASCII Unicode digits.
MEMORY_TENSOR_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^memory\.(0|[1-9][0-9]*)$")

DTYPE_BYTE_SIZES: Final[dict[str, int]] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2FNUZ": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "C64": 8,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}

TORCH_DTYPE_NAME_TO_SAFETENSORS: Final[dict[str, str]] = {
    "torch.bool": "BOOL",
    "torch.uint8": "U8",
    "torch.int8": "I8",
    "torch.float8_e5m2": "F8_E5M2",
    "torch.float8_e4m3fn": "F8_E4M3",
    "torch.int16": "I16",
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.int32": "I32",
    "torch.float32": "F32",
    "torch.complex64": "C64",
    "torch.float64": "F64",
    "torch.int64": "I64",
}

SAFETENSORS_TO_TORCH_DTYPE_ATTR: Final[dict[str, str]] = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "F8_E5M2": "float8_e5m2",
    "F8_E4M3": "float8_e4m3fn",
    "I16": "int16",
    "F16": "float16",
    "BF16": "bfloat16",
    "I32": "int32",
    "F32": "float32",
    "C64": "complex64",
    "F64": "float64",
    "I64": "int64",
}


class SnapshotError(ValueError):
    """Raised when a .safetensors container or memt-memory-v1 snapshot is invalid or corrupted."""


@dataclass(frozen=True, slots=True)
class SafeTensorRecord:
    """In-memory raw tensor record for pure-Python .safetensors I/O."""

    dtype: str
    shape: tuple[int, ...]
    data: bytes


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise SnapshotError(f"Duplicate JSON key in safetensors header: {key!r}")
        out[key] = val
    return out


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise SnapshotError(f"Invalid non-standard JSON constant in safetensors header: {token!r}")


def _validate_shape_and_bytes(
    shape: Sequence[Any],
    dtype_size: int,
    name: str,
) -> tuple[tuple[int, ...], int]:
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise SnapshotError(f"Tensor {name!r} shape must be a sequence of ints, got {shape!r}")
    dims: list[int] = []
    nonzero_prod = 1
    has_zero = False
    for dim in shape:
        if not _is_strict_int(dim) or dim < 0:
            raise SnapshotError(
                f"Tensor {name!r} shape dimensions must be non-negative ints, got {dim!r}"
            )
        dim_int = int(dim)
        dims.append(dim_int)
        if dim_int == 0:
            has_zero = True
        else:
            nonzero_prod *= dim_int
            if nonzero_prod * dtype_size > MAX_TENSOR_BYTES:
                raise SnapshotError(f"Tensor {name!r} shape overflows maximum byte size: {shape!r}")
    total_bytes = 0 if has_zero else nonzero_prod * dtype_size
    if total_bytes > MAX_TENSOR_BYTES:
        raise SnapshotError(f"Tensor {name!r} byte length overflows limit: {total_bytes}")
    return tuple(dims), total_bytes


def _validate_memory_state_shape(shape: Sequence[int], name: str) -> tuple[int, ...]:
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise SnapshotError(f"Memory tensor {name!r} shape must be a sequence, got {shape!r}")
    dims: list[int] = []
    for dim in shape:
        if not _is_strict_int(dim) or dim <= 0:
            raise SnapshotError(
                f"Memory tensor {name!r} dimensions must be positive ints, got {shape!r}"
            )
        dims.append(int(dim))
    if len(dims) == 4:
        if dims[0] != 1:
            raise SnapshotError(
                f"Memory tensor {name!r} batch dim shape[0] must be 1, got {tuple(dims)!r}"
            )
        return tuple(dims)
    if len(dims) == 5:
        if dims[0] != 1 or dims[1] < 2:
            raise SnapshotError(
                f"5D MoS memory tensor {name!r} must have shape [1, E>=2, H, K, V] "
                f"(use 4D [1, H, K, V] for E=1), got {tuple(dims)!r}"
            )
        return tuple(dims)
    raise SnapshotError(
        f"Memory tensor {name!r} must be rank 4 [1, H, K, V] or rank 5 [1, E>=2, H, K, V], "
        f"got {tuple(dims)!r}"
    )


def _as_contiguous_bytes_view(
    buf: bytes | bytearray | memoryview,
    label: str = "buffer",
) -> bytes | bytearray | memoryview:
    if isinstance(buf, memoryview):
        try:
            if buf.c_contiguous:
                try:
                    return buf.cast("B")
                except TypeError:
                    return buf.tobytes()
            return buf.tobytes()
        except (ValueError, TypeError, BufferError) as exc:
            raise SnapshotError(f"Invalid memoryview for {label}: {exc}") from exc
    if isinstance(buf, (bytes, bytearray)):
        return buf
    raise SnapshotError(
        f"{label} must be bytes/bytearray/memoryview, got {type(buf).__name__}"
    )


def _swap_unit_bytes(dtype: str) -> int:
    # C64 stores two IEEE-754 float32 components (real, imag), so big-endian swaps 4-byte units.
    return 4 if dtype == "C64" else DTYPE_BYTE_SIZES[dtype]


def _is_all_zero_bytes(buf: bytes | bytearray | memoryview) -> bool:
    norm = _as_contiguous_bytes_view(buf, "buffer")
    mv = memoryview(norm)
    nbytes = len(mv)
    if nbytes == 0:
        return True
    if nbytes % 8 == 0:
        return not any(mv.cast("Q"))
    return not any(mv)


def _byteswap_copy(raw: bytes | bytearray | memoryview, elem_size: int) -> bytes:
    norm = _as_contiguous_bytes_view(raw, "buffer")
    if elem_size <= 1 or len(norm) == 0:
        return bytes(norm)
    if len(norm) % elem_size != 0:
        raise SnapshotError(
            f"Buffer byte length ({len(norm)}) is not divisible by element size ({elem_size})"
        )
    if elem_size == 2:
        arr_h = array.array("H")
        arr_h.frombytes(norm)
        arr_h.byteswap()
        return arr_h.tobytes()
    if elem_size == 4:
        arr_i = array.array("I")
        arr_i.frombytes(norm)
        arr_i.byteswap()
        return arr_i.tobytes()
    if elem_size == 8:
        arr_q = array.array("Q")
        arr_q.frombytes(norm)
        arr_q.byteswap()
        return arr_q.tobytes()
    raise SnapshotError(f"Unsupported element byte size for byteswap: {elem_size}")


def _assert_all_finite_fp32_le(buf: bytes | bytearray | memoryview, name: str) -> None:
    norm = _as_contiguous_bytes_view(buf, name)
    if len(norm) % 4 != 0:
        raise SnapshotError(f"FP32 buffer for {name!r} length {len(norm)} is not a multiple of 4")
    if _is_all_zero_bytes(norm):
        return
    if sys.byteorder == "little":
        mv = memoryview(norm).cast("f")
        if not all(map(math.isfinite, mv)):
            raise SnapshotError(f"Non-finite (NaN/Inf) FP32 value detected in {name!r}")
    else:
        arr = array.array("f")
        arr.frombytes(norm)
        arr.byteswap()
        if not all(map(math.isfinite, arr)):
            raise SnapshotError(f"Non-finite (NaN/Inf) FP32 value detected in {name!r}")


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    tensor_cls = getattr(torch_mod, "Tensor", None)
    return tensor_cls is not None and isinstance(obj, tensor_cls)


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for torch tensor conversion. "
            "Install optional dependencies with: pip install 'strataq[torch]'"
        ) from exc
    return torch


def _parse_safetensors_header_from_handle(
    fh: BinaryIO,
    source_label: str,
    *,
    max_header_size: int = MAX_HEADER_SIZE,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], int, int]:
    if not _is_strict_int(max_header_size) or max_header_size <= 0:
        raise SnapshotError(f"max_header_size must be positive int, got {max_header_size!r}")
    file_size = os.fstat(fh.fileno()).st_size
    if file_size < SAFETENSORS_HEADER_LEN_BYTES:
        raise SnapshotError(
            f"Safetensors file {source_label!r} is truncated ({file_size} bytes < 8-byte header)"
        )
    raw_len = fh.read(SAFETENSORS_HEADER_LEN_BYTES)
    if len(raw_len) != SAFETENSORS_HEADER_LEN_BYTES:
        raise SnapshotError(f"Failed to read 8-byte header length from {source_label!r}")
    (header_len,) = struct.unpack("<Q", raw_len)
    if header_len == 0:
        raise SnapshotError(f"Safetensors file {source_label!r} has zero header length")
    if header_len > max_header_size:
        raise SnapshotError(
            f"Safetensors header length {header_len} exceeds max_header_size {max_header_size}"
        )
    payload_offset = SAFETENSORS_HEADER_LEN_BYTES + header_len
    if payload_offset > file_size:
        raise SnapshotError(
            f"Safetensors header length {header_len} exceeds file size {file_size}"
        )

    header_bytes = fh.read(header_len)
    if len(header_bytes) != header_len:
        raise SnapshotError(f"Truncated safetensors header in {source_label!r}")
    if header_bytes[0] != 0x7B:  # '{'
        raise SnapshotError(
            f"Safetensors header in {source_label!r} must start with '{{' (0x7B), "
            f"got 0x{header_bytes[0]:02X}"
        )
    try:
        header_text = header_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SnapshotError(f"Safetensors header in {source_label!r} is not valid UTF-8") from exc
    try:
        parsed = json.loads(
            header_text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json_constant,
        )
    except SnapshotError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise SnapshotError(
            f"Invalid JSON in safetensors header of {source_label!r}: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise SnapshotError(f"Safetensors header in {source_label!r} must be a JSON object")

    metadata: dict[str, str] = {}
    if "__metadata__" in parsed:
        raw_meta = parsed.pop("__metadata__")
        if not isinstance(raw_meta, dict):
            raise SnapshotError(
                f"'__metadata__' in {source_label!r} must be a JSON object, "
                f"got {type(raw_meta).__name__}"
            )
        for mk, mv in raw_meta.items():
            if not isinstance(mk, str) or not isinstance(mv, str):
                raise SnapshotError(
                    f"'__metadata__' entries in {source_label!r} must map str -> str, "
                    f"got {mk!r}: {mv!r}"
                )
            metadata[mk] = mv

    validated_items: list[tuple[int, int, str, dict[str, Any]]] = []
    for name, desc in parsed.items():
        if not isinstance(name, str) or name == "":
            raise SnapshotError(f"Invalid empty/non-string tensor name in {source_label!r}")
        if not isinstance(desc, dict) or set(desc.keys()) != REQUIRED_TENSOR_DESC_KEYS:
            raise SnapshotError(
                f"Tensor descriptor for {name!r} must have exact keys "
                f"{sorted(REQUIRED_TENSOR_DESC_KEYS)}, got {desc!r}"
            )
        dtype = desc["dtype"]
        if not isinstance(dtype, str) or dtype not in DTYPE_BYTE_SIZES:
            raise SnapshotError(f"Unsupported dtype {dtype!r} for tensor {name!r}")
        shape_tuple, expected_bytes = _validate_shape_and_bytes(
            desc["shape"], DTYPE_BYTE_SIZES[dtype], name
        )
        offsets = desc["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not _is_strict_int(offsets[0])
            or not _is_strict_int(offsets[1])
        ):
            raise SnapshotError(
                f"Tensor {name!r} data_offsets must be a 2-element list of ints, got {offsets!r}"
            )
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start:
            raise SnapshotError(
                f"Tensor {name!r} has invalid/inverted data_offsets [{start}, {end}]"
            )
        if end - start != expected_bytes:
            raise SnapshotError(
                f"Tensor {name!r} byte span ({end - start}) does not match "
                f"shape {shape_tuple} * {dtype} ({expected_bytes} bytes)"
            )
        validated_items.append(
            (
                start,
                end,
                name,
                {
                    "dtype": dtype,
                    "shape": list(shape_tuple),
                    "data_offsets": [start, end],
                },
            )
        )

    validated_items.sort(key=lambda item: (item[0], item[1], item[2]))
    cursor = 0
    ordered_descriptors: dict[str, dict[str, Any]] = {}
    for start, end, name, norm_desc in validated_items:
        if start < cursor:
            raise SnapshotError(
                f"Overlapping tensor data_offsets at {name!r}: start={start} < cursor={cursor}"
            )
        if start > cursor:
            raise SnapshotError(
                f"Gap in tensor data_offsets before {name!r}: expected {cursor}, got {start}"
            )
        cursor = end
        ordered_descriptors[name] = norm_desc

    payload_size = file_size - payload_offset
    if cursor > payload_size:
        raise SnapshotError(
            f"Safetensors payload in {source_label!r} is truncated: "
            f"expected {cursor} bytes, file has {payload_size} bytes"
        )
    if cursor < payload_size:
        raise SnapshotError(
            f"Safetensors file {source_label!r} has {payload_size - cursor} trailing garbage bytes"
        )
    return ordered_descriptors, metadata, payload_offset, file_size


def read_safetensors_header(
    path: str | Path,
    *,
    max_header_size: int = MAX_HEADER_SIZE,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], int, int]:
    """Read and strictly validate a .safetensors file header without loading tensor payloads.

    Returns (ordered_descriptors, metadata, payload_offset, file_size).
    """
    file_path = Path(path)
    try:
        with file_path.open("rb") as fh:
            return _parse_safetensors_header_from_handle(
                fh, str(file_path), max_header_size=max_header_size
            )
    except SnapshotError:
        raise
    except OSError as exc:
        raise SnapshotError(f"Cannot read safetensors file {file_path}: {exc}") from exc


def read_safetensors_file(
    path: str | Path,
    *,
    max_header_size: int = MAX_HEADER_SIZE,
) -> tuple[dict[str, SafeTensorRecord], dict[str, str]]:
    """Read a .safetensors file sequentially into SafeTensorRecord entries + metadata."""
    file_path = Path(path)
    try:
        with file_path.open("rb") as fh:
            descriptors, metadata, _, _ = _parse_safetensors_header_from_handle(
                fh, str(file_path), max_header_size=max_header_size
            )
            records: dict[str, SafeTensorRecord] = {}
            for name, desc in descriptors.items():
                start, end = desc["data_offsets"]
                expected = end - start
                raw = fh.read(expected)
                if len(raw) != expected:
                    raise SnapshotError(
                        f"Unexpected EOF reading tensor {name!r} from {file_path}: "
                        f"expected {expected} bytes, got {len(raw)}"
                    )
                records[name] = SafeTensorRecord(
                    dtype=str(desc["dtype"]),
                    shape=tuple(int(d) for d in desc["shape"]),
                    data=raw,
                )
            return records, metadata
    except SnapshotError:
        raise
    except OSError as exc:
        raise SnapshotError(f"Cannot read safetensors file {file_path}: {exc}") from exc


def write_safetensors_file(
    path: str | Path,
    tensors: Mapping[
        str,
        SafeTensorRecord | tuple[str, Sequence[int], bytes | bytearray | memoryview],
    ],
    metadata: Mapping[str, str] | None = None,
    *,
    atomic: bool = True,
    align_header: bool = True,
) -> dict[str, Any]:
    """Write a spec-compliant .safetensors binary file with 8-byte header alignment."""
    if not isinstance(tensors, Mapping):
        raise SnapshotError(f"tensors must be a mapping, got {type(tensors).__name__}")

    clean_meta: dict[str, str] = {}
    if metadata is not None:
        if not isinstance(metadata, Mapping):
            raise SnapshotError(f"metadata must be a mapping, got {type(metadata).__name__}")
        for mk in sorted(metadata.keys()):
            mv = metadata[mk]
            if not isinstance(mk, str) or not isinstance(mv, str):
                raise SnapshotError(f"metadata must map str -> str, got {mk!r}: {mv!r}")
            clean_meta[mk] = mv

    normalized_entries: list[tuple[str, str, tuple[int, ...], bytes | bytearray | memoryview]] = []
    for name, entry in tensors.items():
        if not isinstance(name, str) or name == "" or name == "__metadata__":
            raise SnapshotError(f"Invalid tensor name for safetensors write: {name!r}")
        shape_in: Sequence[int]
        data_in: bytes | bytearray | memoryview
        if isinstance(entry, SafeTensorRecord):
            dtype, shape_in, data_in = entry.dtype, entry.shape, entry.data
        elif isinstance(entry, tuple) and len(entry) == 3:
            dtype, shape_in, data_in = entry
        else:
            raise SnapshotError(
                f"Tensor entry {name!r} must be SafeTensorRecord or (dtype, shape, bytes)"
            )
        if not isinstance(dtype, str) or dtype not in DTYPE_BYTE_SIZES:
            raise SnapshotError(f"Unsupported dtype {dtype!r} for tensor {name!r}")
        shape_tuple, expected_bytes = _validate_shape_and_bytes(
            shape_in, DTYPE_BYTE_SIZES[dtype], name
        )
        buf = _as_contiguous_bytes_view(data_in, f"Tensor {name!r} data")
        if len(buf) != expected_bytes:
            raise SnapshotError(
                f"Tensor {name!r} byte length ({len(buf)}) != expected ({expected_bytes}) "
                f"for shape {shape_tuple} and dtype {dtype}"
            )
        normalized_entries.append((name, dtype, shape_tuple, buf))

    # Standard safetensors deterministic layout: descending dtype size, then name.
    normalized_entries.sort(key=lambda item: (-DTYPE_BYTE_SIZES[item[1]], item[0]))

    header_obj: dict[str, Any] = {}
    if clean_meta:
        header_obj["__metadata__"] = clean_meta

    cursor = 0
    for name, dtype, shape_tuple, buf in normalized_entries:
        end = cursor + len(buf)
        header_obj[name] = {
            "dtype": dtype,
            "shape": list(shape_tuple),
            "data_offsets": [cursor, end],
        }
        cursor = end

    header_bytes = json.dumps(
        header_obj, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    if align_header:
        rem = len(header_bytes) % SAFETENSORS_HEADER_ALIGN
        if rem != 0:
            header_bytes += b" " * (SAFETENSORS_HEADER_ALIGN - rem)
    if len(header_bytes) > MAX_HEADER_SIZE:
        raise SnapshotError(
            f"Serialized safetensors header length {len(header_bytes)} exceeds "
            f"MAX_HEADER_SIZE {MAX_HEADER_SIZE}"
        )

    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SnapshotError(f"Cannot create parent directory for {target}: {exc}") from exc

    prefix_bytes = struct.pack("<Q", len(header_bytes))

    def _write_stream(fh: _WritableBinaryStream) -> None:
        fh.write(prefix_bytes)
        fh.write(header_bytes)
        for _, _, _, buf in normalized_entries:
            if len(buf) > 0:
                fh.write(buf)
        fh.flush()
        os.fsync(fh.fileno())

    if atomic:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
                _write_stream(tmp_fh)
            os.replace(tmp_path, target)
            tmp_path = None
        except OSError as exc:
            raise SnapshotError(f"Failed atomic write to safetensors file {target}: {exc}") from exc
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
    else:
        try:
            with target.open("wb") as fh:
                _write_stream(fh)
        except OSError as exc:
            raise SnapshotError(f"Failed to write safetensors file {target}: {exc}") from exc

    total_bytes = SAFETENSORS_HEADER_LEN_BYTES + len(header_bytes) + cursor
    return {
        "path": str(target),
        "header_bytes": len(header_bytes),
        "payload_bytes": cursor,
        "total_bytes": total_bytes,
        "num_tensors": len(normalized_entries),
        "tensor_names": [item[0] for item in normalized_entries],
        "metadata": dict(clean_meta),
    }


def tensor_to_safetensor_record(tensor: Any) -> SafeTensorRecord:
    """Convert a PyTorch Tensor into a SafeTensorRecord without requiring numpy or safetensors."""
    torch = _require_torch()
    if not isinstance(tensor, torch.Tensor):
        raise SnapshotError(f"Expected torch.Tensor, got {type(tensor).__name__}")
    dtype_str = TORCH_DTYPE_NAME_TO_SAFETENSORS.get(str(tensor.dtype))
    if dtype_str is None:
        raise SnapshotError(f"Unsupported torch dtype for safetensors: {tensor.dtype}")
    t_cpu = tensor.detach().to(device="cpu").contiguous()
    shape = tuple(int(d) for d in t_cpu.shape)
    elem_size = DTYPE_BYTE_SIZES[dtype_str]
    swap_unit = _swap_unit_bytes(dtype_str)
    nbytes = t_cpu.numel() * elem_size
    if nbytes == 0:
        raw = b""
    else:
        raw = ctypes.string_at(t_cpu.data_ptr(), nbytes)
        if sys.byteorder != "little" and swap_unit > 1:
            raw = _byteswap_copy(raw, swap_unit)
    return SafeTensorRecord(dtype=dtype_str, shape=shape, data=raw)


def safetensor_record_to_torch(record: SafeTensorRecord, device: str | Any = "cpu") -> Any:
    """Convert a SafeTensorRecord into a PyTorch Tensor without requiring numpy or safetensors."""
    torch = _require_torch()
    if not isinstance(record, SafeTensorRecord):
        raise SnapshotError(f"Expected SafeTensorRecord, got {type(record).__name__}")
    dtype_attr = SAFETENSORS_TO_TORCH_DTYPE_ATTR.get(record.dtype)
    if dtype_attr is None or not hasattr(torch, dtype_attr):
        raise SnapshotError(f"Unsupported safetensors dtype for torch: {record.dtype!r}")
    target_dtype = getattr(torch, dtype_attr)
    elem_size = DTYPE_BYTE_SIZES[record.dtype]
    swap_unit = _swap_unit_bytes(record.dtype)
    shape_tuple, expected_bytes = _validate_shape_and_bytes(record.shape, elem_size, "record")
    norm_data = _as_contiguous_bytes_view(record.data, "record.data")
    if len(norm_data) != expected_bytes:
        raise SnapshotError(
            f"SafeTensorRecord byte length ({len(norm_data)}) != expected ({expected_bytes})"
        )
    if expected_bytes == 0:
        return torch.empty(shape_tuple, dtype=target_dtype, device=device)
    data = (
        _byteswap_copy(norm_data, swap_unit)
        if sys.byteorder != "little" and swap_unit > 1
        else norm_data
    )
    buf = bytearray(data)
    tensor = torch.frombuffer(buf, dtype=torch.uint8).view(target_dtype).reshape(shape_tuple)
    return tensor.to(device=device)


def hash_tokenizer_template(template: str | None) -> str:
    """Return canonical SHA-256 hex digest of a tokenizer chat template (or '' if empty)."""
    if template is None or template == "":
        return ""
    if not isinstance(template, str):
        raise SnapshotError(f"tokenizer template must be str or None, got {type(template).__name__}")
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def _require_identity_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if not _is_strict_int(value):
        raise SnapshotError(f"Invalid config field {name}: expected int (not bool), got {value!r}")
    iv = int(value)
    if min_value is not None and iv < min_value:
        raise SnapshotError(f"Invalid config field {name}: expected >= {min_value}, got {iv}")
    return iv


def _require_identity_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise SnapshotError(f"Invalid config field {name}: expected str, got {value!r}")
    return value


def _require_identity_int_seq(value: Any, name: str) -> list[int]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise SnapshotError(
            f"Invalid config field {name}: expected sequence of ints, got {value!r}"
        )
    return [_require_identity_int(elem, f"{name}[]") for elem in value]


def compute_snapshot_identity(
    config: MemTQwen4Config,
    tokenizer_template_sha256: str = "",
) -> str:
    """Compute deterministic SHA-256 identity binding architecture, MemT geometry, and template.

    Excludes runtime-only deployment knobs (backbone_precision, ple_device, ple_precision,
    sharded_ple_loader, attn_implementation, window_steps) so snapshots remain portable across
    Colab BF16/FP8/INT4 runtimes for the same model.
    """
    if not isinstance(tokenizer_template_sha256, str):
        raise SnapshotError(
            f"tokenizer_template_sha256 must be str, got {type(tokenizer_template_sha256).__name__}"
        )
    try:
        memt_cfg = config.memt
        backbone_cfg = config.backbone

        raw_softcap = memt_cfg.output_gate_softcap_limit
        if isinstance(raw_softcap, bool) or not isinstance(raw_softcap, (int, float)):
            raise SnapshotError(
                f"Invalid config field memt.output_gate_softcap_limit: got {raw_softcap!r}"
            )
        softcap = float(raw_softcap)
        if not math.isfinite(softcap):
            raise SnapshotError(f"output_gate_softcap_limit must be finite, got {softcap!r}")

        sqrt_erase = memt_cfg.stable_gdn2_sqrt_erase_gate
        if not isinstance(sqrt_erase, bool):
            raise SnapshotError(
                f"Invalid config field memt.stable_gdn2_sqrt_erase_gate: expected bool, "
                f"got {sqrt_erase!r}"
            )

        raw_archs = config.architectures
        if isinstance(raw_archs, (str, bytes)) or not isinstance(raw_archs, Sequence):
            raise SnapshotError(
                f"Invalid config field architectures: expected sequence of str, got {raw_archs!r}"
            )
        architectures = [_require_identity_str(a, "architectures[]") for a in raw_archs]

        num_experts = _require_identity_int(
            memt_cfg.num_memory_experts, "memt.num_memory_experts", min_value=1
        )
        num_heads = _require_identity_int(memt_cfg.num_heads, "memt.num_heads", min_value=1)
        head_dim = _require_identity_int(memt_cfg.head_dim, "memt.head_dim", min_value=1)
        gate_rank = _require_identity_int(memt_cfg.gate_rank, "memt.gate_rank", min_value=1)
        state_shape = (
            [1, num_heads, head_dim, head_dim]
            if num_experts == 1
            else [1, num_experts, num_heads, head_dim, head_dim]
        )

        payload = {
            "format": SNAPSHOT_FORMAT,
            "codec": SNAPSHOT_CODEC,
            "model_type": _require_identity_str(config.model_type, "model_type"),
            "architectures": architectures,
            "backbone": {
                "model_type": _require_identity_str(
                    backbone_cfg.model_type, "backbone.model_type"
                ),
                "text_model_type": _require_identity_str(
                    backbone_cfg.text_model_type, "backbone.text_model_type"
                ),
                "hidden_size": _require_identity_int(
                    backbone_cfg.hidden_size, "backbone.hidden_size", min_value=1
                ),
                "num_hidden_layers": _require_identity_int(
                    backbone_cfg.num_hidden_layers, "backbone.num_hidden_layers", min_value=1
                ),
                "vocab_size": _require_identity_int(
                    backbone_cfg.vocab_size, "backbone.vocab_size", min_value=1
                ),
                "hc_count": _require_identity_int(
                    backbone_cfg.hc_count, "backbone.hc_count", min_value=1
                ),
                "ple_layer_ids": _require_identity_int_seq(
                    backbone_cfg.ple_layer_ids, "backbone.ple_layer_ids"
                ),
            },
            "memt": {
                "memory_layer_indices": _require_identity_int_seq(
                    memt_cfg.memory_layer_indices, "memt.memory_layer_indices"
                ),
                "state_shape_per_layer": state_shape,
                "num_heads": num_heads,
                "head_dim": head_dim,
                "gate_rank": gate_rank,
                "num_memory_experts": num_experts,
                "gdn_version": _require_identity_str(memt_cfg.gdn_version, "memt.gdn_version"),
                "stable_gdn2_sqrt_erase_gate": sqrt_erase,
                "output_gate_type": _require_identity_str(
                    memt_cfg.output_gate_type, "memt.output_gate_type"
                ),
                "output_gate_softcap_limit": softcap,
                "linear_attention_state_policy": _require_identity_str(
                    memt_cfg.linear_attention_state_policy,
                    "memt.linear_attention_state_policy",
                ),
            },
            "tokenizer_template_sha256": tokenizer_template_sha256,
        }
    except SnapshotError:
        raise
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise SnapshotError(
            f"Invalid MemTQwen4Config passed to compute_snapshot_identity: {exc}"
        ) from exc

    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compute_legacy_snapshot_identity(
    config: MemTQwen4Config,
    tokenizer_template_sha256: str = "",
) -> str:
    """Compute exact legacy ``memt-memory-v1`` SHA-256 identity so existing 40 MiB Drive snapshots verify cleanly."""
    if not isinstance(tokenizer_template_sha256, str):
        raise SnapshotError(
            f"tokenizer_template_sha256 must be str, got {type(tokenizer_template_sha256).__name__}"
        )
    memt_cfg = config.memt
    backbone_cfg = config.backbone
    num_experts = _require_identity_int(
        memt_cfg.num_memory_experts, "memt.num_memory_experts", min_value=1
    )
    num_heads = _require_identity_int(memt_cfg.num_heads, "memt.num_heads", min_value=1)
    head_dim = _require_identity_int(memt_cfg.head_dim, "memt.head_dim", min_value=1)
    gate_rank = _require_identity_int(memt_cfg.gate_rank, "memt.gate_rank", min_value=1)
    state_shape = (
        [1, num_heads, head_dim, head_dim]
        if num_experts == 1
        else [1, num_experts, num_heads, head_dim, head_dim]
    )
    legacy_archs = [
        ("MemTQwen4MoeForCausalLM" if a == "StrataQQwen4MoeForCausalLM" else str(a))
        for a in config.architectures
    ]
    payload = {
        "format": "memt-memory-v1",
        "codec": SNAPSHOT_CODEC,
        "model_type": "memt_qwen4_moe",
        "architectures": legacy_archs,
        "backbone": {
            "model_type": _require_identity_str(backbone_cfg.model_type, "backbone.model_type"),
            "text_model_type": _require_identity_str(
                backbone_cfg.text_model_type, "backbone.text_model_type"
            ),
            "hidden_size": _require_identity_int(backbone_cfg.hidden_size, "backbone.hidden_size", min_value=1),
            "num_hidden_layers": _require_identity_int(
                backbone_cfg.num_hidden_layers, "backbone.num_hidden_layers", min_value=1
            ),
            "vocab_size": _require_identity_int(backbone_cfg.vocab_size, "backbone.vocab_size", min_value=1),
            "hc_count": _require_identity_int(backbone_cfg.hc_count, "backbone.hc_count", min_value=1),
            "ple_layer_ids": _require_identity_int_seq(backbone_cfg.ple_layer_ids, "backbone.ple_layer_ids"),
        },
        "memt": {
            "memory_layer_indices": _require_identity_int_seq(
                memt_cfg.memory_layer_indices, "memt.memory_layer_indices"
            ),
            "state_shape_per_layer": state_shape,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "gate_rank": gate_rank,
            "num_memory_experts": num_experts,
            "gdn_version": _require_identity_str(memt_cfg.gdn_version, "memt.gdn_version"),
            "stable_gdn2_sqrt_erase_gate": bool(memt_cfg.stable_gdn2_sqrt_erase_gate),
            "output_gate_type": _require_identity_str(memt_cfg.output_gate_type, "memt.output_gate_type"),
            "output_gate_softcap_limit": float(memt_cfg.output_gate_softcap_limit),
            "linear_attention_state_policy": _require_identity_str(
                memt_cfg.linear_attention_state_policy, "memt.linear_attention_state_policy"
            ),
        },
        "tokenizer_template_sha256": tokenizer_template_sha256,
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _append_fp32_scalar(out: array.array[float], item: Any) -> None:
    try:
        fval = float(item)
    except OverflowError as exc:
        raise SnapshotError(f"Numeric value {item!r} overflows FP32") from exc
    if math.isfinite(fval):
        try:
            packed = struct.pack("<f", fval)
        except OverflowError as exc:
            raise SnapshotError(f"Numeric value {item!r} overflows FP32") from exc
        (f32_val,) = struct.unpack("<f", packed)
        if not math.isfinite(f32_val):
            raise SnapshotError(f"Numeric value {item!r} overflows FP32")
        out.append(f32_val)
    else:
        # Preserve explicit non-finite float("nan") / float("inf") / float("-inf")
        # so save_memory_snapshot(..., check_finite=False) retains them cleanly.
        out.append(fval)


def _infer_nested_shape_and_flatten(values: Any, out: array.array[float]) -> tuple[int, ...]:
    if isinstance(values, (list, tuple)):
        n = len(values)
        if n == 0:
            return (0,)
        first = values[0]
        if isinstance(first, (list, tuple)):
            sub_shape = _infer_nested_shape_and_flatten(first, out)
            for item in values[1:]:
                if not isinstance(item, (list, tuple)):
                    raise SnapshotError("Ragged nested sequence (mixed scalar and nested list)")
                item_shape = _infer_nested_shape_and_flatten(item, out)
                if item_shape != sub_shape:
                    raise SnapshotError(
                        f"Ragged nested sequence: expected sub-shape {sub_shape}, got {item_shape}"
                    )
            return (n, *sub_shape)
        # Leaf level: all elements must be int|float (not bool)
        for item in values:
            if isinstance(item, (list, tuple)):
                raise SnapshotError("Ragged nested sequence (mixed scalar and nested list)")
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise SnapshotError(
                    f"Nested tensor values must be numeric int/float (not bool), got {item!r}"
                )
            _append_fp32_scalar(out, item)
        return (n,)
    if isinstance(values, bool) or not isinstance(values, (int, float)):
        raise SnapshotError(f"Unsupported tensor value type: {type(values).__name__}")
    _append_fp32_scalar(out, values)
    return ()


def pack_fp32_tensor(values: Any) -> tuple[tuple[int, ...], bytes]:
    """Pack a supported tensor representation into canonical (shape, little_endian_f32_bytes).

    Supports:
    - Duck-typed LayerMemoryState (`.shape` and `.to_fp32_bytes()`)
    - Duck-typed torch.Tensor (coerced to contiguous CPU FP32 without numpy)
    - Explicit 2-tuple `(shape, raw_bytes | bytearray | memoryview | array('f'))`
    - Nested Python lists/tuples of ints/floats (rejecting bools and ragged shapes)
    """
    # 1. Duck-typed LayerMemoryState
    if hasattr(values, "to_fp32_bytes") and hasattr(values, "shape") and callable(values.to_fp32_bytes):
        shape_tuple, expected_bytes = _validate_shape_and_bytes(values.shape, 4, "state")
        raw = bytes(_as_contiguous_bytes_view(values.to_fp32_bytes(), "state"))
        if len(raw) != expected_bytes:
            raise SnapshotError(
                f"LayerMemoryState byte length ({len(raw)}) != expected ({expected_bytes})"
            )
        return shape_tuple, raw

    # 2. Duck-typed torch.Tensor (only checks sys.modules, never imports torch)
    if _is_torch_tensor(values):
        torch = _require_torch()
        t_fp32 = values.detach().to(device="cpu", dtype=torch.float32).contiguous()
        rec = tensor_to_safetensor_record(t_fp32)
        return rec.shape, rec.data

    # 3. Explicit packed 2-tuple (shape, bytes | bytearray | memoryview | array('f'))
    if (
        isinstance(values, tuple)
        and len(values) == 2
        and isinstance(values[0], (tuple, list))
        and isinstance(values[1], (bytes, bytearray, memoryview, array.array))
    ):
        shape_in, raw_in = values
        shape_tuple, expected_bytes = _validate_shape_and_bytes(shape_in, 4, "packed_tensor")
        if isinstance(raw_in, array.array):
            if raw_in.typecode != "f":
                raise SnapshotError(
                    f"Packed array.array must have typecode 'f', got {raw_in.typecode!r}"
                )
            if sys.byteorder == "little":
                raw_bytes = raw_in.tobytes()
            else:
                copy_arr = array.array("f", raw_in)
                copy_arr.byteswap()
                raw_bytes = copy_arr.tobytes()
        elif isinstance(raw_in, memoryview):
            raw_bytes = bytes(_as_contiguous_bytes_view(raw_in, "packed_tensor"))
        else:
            raw_bytes = bytes(raw_in)
        if len(raw_bytes) != expected_bytes:
            raise SnapshotError(
                f"Packed FP32 payload length ({len(raw_bytes)}) != expected ({expected_bytes}) "
                f"for shape {shape_tuple}"
            )
        return shape_tuple, raw_bytes

    # 4. Nested Python list/tuple (or scalar float/int)
    buf = array.array("f")
    shape_tuple = _infer_nested_shape_and_flatten(values, buf)
    if sys.byteorder != "little":
        buf.byteswap()
    return shape_tuple, buf.tobytes()


def _build_empty_nested(shape: tuple[int, ...]) -> list[Any]:
    if not shape or shape[0] == 0:
        return []
    if len(shape) == 1:
        return []
    return [_build_empty_nested(shape[1:]) for _ in range(shape[0])]


def unpack_fp32_tensor(
    shape: Sequence[int],
    raw_bytes: bytes | bytearray | memoryview,
    as_torch: bool = False,
) -> Any:
    """Unpack little-endian FP32 bytes into nested Python floats or a torch.float32 Tensor."""
    shape_tuple, expected_bytes = _validate_shape_and_bytes(shape, 4, "fp32_tensor")
    norm_bytes = _as_contiguous_bytes_view(raw_bytes, "raw_bytes")
    if len(norm_bytes) != expected_bytes:
        raise SnapshotError(
            f"FP32 payload length ({len(norm_bytes)}) != expected ({expected_bytes}) "
            f"for shape {shape_tuple}"
        )

    if as_torch:
        torch = _require_torch()
        if expected_bytes == 0:
            return torch.empty(shape_tuple, dtype=torch.float32)
        data = (
            _byteswap_copy(norm_bytes, 4)
            if sys.byteorder != "little"
            else norm_bytes
        )
        return torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(shape_tuple)

    if expected_bytes == 0:
        return _build_empty_nested(shape_tuple)

    arr = array.array("f")
    arr.frombytes(norm_bytes)
    if sys.byteorder != "little":
        arr.byteswap()
    if len(shape_tuple) == 0:
        return float(arr[0])

    nested: list[Any] = arr.tolist()
    for dim in reversed(shape_tuple[1:]):
        nested = [nested[i : i + dim] for i in range(0, len(nested), dim)]
    return nested


def save_memory_snapshot(
    path: str | Path,
    states: Mapping[int, Any],
    identity: str,
    extra_metadata: Mapping[str, str] | None = None,
    *,
    check_finite: bool = True,
    atomic: bool = True,
) -> dict[str, Any]:
    """Serialize per-layer FP32 memory states into a memt-memory-v1 .safetensors snapshot."""
    if not isinstance(identity, str) or identity.strip() == "":
        raise SnapshotError(f"Snapshot identity must be a non-empty string, got {identity!r}")
    if not isinstance(states, Mapping):
        raise SnapshotError(f"states must be a mapping of layer_idx -> tensor, got {type(states).__name__}")

    metadata: dict[str, str] = {
        "format": SNAPSHOT_FORMAT,
        "identity": identity,
        "codec": SNAPSHOT_CODEC,
    }
    if extra_metadata is not None:
        if not isinstance(extra_metadata, Mapping):
            raise SnapshotError(
                f"extra_metadata must be a mapping, got {type(extra_metadata).__name__}"
            )
        for ek, ev in extra_metadata.items():
            if not isinstance(ek, str) or not isinstance(ev, str):
                raise SnapshotError(
                    f"extra_metadata must map str -> str, got {ek!r}: {ev!r}"
                )
            if ek in RESERVED_METADATA_KEYS:
                raise SnapshotError(
                    f"extra_metadata cannot override reserved key {ek!r} "
                    f"(reserved: {sorted(RESERVED_METADATA_KEYS)})"
                )
            metadata[ek] = ev

    zero_buf_cache: dict[int, bytes] = {}
    records: dict[str, SafeTensorRecord] = {}
    layer_indices: list[int] = []

    for layer_idx, state_obj in states.items():
        if not _is_strict_int(layer_idx) or layer_idx < 0:
            raise SnapshotError(
                f"Memory layer index must be a non-negative integer, got {layer_idx!r}"
            )
        key = f"memory.{layer_idx}"
        layer_indices.append(int(layer_idx))

        # Fast path for lazy-zero LayerMemoryState without allocating redundant buffers.
        known_zero = False
        if (
            hasattr(state_obj, "is_materialized")
            and hasattr(state_obj, "backend")
            and getattr(state_obj, "backend", None) == "python"
            and not getattr(state_obj, "is_materialized", True)
            and hasattr(state_obj, "shape")
        ):
            shape_tuple = _validate_memory_state_shape(state_obj.shape, key)
            nbytes = math.prod(shape_tuple) * 4
            raw_bytes = zero_buf_cache.get(nbytes)
            if raw_bytes is None:
                raw_bytes = bytes(nbytes)
                zero_buf_cache[nbytes] = raw_bytes
            known_zero = True
        else:
            shape_tuple, raw_bytes = pack_fp32_tensor(state_obj)
            shape_tuple = _validate_memory_state_shape(shape_tuple, key)

        if check_finite and not known_zero:
            _assert_all_finite_fp32_le(raw_bytes, key)

        records[key] = SafeTensorRecord(dtype="F32", shape=shape_tuple, data=raw_bytes)

    summary = write_safetensors_file(path, records, metadata=metadata, atomic=atomic)
    summary["format"] = SNAPSHOT_FORMAT
    summary["identity"] = identity
    summary["codec"] = SNAPSHOT_CODEC
    summary["layers"] = sorted(layer_indices)
    return summary


def _validate_snapshot_metadata(
    metadata: Mapping[str, str],
    *,
    expected_identity: str | Sequence[str] | None = None,
    expected_codec: str | None = SNAPSHOT_CODEC,
    require_codec: bool = False,
) -> None:
    fmt = metadata.get("format")
    if fmt not in ALLOWED_SNAPSHOT_FORMATS:
        raise SnapshotError(
            f"Unsupported snapshot format {fmt!r}; expected one of {sorted(ALLOWED_SNAPSHOT_FORMATS)}"
        )
    identity = metadata.get("identity")
    if not isinstance(identity, str) or identity.strip() == "":
        raise SnapshotError("Snapshot metadata is missing a non-empty 'identity' field")
    if expected_identity is not None:
        if isinstance(expected_identity, str):
            if identity != expected_identity:
                raise SnapshotError(
                    f"Snapshot identity mismatch: expected {expected_identity!r}, got {identity!r}"
                )
        else:
            accepted = set(expected_identity)
            if identity not in accepted:
                raise SnapshotError(
                    f"Snapshot identity mismatch: expected one of {sorted(accepted)!r}, got {identity!r}"
                )
    if "codec" in metadata:
        codec = metadata["codec"]
        if codec.strip() == "":
            raise SnapshotError("Snapshot metadata 'codec' field cannot be empty")
        if expected_codec is not None and codec != expected_codec:
            raise SnapshotError(
                f"Snapshot codec mismatch: expected {expected_codec!r}, got {codec!r}"
            )
    elif require_codec:
        raise SnapshotError(
            f"Snapshot metadata is missing required 'codec' field (expected {expected_codec!r})"
        )


def load_memory_snapshot(
    path: str | Path,
    expected_identity: str | Sequence[str] | None = None,
    *,
    expected_codec: str | None = SNAPSHOT_CODEC,
    require_codec: bool = False,
    check_finite: bool = True,
    max_header_size: int = MAX_HEADER_SIZE,
) -> tuple[dict[int, tuple[tuple[int, ...], bytes]], dict[str, str]]:
    """Load and validate a memt-memory-v1 .safetensors snapshot.

    Returns (states_by_layer_idx, metadata) where each state entry is (shape, fp32_le_bytes).
    """
    records, metadata = read_safetensors_file(path, max_header_size=max_header_size)
    _validate_snapshot_metadata(
        metadata,
        expected_identity=expected_identity,
        expected_codec=expected_codec,
        require_codec=require_codec,
    )

    raw_states: dict[int, tuple[tuple[int, ...], bytes]] = {}
    for key, record in records.items():
        match = MEMORY_TENSOR_KEY_RE.fullmatch(key)
        if match is None:
            raise SnapshotError(
                f"Invalid memory snapshot tensor key {key!r}; expected canonical 'memory.<idx>'"
            )
        if record.dtype != "F32":
            raise SnapshotError(
                f"Memory snapshot tensor {key!r} must have dtype 'F32', got {record.dtype!r}"
            )
        shape_tuple = _validate_memory_state_shape(record.shape, key)
        if check_finite:
            _assert_all_finite_fp32_le(record.data, key)
        layer_idx = int(match.group(1))
        raw_states[layer_idx] = (shape_tuple, record.data)

    ordered_states = {idx: raw_states[idx] for idx in sorted(raw_states)}
    return ordered_states, metadata


def inspect_memory_snapshot(
    path: str | Path,
    expected_identity: str | Sequence[str] | None = None,
    *,
    expected_codec: str | None = SNAPSHOT_CODEC,
    require_codec: bool = False,
    max_header_size: int = MAX_HEADER_SIZE,
) -> dict[str, Any]:
    """Inspect and validate a memt-memory-v1 snapshot header in O(1) memory (zero payload read)."""
    descriptors, metadata, payload_offset, file_size = read_safetensors_header(
        path, max_header_size=max_header_size
    )
    _validate_snapshot_metadata(
        metadata,
        expected_identity=expected_identity,
        expected_codec=expected_codec,
        require_codec=require_codec,
    )

    layers: dict[int, dict[str, Any]] = {}
    for key, desc in descriptors.items():
        match = MEMORY_TENSOR_KEY_RE.fullmatch(key)
        if match is None:
            raise SnapshotError(
                f"Invalid memory snapshot tensor key {key!r}; expected canonical 'memory.<idx>'"
            )
        dtype = str(desc["dtype"])
        if dtype != "F32":
            raise SnapshotError(
                f"Memory snapshot tensor {key!r} must have dtype 'F32', got {dtype!r}"
            )
        shape_tuple = _validate_memory_state_shape(desc["shape"], key)
        start, end = desc["data_offsets"]
        layer_idx = int(match.group(1))
        layers[layer_idx] = {
            "key": key,
            "dtype": dtype,
            "shape": list(shape_tuple),
            "nbytes": end - start,
        }

    ordered_layer_ids = sorted(layers)
    payload_bytes = file_size - payload_offset
    return {
        "path": str(Path(path)),
        "format": metadata["format"],
        "identity": metadata["identity"],
        "codec": metadata.get("codec", ""),
        "metadata": dict(metadata),
        "num_layers": len(ordered_layer_ids),
        "layer_indices": ordered_layer_ids,
        "layers": {str(idx): layers[idx] for idx in ordered_layer_ids},
        "header_bytes": payload_offset - SAFETENSORS_HEADER_LEN_BYTES,
        "payload_bytes": payload_bytes,
        "payload_mib": round(payload_bytes / (1024.0 * 1024.0), 4),
        "file_size": file_size,
        "is_empty": len(ordered_layer_ids) == 0,
    }
