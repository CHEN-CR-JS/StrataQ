"""Layer-2 PLE CPU offload, exact N-gram table sizing, and O(1)-RAM sharded streaming loader.

Clean-room MIT implementation derived strictly from the published MemT-1.0 / Qwen4-35B-A3B
architectural specification and public Apache-2.0 Hugging Face transformers >= 5.27.1 APIs.
Pure Python 3.11+ standard library at import time (lazy PyTorch import only inside tensor loaders).
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from strataq.config import (
    ALLOWED_PLE_PRECISIONS,
    ConfigValidationError,
    MemTQwen4Config,
)
from strataq.snapshot import (
    DTYPE_BYTE_SIZES,
    SAFETENSORS_TO_TORCH_DTYPE_ATTR,
    SafeTensorRecord,
    SnapshotError,
    read_safetensors_header,
    safetensor_record_to_torch,
)

__all__ = [
    "PLE_BYTES_PER_ELEM",
    "PLE_MERGED_KEY_RE",
    "PLE_NGRAM_PARAM_SUFFIX",
    "PLE_SAFETENSORS_DTYPES",
    "PLE_SHARD_KEY_RE",
    "PLEOffloadError",
    "PLEShardEntry",
    "PLEShardLoadPlan",
    "PLETableSpec",
    "build_ple_device_map",
    "compute_ple_layer_multipliers",
    "compute_ple_shard_row_ranges",
    "compute_ple_table_specs",
    "find_consecutive_primes",
    "get_no_placement_params",
    "get_ple_zero_based_layer_indices",
    "load_ple_index_map",
    "plan_sharded_ple_load",
    "prepare_ple_forward_kwargs",
    "stream_load_ple_shards_into_tensor",
    "stream_read_ple_shards_raw",
]


class PLEOffloadError(ValueError):
    """Raised when Layer-2 PLE sizing, device mapping, sharded loading, or forwarding is invalid."""


PLE_NGRAM_PARAM_SUFFIX: Final[str] = "ple.ple_embedding.ngram_embedding.weight"
PLE_BYTES_PER_ELEM: Final[dict[str, int]] = {"bf16": 2, "fp8": 1}
PLE_SAFETENSORS_DTYPES: Final[dict[str, tuple[str, ...]]] = {
    "bf16": ("BF16",),
    "fp8": ("F8_E4M3", "F8_E5M2", "U8"),
}
PLE_SHARD_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<prefix>(?:model\.(?:language_model\.)?)?)"
    r"layers\.(?P<layer_idx>0|[1-9][0-9]*)"
    r"\.ple\.ple_embedding\.ngram_embedding\.shard_(?P<shard_idx>0|[1-9][0-9]*)\.weight$"
)
PLE_MERGED_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<prefix>(?:model\.(?:language_model\.)?)?)"
    r"layers\.(?P<layer_idx>0|[1-9][0-9]*)"
    r"\.ple\.ple_embedding\.ngram_embedding\.weight$"
)

# Deterministic Miller-Rabin witness bases (provably exact for all n < 3.317e24).
_MR_BASES: Final[tuple[int, ...]] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
_SMALL_PRIMES: Final[tuple[int, ...]] = (
    2,
    3,
    5,
    7,
    11,
    13,
    17,
    19,
    23,
    29,
    31,
    37,
    41,
    43,
    47,
    53,
    59,
    61,
    67,
    71,
    73,
    79,
    83,
    89,
    97,
)

# SplitMix64 constants matching Qwen4 PLE multiplier initialization.
_MASK64: Final[int] = (1 << 64) - 1
_SPLITMIX_GAMMA: Final[int] = 0x9E3779B97F4A7C15
_SPLITMIX_M1: Final[int] = 0xBF58476D1CE4E5B9
_SPLITMIX_M2: Final[int] = 0x94D049BB133111EB
_PLE_PRIME_1: Final[int] = 10007

_GPU_DEVICE_PREFIXES: Final[tuple[str, ...]] = ("cuda", "gpu", "mps", "xpu", "npu")
_PLE_SIBLING_SUBMODULES: Final[tuple[str, ...]] = (
    "attn_hyper_connection",
    "linear_attn",
    "mlp_hyper_connection",
    "mlp",
    "ple.key_proj",
    "ple.value_proj",
    "ple.norm_key",
    "ple.norm_query",
    "ple.norm_conv",
    "ple.conv1d",
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_pos_int(value: Any, name: str) -> int:
    if not _is_strict_int(value) or value <= 0:
        raise PLEOffloadError(f"{name} must be a positive integer (not bool), got {value!r}")
    return int(value)


def _require_nonneg_int(value: Any, name: str) -> int:
    if not _is_strict_int(value) or value < 0:
        raise PLEOffloadError(f"{name} must be a non-negative integer (not bool), got {value!r}")
    return int(value)


def _require_finite_float(
    value: Any,
    name: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PLEOffloadError(f"{name} must be a finite number (not bool), got {value!r}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise PLEOffloadError(f"{name} overflows float64: {value!r}") from exc
    if not math.isfinite(fval):
        raise PLEOffloadError(f"{name} must be finite (not NaN/Inf), got {value!r}")
    if strictly_positive and fval <= 0.0:
        raise PLEOffloadError(f"{name} must be strictly positive, got {value!r}")
    if non_negative and fval < 0.0:
        raise PLEOffloadError(f"{name} must be non-negative, got {value!r}")
    return fval


def _validate_config(config: MemTQwen4Config) -> None:
    if not isinstance(config, MemTQwen4Config):
        raise PLEOffloadError(
            f"config must be a MemTQwen4Config instance, got {type(config).__name__}"
        )
    try:
        config.validate(strict=False)
    except ConfigValidationError as exc:
        raise PLEOffloadError(str(exc)) from exc


def _is_prime(n: int) -> bool:
    """Deterministic exact primality test (trial division < 1e6, Miller-Rabin >= 1e6)."""
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False
    if n < 1_000_000:
        limit = math.isqrt(n)
        d = 101
        while d <= limit:
            if n % d == 0 or n % (d + 2) == 0:
                return False
            d += 6
        return True

    # Write n - 1 = 2^s * d with d odd.
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for base in _MR_BASES:
        if base >= n:
            continue
        x = pow(base, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_consecutive_primes(
    start_inclusive: int,
    count: int,
    skip: int = 0,
) -> tuple[int, ...]:
    """Return `count` consecutive prime numbers >= `start_inclusive`, skipping the first `skip`."""
    start = _require_pos_int(start_inclusive, "start_inclusive")
    cnt = _require_nonneg_int(count, "count")
    skp = _require_nonneg_int(skip, "skip")
    needed = skp + cnt
    if cnt == 0:
        return ()

    primes: list[int] = []
    cand = max(2, start)
    if cand == 2:
        primes.append(2)
        cand = 3
    elif (cand & 1) == 0:
        cand += 1

    while len(primes) < needed:
        if _is_prime(cand):
            primes.append(cand)
        cand += 2

    return tuple(primes[skp:])


def compute_ple_layer_multipliers(
    vocab_size: int,
    ngram_size: int,
    ple_layer_index: int = 0,
    seed: int = 1234,
) -> tuple[int, ...]:
    """Compute exact SplitMix64 N-gram hash multipliers matching Qwen4 PLE initialization."""
    _require_pos_int(vocab_size, "vocab_size")
    ng = _require_pos_int(ngram_size, "ngram_size")
    layer_ord = _require_nonneg_int(ple_layer_index, "ple_layer_index")
    if not _is_strict_int(seed):
        raise PLEOffloadError(f"seed must be an integer (not bool), got {seed!r}")

    state = (int(seed) + layer_ord * _PLE_PRIME_1) & _MASK64
    multipliers: list[int] = []
    for _ in range(ng):
        state = (state + _SPLITMIX_GAMMA) & _MASK64
        z = state
        z = ((z ^ (z >> 30)) * _SPLITMIX_M1) & _MASK64
        z = ((z ^ (z >> 27)) * _SPLITMIX_M2) & _MASK64
        z = (z ^ (z >> 31)) & _MASK64
        # Odd positive 63-bit multiplier matching HF/SGLang PLE hashing.
        mult = (z & ((1 << 63) - 1)) | 1
        multipliers.append(int(mult))
    return tuple(multipliers)


def compute_ple_shard_row_ranges(
    padded_vocab_size: int,
    split_ngram_parts: int,
) -> tuple[tuple[int, int], ...]:
    """Compute exact contiguous [row_start, row_end) intervals matching torch.chunk(dim=0)."""
    vocab = _require_pos_int(padded_vocab_size, "padded_vocab_size")
    parts = _require_pos_int(split_ngram_parts, "split_ngram_parts")
    shard_size = (vocab + parts - 1) // parts
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < vocab:
        end = min(start + shard_size, vocab)
        ranges.append((start, end))
        start = end
    return tuple(ranges)


@dataclass(frozen=True)
class PLETableSpec:
    """Exact architectural sizing and shard geometry for a single PLE N-gram embedding table."""

    ple_layer_id_one_based: int
    layer_idx: int
    ple_layer_index: int
    param_name: str
    ngram_size: int
    heads_per_ngram: int
    ngram_heads: int
    ple_embed_dim: int
    head_dim_per_ngram: int
    ngram_vocab_size_base: int
    padding_divisor: int
    split_ngram_parts: int
    head_vocab_sizes: tuple[int, ...]
    head_offsets: tuple[int, ...]
    raw_vocab_size: int
    padded_vocab_size: int
    table_shape: tuple[int, int]
    total_params: int
    bf16_bytes: int
    fp8_bytes: int
    active_precision: str
    active_bytes: int
    shard_row_ranges: tuple[tuple[int, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ple_layer_id_one_based": self.ple_layer_id_one_based,
            "layer_idx": self.layer_idx,
            "ple_layer_index": self.ple_layer_index,
            "param_name": self.param_name,
            "ngram_size": self.ngram_size,
            "heads_per_ngram": self.heads_per_ngram,
            "ngram_heads": self.ngram_heads,
            "ple_embed_dim": self.ple_embed_dim,
            "head_dim_per_ngram": self.head_dim_per_ngram,
            "ngram_vocab_size_base": self.ngram_vocab_size_base,
            "padding_divisor": self.padding_divisor,
            "split_ngram_parts": self.split_ngram_parts,
            "head_vocab_sizes": list(self.head_vocab_sizes),
            "head_offsets": list(self.head_offsets),
            "raw_vocab_size": self.raw_vocab_size,
            "padded_vocab_size": self.padded_vocab_size,
            "table_shape": list(self.table_shape),
            "total_params": self.total_params,
            "bf16_bytes": self.bf16_bytes,
            "fp8_bytes": self.fp8_bytes,
            "active_precision": self.active_precision,
            "active_bytes": self.active_bytes,
            "num_shards": len(self.shard_row_ranges),
            "shard_row_ranges": [list(r) for r in self.shard_row_ranges],
        }


@dataclass(frozen=True)
class PLEShardEntry:
    """Descriptor for one on-disk PLE N-gram shard tensor."""

    layer_idx: int
    shard_idx: int
    tensor_key: str
    file_path: str
    row_start: int
    row_end: int
    num_rows: int
    head_dim_per_ngram: int
    estimated_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "shard_idx": self.shard_idx,
            "tensor_key": self.tensor_key,
            "file_path": self.file_path,
            "row_start": self.row_start,
            "row_end": self.row_end,
            "num_rows": self.num_rows,
            "head_dim_per_ngram": self.head_dim_per_ngram,
            "estimated_bytes": self.estimated_bytes,
        }


@dataclass(frozen=True)
class PLEShardLoadPlan:
    """Memory-safe sharded PLE loading plan with exact naive-concat vs streaming RAM estimates."""

    table_specs: tuple[PLETableSpec, ...]
    shards: tuple[PLEShardEntry, ...]
    target_precision: str
    total_table_bytes: int
    max_single_shard_bytes: int
    base_host_overhead_gb: float
    naive_concat_peak_host_ram_gb: float
    streaming_peak_host_ram_gb: float
    ram_saved_gb: float
    host_ram_gb: float | None
    naive_fits_host_ram: bool | None
    streaming_fits_host_ram: bool | None
    warnings: tuple[str, ...]
    sharded_ple_loader: bool = True

    @property
    def peak_host_ram_gb(self) -> float:
        return (
            self.streaming_peak_host_ram_gb
            if self.sharded_ple_loader
            else self.naive_concat_peak_host_ram_gb
        )

    @property
    def fits_host_ram(self) -> bool | None:
        return (
            self.streaming_fits_host_ram
            if self.sharded_ple_loader
            else self.naive_fits_host_ram
        )

    def spec_for_layer(self, layer_idx: int) -> PLETableSpec:
        if not _is_strict_int(layer_idx):
            raise PLEOffloadError(f"layer_idx must be an integer, got {layer_idx!r}")
        for spec in self.table_specs:
            if spec.layer_idx == layer_idx:
                return spec
        raise PLEOffloadError(
            f"Layer {layer_idx} is not a PLE layer in this plan "
            f"(available: {[s.layer_idx for s in self.table_specs]})"
        )

    def shards_for_layer(self, layer_idx: int) -> tuple[PLEShardEntry, ...]:
        self.spec_for_layer(layer_idx)
        return tuple(
            sorted(
                (entry for entry in self.shards if entry.layer_idx == layer_idx),
                key=lambda e: e.shard_idx,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_specs": [s.to_dict() for s in self.table_specs],
            "shards": [e.to_dict() for e in self.shards],
            "target_precision": self.target_precision,
            "total_table_bytes": self.total_table_bytes,
            "max_single_shard_bytes": self.max_single_shard_bytes,
            "base_host_overhead_gb": self.base_host_overhead_gb,
            "naive_concat_peak_host_ram_gb": self.naive_concat_peak_host_ram_gb,
            "streaming_peak_host_ram_gb": self.streaming_peak_host_ram_gb,
            "peak_host_ram_gb": self.peak_host_ram_gb,
            "ram_saved_gb": self.ram_saved_gb,
            "host_ram_gb": self.host_ram_gb,
            "naive_fits_host_ram": self.naive_fits_host_ram,
            "streaming_fits_host_ram": self.streaming_fits_host_ram,
            "fits_host_ram": self.fits_host_ram,
            "sharded_ple_loader": self.sharded_ple_loader,
            "warnings": list(self.warnings),
        }


def get_no_placement_params(config: MemTQwen4Config) -> tuple[str, ...]:
    """Return parameter suffixes pinned off GPU via Qwen4MoePreTrainedModel._no_placement_params."""
    _validate_config(config)
    if config.backbone.ple_layer_ids:
        return (PLE_NGRAM_PARAM_SUFFIX,)
    return ()


def get_ple_zero_based_layer_indices(config: MemTQwen4Config) -> tuple[int, ...]:
    """Convert 1-indexed backbone.ple_layer_ids (e.g. (2,)) to sorted 0-based layer indices."""
    _validate_config(config)
    return tuple(sorted(pid - 1 for pid in config.backbone.ple_layer_ids))


def compute_ple_table_specs(
    config: MemTQwen4Config,
    *,
    padding_divisor_override: int | None = None,
) -> tuple[PLETableSpec, ...]:
    """Compute exact per-layer PLE N-gram table specs using exact integer ceiling padding.

    Never hardcodes 160,003,200 or 160,003,584: parameterizes directly from
    `config.backbone.make_ngram_vocab_size_divisible_by` (or `padding_divisor_override`).
    """
    _validate_config(config)
    bb = config.backbone
    if not bb.ple_layer_ids:
        return ()

    if config.ple_precision not in ALLOWED_PLE_PRECISIONS:
        raise PLEOffloadError(
            f"Unsupported ple_precision {config.ple_precision!r}; "
            f"expected one of {sorted(ALLOWED_PLE_PRECISIONS)}"
        )

    divisor = (
        bb.make_ngram_vocab_size_divisible_by
        if padding_divisor_override is None
        else _require_pos_int(padding_divisor_override, "padding_divisor_override")
    )
    ngram_heads = (bb.ngram_size - 1) * bb.heads_per_ngram
    ple_embed_dim = bb.resolved_ple_embed_dim
    if ngram_heads < 1 or ple_embed_dim % ngram_heads != 0:
        raise PLEOffloadError(
            f"PLE embed_dim ({ple_embed_dim}) must be divisible by ngram_heads ({ngram_heads})"
        )
    head_dim_per_ngram = ple_embed_dim // ngram_heads
    elem_bytes = PLE_BYTES_PER_ELEM[config.ple_precision]

    specs: list[PLETableSpec] = []
    for ple_ord, one_based_id in enumerate(bb.ple_layer_ids):
        layer_idx = one_based_id - 1
        head_primes = find_consecutive_primes(
            start_inclusive=bb.ngram_vocab_size_base,
            count=ngram_heads,
            skip=ple_ord * ngram_heads,
        )
        offsets: list[int] = []
        running = 0
        for p_size in head_primes:
            offsets.append(running)
            running += p_size
        raw_vocab = running
        padded_vocab = ((raw_vocab + divisor - 1) // divisor) * divisor
        total_params = padded_vocab * head_dim_per_ngram
        bf16_bytes = total_params * PLE_BYTES_PER_ELEM["bf16"]
        fp8_bytes = total_params * PLE_BYTES_PER_ELEM["fp8"]
        active_bytes = total_params * elem_bytes
        shard_ranges = compute_ple_shard_row_ranges(padded_vocab, bb.split_ngram_parts)
        specs.append(
            PLETableSpec(
                ple_layer_id_one_based=one_based_id,
                layer_idx=layer_idx,
                ple_layer_index=ple_ord,
                param_name=f"model.layers.{layer_idx}.{PLE_NGRAM_PARAM_SUFFIX}",
                ngram_size=bb.ngram_size,
                heads_per_ngram=bb.heads_per_ngram,
                ngram_heads=ngram_heads,
                ple_embed_dim=ple_embed_dim,
                head_dim_per_ngram=head_dim_per_ngram,
                ngram_vocab_size_base=bb.ngram_vocab_size_base,
                padding_divisor=divisor,
                split_ngram_parts=bb.split_ngram_parts,
                head_vocab_sizes=head_primes,
                head_offsets=tuple(offsets),
                raw_vocab_size=raw_vocab,
                padded_vocab_size=padded_vocab,
                table_shape=(padded_vocab, head_dim_per_ngram),
                total_params=total_params,
                bf16_bytes=bf16_bytes,
                fp8_bytes=fp8_bytes,
                active_precision=config.ple_precision,
                active_bytes=active_bytes,
                shard_row_ranges=shard_ranges,
            )
        )
    return tuple(specs)


def _validate_device_spec(device: str | int, name: str, *, forbid_meta_disk: bool = True) -> str | int:
    if isinstance(device, bool):
        raise PLEOffloadError(f"{name} cannot be bool, got {device!r}")
    if isinstance(device, int):
        if device < 0:
            raise PLEOffloadError(f"{name} GPU ordinal must be >= 0, got {device!r}")
        return int(device)
    if not isinstance(device, str) or device.strip() == "":
        raise PLEOffloadError(f"{name} must be a non-empty device string or int, got {device!r}")
    cleaned = device.strip()
    base = cleaned.split(":", 1)[0].lower()
    if forbid_meta_disk and base in ("meta", "disk"):
        raise PLEOffloadError(f"{name} cannot be {cleaned!r}; specify 'cpu' or an accelerator")
    return cleaned


def _is_gpu_device(device: str | int) -> bool:
    if isinstance(device, int) and not isinstance(device, bool):
        return True
    if not isinstance(device, str):
        return False
    base = device.strip().split(":", 1)[0].lower()
    return base in _GPU_DEVICE_PREFIXES


def build_ple_device_map(
    config: MemTQwen4Config,
    primary_device: str | int = "cuda:0",
    ple_device: str | int | None = None,
    *,
    include_lm_head: bool = True,
    model_prefix: str = "model",
    allow_gpu_ple: bool = False,
) -> dict[str, str | int]:
    """Build a conflict-free Hugging Face Accelerate device_map pinning PLE N-gram tables to CPU.

    Avoids parent/child placement conflicts by mapping non-table submodules of each PLE layer
    individually to `primary_device` while pinning `...ple.ple_embedding.ngram_embedding.weight`
    to `ple_device` (default `"cpu"`).
    """
    _validate_config(config)
    if not isinstance(include_lm_head, bool):
        raise PLEOffloadError(f"include_lm_head must be bool, got {include_lm_head!r}")
    if not isinstance(allow_gpu_ple, bool):
        raise PLEOffloadError(f"allow_gpu_ple must be bool, got {allow_gpu_ple!r}")
    if not isinstance(model_prefix, str):
        raise PLEOffloadError(f"model_prefix must be str, got {model_prefix!r}")

    prim = _validate_device_spec(primary_device, "primary_device", forbid_meta_disk=True)
    raw_ple: str | int = config.ple_device if ple_device is None else ple_device
    if isinstance(raw_ple, str) and raw_ple.strip().lower() == "auto":
        target_ple: str | int = "cpu"
    else:
        target_ple = _validate_device_spec(raw_ple, "ple_device", forbid_meta_disk=True)

    ple_zero = set(get_ple_zero_based_layer_indices(config))
    if ple_zero and _is_gpu_device(target_ple) and not allow_gpu_ple:
        specs = compute_ple_table_specs(config)
        total_gb = sum(s.active_bytes for s in specs) / 1e9
        raise PLEOffloadError(
            f"Refusing to place {total_gb:.2f} GB ({config.ple_precision}) PLE N-gram table "
            f"on GPU device {target_ple!r} without allow_gpu_ple=True; keep PLE offloaded on 'cpu'"
        )

    prefix = f"{model_prefix.strip('.')}." if model_prefix.strip(".") else ""
    device_map: dict[str, str | int] = {
        f"{prefix}embed_tokens": prim,
        f"{prefix}rotary_emb": prim,
        f"{prefix}hyper_connection_mixer": prim,
    }

    layer_types = config.backbone.resolved_layer_types
    for layer_idx in range(config.backbone.num_hidden_layers):
        if layer_idx not in ple_zero:
            device_map[f"{prefix}layers.{layer_idx}"] = prim
            continue

        attn_sub = "linear_attn" if layer_types[layer_idx] == "linear_attention" else "self_attn"
        for sub in _PLE_SIBLING_SUBMODULES:
            resolved_sub = attn_sub if sub == "linear_attn" else sub
            device_map[f"{prefix}layers.{layer_idx}.{resolved_sub}"] = prim
        device_map[f"{prefix}layers.{layer_idx}.{PLE_NGRAM_PARAM_SUFFIX}"] = target_ple

    if include_lm_head:
        device_map["lm_head"] = prim
    device_map[f"{prefix}norm"] = prim
    return device_map


def load_ple_index_map(index_path: str | Path) -> dict[str, str]:
    """Load and validate a Hugging Face `model.safetensors.index.json` weight_map."""
    path = Path(index_path)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PLEOffloadError(f"Cannot read safetensors index file {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise PLEOffloadError(f"Safetensors index file {path} is not valid UTF-8: {exc}") from exc

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise PLEOffloadError(f"Invalid JSON in safetensors index file {path}: {exc}") from exc

    if not isinstance(parsed, Mapping) or "weight_map" not in parsed:
        raise PLEOffloadError(f"Index file {path} must be a JSON object containing 'weight_map'")
    weight_map = parsed["weight_map"]
    if not isinstance(weight_map, Mapping):
        raise PLEOffloadError(f"'weight_map' in {path} must be a JSON object")

    cleaned: dict[str, str] = {}
    for key, filename in weight_map.items():
        if not isinstance(key, str) or not isinstance(filename, str) or not filename.strip():
            raise PLEOffloadError(
                f"Invalid weight_map entry in {path}: {key!r} -> {filename!r}"
            )
        cleaned[key] = filename
    return cleaned


def _resolve_shard_file_path(rel_file: str, checkpoint_dir: Path | None) -> str:
    if not isinstance(rel_file, str) or rel_file.strip() == "":
        raise PLEOffloadError(f"Shard filename must be a non-empty string, got {rel_file!r}")
    p = Path(rel_file)
    if checkpoint_dir is None:
        return str(p)
    root = checkpoint_dir.resolve()
    candidate = p if p.is_absolute() else (checkpoint_dir / p)
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PLEOffloadError(
            f"Shard path {rel_file!r} escapes checkpoint_dir {str(checkpoint_dir)!r}"
        ) from exc
    return str(resolved)


def plan_sharded_ple_load(
    config: MemTQwen4Config,
    *,
    host_ram_gb: float | None = None,
    shard_index_map: Mapping[str, str] | None = None,
    checkpoint_dir: str | Path | None = None,
    base_host_overhead_gb: float = 4.0,
    padding_divisor_override: int | None = None,
) -> PLEShardLoadPlan:
    """Plan O(1)-extra-RAM sharded PLE loading and compare naive concat vs streaming host RAM."""
    specs = compute_ple_table_specs(config, padding_divisor_override=padding_divisor_override)
    base_gb = _require_finite_float(
        base_host_overhead_gb, "base_host_overhead_gb", non_negative=True
    )
    host_gb: float | None = (
        None
        if host_ram_gb is None
        else _require_finite_float(host_ram_gb, "host_ram_gb", strictly_positive=True)
    )
    elem_bytes = PLE_BYTES_PER_ELEM[config.ple_precision]
    specs_by_layer = {s.layer_idx: s for s in specs}
    ckpt_path = None if checkpoint_dir is None else Path(checkpoint_dir)

    shard_entries: list[PLEShardEntry] = []

    if shard_index_map is not None:
        if not isinstance(shard_index_map, Mapping):
            raise PLEOffloadError(
                f"shard_index_map must be a mapping, got {type(shard_index_map).__name__}"
            )
        merged_layers: set[int] = set()
        seen_shards: dict[tuple[int, int], tuple[str, str]] = {}

        for key, filename in shard_index_map.items():
            if not isinstance(key, str) or not isinstance(filename, str):
                raise PLEOffloadError(
                    f"shard_index_map must map str -> str, got {key!r}: {filename!r}"
                )
            m_merged = PLE_MERGED_KEY_RE.fullmatch(key)
            if m_merged is not None:
                merged_layers.add(int(m_merged.group("layer_idx")))
                continue
            m_shard = PLE_SHARD_KEY_RE.fullmatch(key)
            if m_shard is None:
                continue
            layer_idx = int(m_shard.group("layer_idx"))
            shard_idx = int(m_shard.group("shard_idx"))
            if layer_idx not in specs_by_layer:
                raise PLEOffloadError(
                    f"PLE shard key {key!r} references non-PLE layer {layer_idx} "
                    f"(configured PLE layers: {sorted(specs_by_layer)})"
                )
            spec = specs_by_layer[layer_idx]
            if shard_idx >= len(spec.shard_row_ranges):
                raise PLEOffloadError(
                    f"PLE shard key {key!r} has shard_idx={shard_idx} out of range "
                    f"[0, {len(spec.shard_row_ranges)})"
                )
            pair = (layer_idx, shard_idx)
            if pair in seen_shards:
                raise PLEOffloadError(
                    f"Duplicate PLE shard entry for layer {layer_idx} shard {shard_idx}: "
                    f"{seen_shards[pair][0]!r} and {key!r}"
                )
            seen_shards[pair] = (key, filename)

        for spec in specs:
            layer_idx = spec.layer_idx
            layer_shard_keys = [
                shard_idx for (l_idx, shard_idx) in seen_shards if l_idx == layer_idx
            ]
            if layer_idx in merged_layers and layer_shard_keys:
                raise PLEOffloadError(
                    f"Layer {layer_idx} has both merged PLE weight and sharded PLE weights "
                    f"in shard_index_map"
                )
            expected_count = len(spec.shard_row_ranges)
            expected_set = set(range(expected_count))
            found_set = set(layer_shard_keys)
            missing = sorted(expected_set - found_set)
            if missing:
                raise PLEOffloadError(
                    f"Layer {layer_idx} is missing PLE shard indices {missing[:10]}"
                    + ("..." if len(missing) > 10 else "")
                    + f" (expected {expected_count} shards, found {len(found_set)})"
                )
            for shard_idx in range(expected_count):
                t_key, rel_file = seen_shards[(layer_idx, shard_idx)]
                row_start, row_end = spec.shard_row_ranges[shard_idx]
                num_rows = row_end - row_start
                file_path = _resolve_shard_file_path(rel_file, ckpt_path)
                shard_entries.append(
                    PLEShardEntry(
                        layer_idx=layer_idx,
                        shard_idx=shard_idx,
                        tensor_key=t_key,
                        file_path=file_path,
                        row_start=row_start,
                        row_end=row_end,
                        num_rows=num_rows,
                        head_dim_per_ngram=spec.head_dim_per_ngram,
                        estimated_bytes=num_rows * spec.head_dim_per_ngram * elem_bytes,
                    )
                )
    else:
        for spec in specs:
            for shard_idx, (row_start, row_end) in enumerate(spec.shard_row_ranges):
                num_rows = row_end - row_start
                t_key = (
                    f"model.layers.{spec.layer_idx}.ple.ple_embedding."
                    f"ngram_embedding.shard_{shard_idx}.weight"
                )
                rel = f"ple_layer_{spec.layer_idx}_shard_{shard_idx:04d}.safetensors"
                file_path = _resolve_shard_file_path(rel, ckpt_path)
                shard_entries.append(
                    PLEShardEntry(
                        layer_idx=spec.layer_idx,
                        shard_idx=shard_idx,
                        tensor_key=t_key,
                        file_path=file_path,
                        row_start=row_start,
                        row_end=row_end,
                        num_rows=num_rows,
                        head_dim_per_ngram=spec.head_dim_per_ngram,
                        estimated_bytes=num_rows * spec.head_dim_per_ngram * elem_bytes,
                    )
                )

    shard_entries.sort(key=lambda e: (e.layer_idx, e.shard_idx))
    total_table_bytes = sum(s.active_bytes for s in specs)
    max_shard_bytes = max((e.estimated_bytes for e in shard_entries), default=0)

    naive_peak_gb = round(base_gb + (2.0 * total_table_bytes) / 1e9, 4)
    streaming_peak_gb = round(base_gb + (total_table_bytes + max_shard_bytes) / 1e9, 4)
    ram_saved_gb = round(max(0.0, naive_peak_gb - streaming_peak_gb), 4)

    warnings: list[str] = []
    naive_fits: bool | None = None
    streaming_fits: bool | None = None

    if host_gb is not None:
        safe_budget = 0.95 * host_gb
        naive_fits = naive_peak_gb <= safe_budget
        streaming_fits = streaming_peak_gb <= safe_budget
        if not naive_fits and streaming_fits:
            warnings.append(
                f"Naive HF Concatenate(dim=0, force_cpu=True) spikes host RAM to "
                f"~{naive_peak_gb:.2f} GB (> 95% of {host_gb:.1f} GB host RAM); "
                f"sharded streaming loader cuts peak to ~{streaming_peak_gb:.2f} GB "
                f"(saving {ram_saved_gb:.2f} GB)."
            )
        elif not streaming_fits:
            warnings.append(
                f"Even streaming {config.ple_precision.upper()} PLE load (~{streaming_peak_gb:.2f} GB) "
                f"exceeds 95% of {host_gb:.1f} GB host RAM; switch to ple_precision='fp8' "
                f"or a higher-RAM host."
            )
    elif config.ple_precision == "bf16" and naive_peak_gb > 80.0:
        warnings.append(
            f"BF16 PLE naive concat spikes to ~{naive_peak_gb:.2f} GB host RAM (risks OOM on "
            f"83.5 GB Colab A100-40GB / 53 GB L4); keep sharded_ple_loader=True "
            f"(streaming peak ~{streaming_peak_gb:.2f} GB) or use FP8 PLE."
        )

    if not config.sharded_ple_loader and total_table_bytes > 0:
        warnings.append(
            f"sharded_ple_loader=False disables O(1) streaming PLE load; unsharded "
            f"{config.ple_precision.upper()} PLE concat spikes host RAM to ~{naive_peak_gb:.2f} GB "
            f"(OOM hazard)."
        )

    return PLEShardLoadPlan(
        table_specs=specs,
        shards=tuple(shard_entries),
        target_precision=config.ple_precision,
        total_table_bytes=total_table_bytes,
        max_single_shard_bytes=max_shard_bytes,
        base_host_overhead_gb=base_gb,
        naive_concat_peak_host_ram_gb=naive_peak_gb,
        streaming_peak_host_ram_gb=streaming_peak_gb,
        ram_saved_gb=ram_saved_gb,
        host_ram_gb=host_gb,
        naive_fits_host_ram=naive_fits,
        streaming_fits_host_ram=streaming_fits,
        warnings=tuple(warnings),
        sharded_ple_loader=config.sharded_ple_loader,
    )


def _read_exact_into(fh: Any, view: memoryview, label: str) -> None:
    total = len(view)
    offset = 0
    while offset < total:
        n_read = fh.readinto(view[offset:])
        if not n_read:
            raise PLEOffloadError(
                f"Unexpected EOF while streaming {label}: read {offset} of {total} bytes"
            )
        offset += n_read


def stream_read_ple_shards_raw(
    plan: PLEShardLoadPlan,
    layer_idx: int,
    *,
    expected_safetensors_dtype: str | None = None,
    verify_only: bool = False,
) -> tuple[tuple[int, int], str, bytearray | None]:
    """Stream PLE shard payloads into a single pre-allocated bytearray using O(1) extra RAM.

    Validates every shard header via `read_safetensors_header` and streams payloads directly via
    `fh.readinto(memoryview(dest)[offset : offset + span])` with zero intermediate full-shard copies.
    """
    if not isinstance(plan, PLEShardLoadPlan):
        raise PLEOffloadError(
            f"plan must be a PLEShardLoadPlan instance, got {type(plan).__name__}"
        )
    if not isinstance(verify_only, bool):
        raise PLEOffloadError(f"verify_only must be bool, got {verify_only!r}")

    spec = plan.spec_for_layer(layer_idx)
    layer_shards = plan.shards_for_layer(layer_idx)
    if len(layer_shards) != len(spec.shard_row_ranges):
        raise PLEOffloadError(
            f"Layer {layer_idx} plan has {len(layer_shards)} shards, "
            f"expected {len(spec.shard_row_ranges)}"
        )

    allowed_dtypes: tuple[str, ...]
    if expected_safetensors_dtype is not None:
        if expected_safetensors_dtype not in DTYPE_BYTE_SIZES:
            raise PLEOffloadError(
                f"Unsupported expected_safetensors_dtype {expected_safetensors_dtype!r}"
            )
        allowed_dtypes = (expected_safetensors_dtype,)
    else:
        allowed_dtypes = PLE_SAFETENSORS_DTYPES[plan.target_precision]

    resolved_dtype: str | None = None
    dest: bytearray | None = None
    dest_mv: memoryview | None = None
    row_stride_bytes = 0
    total_rows_read = 0

    try:
        for expected_idx, entry in enumerate(layer_shards):
            if entry.shard_idx != expected_idx:
                raise PLEOffloadError(
                    f"Layer {layer_idx} shards out of order: expected shard_idx={expected_idx}, "
                    f"got {entry.shard_idx}"
                )
            try:
                descriptors, _, payload_offset, _ = read_safetensors_header(entry.file_path)
            except SnapshotError as exc:
                raise PLEOffloadError(
                    f"Failed reading PLE shard header {entry.file_path!r}: {exc}"
                ) from exc

            desc = descriptors.get(entry.tensor_key)
            if desc is None:
                raise PLEOffloadError(
                    f"PLE shard tensor key {entry.tensor_key!r} not found in {entry.file_path!r}"
                )

            dtype = str(desc["dtype"])
            if dtype not in allowed_dtypes:
                raise PLEOffloadError(
                    f"PLE shard {entry.tensor_key!r} in {entry.file_path!r} has dtype {dtype!r}, "
                    f"expected one of {allowed_dtypes}"
                )
            if resolved_dtype is None:
                resolved_dtype = dtype
                elem_size = DTYPE_BYTE_SIZES[resolved_dtype]
                row_stride_bytes = spec.head_dim_per_ngram * elem_size
                if not verify_only:
                    dest = bytearray(spec.padded_vocab_size * row_stride_bytes)
                    dest_mv = memoryview(dest)
            elif dtype != resolved_dtype:
                raise PLEOffloadError(
                    f"Mixed PLE shard dtypes on layer {layer_idx}: shard 0 had {resolved_dtype!r}, "
                    f"shard {entry.shard_idx} has {dtype!r}"
                )

            expected_shape = [entry.num_rows, spec.head_dim_per_ngram]
            actual_shape = list(desc["shape"])
            if actual_shape != expected_shape:
                raise PLEOffloadError(
                    f"PLE shard {entry.tensor_key!r} shape mismatch: expected {expected_shape}, "
                    f"got {actual_shape}"
                )

            data_start, data_end = desc["data_offsets"]
            span = int(data_end) - int(data_start)
            expected_span = entry.num_rows * row_stride_bytes
            if span != expected_span:
                raise PLEOffloadError(
                    f"PLE shard {entry.tensor_key!r} byte span {span} != expected {expected_span}"
                )

            if not verify_only and dest_mv is not None:
                byte_offset = entry.row_start * row_stride_bytes
                try:
                    with Path(entry.file_path).open("rb") as fh:
                        fh.seek(payload_offset + int(data_start))
                        _read_exact_into(
                            fh,
                            dest_mv[byte_offset : byte_offset + span],
                            f"{entry.file_path}:{entry.tensor_key}",
                        )
                except OSError as exc:
                    raise PLEOffloadError(
                        f"I/O failure streaming PLE shard {entry.file_path!r}: {exc}"
                    ) from exc

            total_rows_read += entry.num_rows
    finally:
        if dest_mv is not None:
            dest_mv.release()

    if total_rows_read != spec.padded_vocab_size or resolved_dtype is None:
        raise PLEOffloadError(
            f"Layer {layer_idx} streamed {total_rows_read} rows, expected {spec.padded_vocab_size}"
        )

    return spec.table_shape, resolved_dtype, None if verify_only else dest


def _has_safetensors_lib() -> bool:
    try:
        import safetensors  # noqa: F401
    except ImportError:
        return False
    return True


def stream_load_ple_shards_into_tensor(
    plan: PLEShardLoadPlan,
    layer_idx: int,
    dest_tensor: Any | None = None,
    *,
    target_dtype: Any = None,
    device: str | int = "cpu",
    allow_gpu_ple: bool = False,
    use_pure_python: bool = False,
) -> Any:
    """Stream PLE N-gram shards one-by-one into a single destination torch.Tensor (O(1) extra RAM)."""
    from strataq.memory.gdn2 import require_torch

    t = require_torch()
    if not isinstance(plan, PLEShardLoadPlan):
        raise PLEOffloadError(
            f"plan must be a PLEShardLoadPlan instance, got {type(plan).__name__}"
        )
    if not isinstance(allow_gpu_ple, bool):
        raise PLEOffloadError(f"allow_gpu_ple must be bool, got {allow_gpu_ple!r}")
    if not isinstance(use_pure_python, bool):
        raise PLEOffloadError(f"use_pure_python must be bool, got {use_pure_python!r}")

    spec = plan.spec_for_layer(layer_idx)
    layer_shards = plan.shards_for_layer(layer_idx)
    if len(layer_shards) != len(spec.shard_row_ranges):
        raise PLEOffloadError(
            f"Layer {layer_idx} plan has {len(layer_shards)} shards, "
            f"expected {len(spec.shard_row_ranges)}"
        )

    if dest_tensor is not None:
        if not isinstance(dest_tensor, t.Tensor):
            raise PLEOffloadError(
                f"dest_tensor must be torch.Tensor, got {type(dest_tensor).__name__}"
            )
        if dest_tensor.device.type == "meta":
            raise PLEOffloadError("Cannot stream PLE shards into a meta-device tensor")
        if dest_tensor.device.type != "cpu" and not allow_gpu_ple:
            raise PLEOffloadError(
                f"Refusing to stream PLE shards onto GPU device {dest_tensor.device} "
                f"without allow_gpu_ple=True"
            )
        if tuple(int(d) for d in dest_tensor.shape) != spec.table_shape:
            raise PLEOffloadError(
                f"dest_tensor shape {tuple(dest_tensor.shape)} != expected {spec.table_shape}"
            )
        out = dest_tensor
    else:
        dev_spec = _validate_device_spec(device, "device", forbid_meta_disk=True)
        if _is_gpu_device(dev_spec) and not allow_gpu_ple:
            raise PLEOffloadError(
                f"Refusing to allocate PLE table on GPU device {dev_spec!r} "
                f"without allow_gpu_ple=True"
            )
        if target_dtype is None:
            if plan.target_precision == "bf16":
                resolved_t_dtype = t.bfloat16
            else:
                resolved_t_dtype = getattr(t, "float8_e4m3fn", t.uint8)
        else:
            resolved_t_dtype = target_dtype
        out = t.empty(spec.table_shape, dtype=resolved_t_dtype, device=dev_spec)

    allowed_dtypes = PLE_SAFETENSORS_DTYPES[plan.target_precision]
    use_st = (not use_pure_python) and _has_safetensors_lib()
    seen_dtype: str | None = None

    with t.no_grad():
        for expected_idx, entry in enumerate(layer_shards):
            if entry.shard_idx != expected_idx:
                raise PLEOffloadError(
                    f"Layer {layer_idx} shards out of order: expected {expected_idx}, "
                    f"got {entry.shard_idx}"
                )
            if use_st:
                from safetensors import safe_open  # type: ignore[import-not-found]

                try:
                    with safe_open(entry.file_path, framework="pt", device="cpu") as handle:
                        if entry.tensor_key not in handle.keys():
                            raise PLEOffloadError(
                                f"PLE shard key {entry.tensor_key!r} missing from {entry.file_path!r}"
                            )
                        shard_tensor = handle.get_tensor(entry.tensor_key)
                except PLEOffloadError:
                    raise
                except Exception as exc:
                    raise PLEOffloadError(
                        f"Failed loading PLE shard {entry.file_path!r}: {exc}"
                    ) from exc

                shard_dtype_name = str(shard_tensor.dtype)
                torch_to_st_dtype = {
                    "torch.bfloat16": "BF16",
                    "torch.float16": "F16",
                    "torch.float32": "F32",
                    "torch.float8_e4m3fn": "F8_E4M3",
                    "torch.uint8": "U8",
                }
                st_dtype_name = torch_to_st_dtype.get(shard_dtype_name, shard_dtype_name)
                if st_dtype_name not in allowed_dtypes:
                    raise PLEOffloadError(
                        f"PLE shard {entry.tensor_key!r} has disallowed dtype {shard_dtype_name} "
                        f"({st_dtype_name}); allowed for {plan.target_precision!r}: "
                        f"{sorted(allowed_dtypes)}"
                    )
                if seen_dtype is None:
                    seen_dtype = shard_dtype_name
                elif shard_dtype_name != seen_dtype:
                    raise PLEOffloadError(
                        f"Mixed PLE shard torch dtypes: expected {seen_dtype}, "
                        f"got {shard_dtype_name}"
                    )
                if tuple(int(d) for d in shard_tensor.shape) != (
                    entry.num_rows,
                    spec.head_dim_per_ngram,
                ):
                    raise PLEOffloadError(
                        f"PLE shard {entry.tensor_key!r} shape {tuple(shard_tensor.shape)} != "
                        f"expected {(entry.num_rows, spec.head_dim_per_ngram)}"
                    )
                out[entry.row_start : entry.row_end].copy_(
                    shard_tensor.to(device=out.device, dtype=out.dtype)
                )
                del shard_tensor
            else:
                try:
                    descriptors, _, payload_offset, _ = read_safetensors_header(entry.file_path)
                except SnapshotError as exc:
                    raise PLEOffloadError(
                        f"Failed reading PLE shard header {entry.file_path!r}: {exc}"
                    ) from exc
                desc = descriptors.get(entry.tensor_key)
                if desc is None:
                    raise PLEOffloadError(
                        f"PLE shard key {entry.tensor_key!r} missing from {entry.file_path!r}"
                    )
                dtype_str = str(desc["dtype"])
                if dtype_str not in allowed_dtypes:
                    raise PLEOffloadError(
                        f"PLE shard {entry.tensor_key!r} dtype {dtype_str!r} not in {allowed_dtypes}"
                    )
                if seen_dtype is None:
                    seen_dtype = dtype_str
                elif dtype_str != seen_dtype:
                    raise PLEOffloadError(
                        f"Mixed PLE shard dtypes: expected {seen_dtype!r}, got {dtype_str!r}"
                    )
                shape_t = tuple(int(d) for d in desc["shape"])
                if shape_t != (entry.num_rows, spec.head_dim_per_ngram):
                    raise PLEOffloadError(
                        f"PLE shard {entry.tensor_key!r} shape {shape_t} != "
                        f"expected {(entry.num_rows, spec.head_dim_per_ngram)}"
                    )
                if dtype_str not in SAFETENSORS_TO_TORCH_DTYPE_ATTR:
                    raise PLEOffloadError(f"Unsupported safetensors dtype for torch: {dtype_str!r}")
                d_start, d_end = desc["data_offsets"]
                span = int(d_end) - int(d_start)
                buf = bytearray(span)
                try:
                    with Path(entry.file_path).open("rb") as fh:
                        fh.seek(payload_offset + int(d_start))
                        _read_exact_into(fh, memoryview(buf), f"{entry.file_path}:{entry.tensor_key}")
                except OSError as exc:
                    raise PLEOffloadError(
                        f"I/O failure reading PLE shard {entry.file_path!r}: {exc}"
                    ) from exc
                record = SafeTensorRecord(dtype=dtype_str, shape=shape_t, data=bytes(buf))
                shard_tensor = safetensor_record_to_torch(record, device="cpu")
                out[entry.row_start : entry.row_end].copy_(
                    shard_tensor.to(device=out.device, dtype=out.dtype)
                )
                del shard_tensor, record, buf

    return out


def _is_torch_tensor_no_import(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    tensor_cls = getattr(torch_mod, "Tensor", None)
    return tensor_cls is not None and isinstance(obj, tensor_cls)


def _infer_2d_shape_and_validate(
    seq: Any,
    name: str,
    *,
    vocab_size: int | None = None,
    allow_bool_values: bool = False,
) -> tuple[int, int]:
    if _is_torch_tensor_no_import(seq):
        if seq.ndim != 2:
            raise PLEOffloadError(f"{name} must be 2D (B, T), got shape {tuple(seq.shape)}")
        bsz, seq_len = int(seq.shape[0]), int(seq.shape[1])
        if bsz < 1:
            raise PLEOffloadError(f"{name} batch size must be >= 1, got {bsz}")
        if vocab_size is not None and seq_len > 0:
            torch_mod = sys.modules["torch"]
            if seq.dtype not in (
                torch_mod.int64,
                torch_mod.int32,
                torch_mod.int16,
                torch_mod.int8,
                torch_mod.uint8,
            ):
                raise PLEOffloadError(f"{name} must be an integer tensor, got dtype {seq.dtype}")
            if seq.device.type != "meta":
                min_v = int(seq.min().item())
                max_v = int(seq.max().item())
                if min_v < 0 or max_v >= vocab_size:
                    raise PLEOffloadError(
                        f"{name} token IDs out of range [0, {vocab_size}): min={min_v}, max={max_v}"
                    )
        return bsz, seq_len

    if isinstance(seq, (str, bytes)) or not isinstance(seq, Sequence) or len(seq) == 0:
        raise PLEOffloadError(f"{name} must be a non-empty 2D sequence (B, T)")
    bsz = len(seq)
    row_len: int | None = None
    for b_idx, row in enumerate(seq):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise PLEOffloadError(f"{name}[{b_idx}] must be a 1D sequence")
        if row_len is None:
            row_len = len(row)
        elif len(row) != row_len:
            raise PLEOffloadError(
                f"{name} is ragged: row 0 has length {row_len}, row {b_idx} has length {len(row)}"
            )
        for t_idx, val in enumerate(row):
            if allow_bool_values:
                if not isinstance(val, (int, bool)):
                    raise PLEOffloadError(
                        f"{name}[{b_idx}][{t_idx}] must be int/bool, got {val!r}"
                    )
            else:
                if not _is_strict_int(val):
                    raise PLEOffloadError(
                        f"{name}[{b_idx}][{t_idx}] must be an integer (not bool), got {val!r}"
                    )
                if vocab_size is not None and (val < 0 or val >= vocab_size):
                    raise PLEOffloadError(
                        f"{name}[{b_idx}][{t_idx}]={val} out of vocab range [0, {vocab_size})"
                    )
    assert row_len is not None
    return bsz, row_len


def _infer_3d_embeds_shape(embeds: Any, expected_hidden: int) -> tuple[int, int]:
    if _is_torch_tensor_no_import(embeds):
        if embeds.ndim != 3:
            raise PLEOffloadError(
                f"inputs_embeds must be 3D (B, T, H), got shape {tuple(embeds.shape)}"
            )
        bsz, seq_len, h_dim = int(embeds.shape[0]), int(embeds.shape[1]), int(embeds.shape[2])
        if bsz < 1:
            raise PLEOffloadError(f"inputs_embeds batch size must be >= 1, got {bsz}")
        if h_dim != expected_hidden:
            raise PLEOffloadError(
                f"inputs_embeds hidden dim {h_dim} != config.backbone.hidden_size {expected_hidden}"
            )
        return bsz, seq_len

    if isinstance(embeds, (str, bytes)) or not isinstance(embeds, Sequence) or len(embeds) == 0:
        raise PLEOffloadError("inputs_embeds must be a non-empty 3D sequence (B, T, H)")
    bsz = len(embeds)
    parsed_seq_len: int | None = None
    for b_idx, batch_row in enumerate(embeds):
        if isinstance(batch_row, (str, bytes)) or not isinstance(batch_row, Sequence):
            raise PLEOffloadError(f"inputs_embeds[{b_idx}] must be a 2D sequence")
        if parsed_seq_len is None:
            parsed_seq_len = len(batch_row)
        elif len(batch_row) != parsed_seq_len:
            raise PLEOffloadError("inputs_embeds has ragged sequence lengths")
        for t_idx, vec in enumerate(batch_row):
            if isinstance(vec, (str, bytes)) or not isinstance(vec, Sequence):
                raise PLEOffloadError(f"inputs_embeds[{b_idx}][{t_idx}] must be a 1D vector")
            if len(vec) != expected_hidden:
                raise PLEOffloadError(
                    f"inputs_embeds[{b_idx}][{t_idx}] dim {len(vec)} != "
                    f"config.backbone.hidden_size {expected_hidden}"
                )
    assert parsed_seq_len is not None
    return bsz, parsed_seq_len


def _mask_ple_ids_with_eos(
    ple_ids: Any,
    attention_mask: Any,
    seq_len: int,
    eos_token_id: int,
) -> Any:
    if seq_len == 0:
        return ple_ids
    if _is_torch_tensor_no_import(ple_ids):
        torch_mod = sys.modules["torch"]
        if _is_torch_tensor_no_import(attention_mask):
            active_mask = attention_mask[:, -seq_len:].to(device=ple_ids.device)
            keep = active_mask != 0
        else:
            tail = [list(row[-seq_len:]) for row in attention_mask]
            keep = torch_mod.tensor(tail, device=ple_ids.device) != 0
        eos_fill = torch_mod.full_like(ple_ids, int(eos_token_id))
        return torch_mod.where(keep, ple_ids, eos_fill)

    mask_rows = (
        attention_mask.tolist() if _is_torch_tensor_no_import(attention_mask) else attention_mask
    )
    masked: list[list[int]] = []
    for ple_row, mask_row in zip(ple_ids, mask_rows, strict=True):
        tail_mask = mask_row[-seq_len:]
        masked.append(
            [
                int(tok) if bool(m) else int(eos_token_id)
                for tok, m in zip(ple_row, tail_mask, strict=True)
            ]
        )
    return masked


def prepare_ple_forward_kwargs(
    config: MemTQwen4Config,
    *,
    input_ids: Any = None,
    inputs_embeds: Any = None,
    ple_input_ids: Any = None,
    attention_mask: Any = None,
    mask_padded_with_eos: bool = True,
    validate_token_range: bool = True,
) -> dict[str, Any]:
    """Validate and prepare forward kwargs with explicit `ple_input_ids` and EOS padding masking.

    Prevents Hugging Face `Qwen4MoeTextModel.reverse_embedding()` O(B*T*V*D) lookup crashes
    when `inputs_embeds` is passed without `ple_input_ids`, supports KV-cached incremental decode
    (`mask_len >= seq_len`), and never mutates caller's `ple_input_ids` in-place.
    """
    has_ids = input_ids is not None
    has_embeds = inputs_embeds is not None
    if not has_ids and not has_embeds:
        raise TypeError(
            "prepare_ple_forward_kwargs() requires one of 'input_ids' or 'inputs_embeds'"
        )
    _validate_config(config)
    if not isinstance(mask_padded_with_eos, bool):
        raise PLEOffloadError(
            f"mask_padded_with_eos must be bool, got {mask_padded_with_eos!r}"
        )
    if not isinstance(validate_token_range, bool):
        raise PLEOffloadError(
            f"validate_token_range must be bool, got {validate_token_range!r}"
        )
    if has_ids and has_embeds:
        raise PLEOffloadError(
            "Provide exactly one of 'input_ids' or 'inputs_embeds' (not both)"
        )

    vocab_check = config.backbone.vocab_size if validate_token_range else None
    if has_ids:
        bsz, seq_len = _infer_2d_shape_and_validate(
            input_ids, "input_ids", vocab_size=vocab_check
        )
    else:
        bsz, seq_len = _infer_3d_embeds_shape(inputs_embeds, config.backbone.hidden_size)

    ple_enabled = bool(config.backbone.ple_layer_ids)
    resolved_ple_ids = ple_input_ids

    if ple_enabled:
        if has_embeds and resolved_ple_ids is None:
            raise PLEOffloadError(
                "PLE layers are enabled (ple_layer_ids="
                f"{list(config.backbone.ple_layer_ids)}): passing 'inputs_embeds' without explicit "
                "'ple_input_ids' triggers Qwen4MoeTextModel.reverse_embedding() and crashes on "
                "floating-point drift. Supply 'ple_input_ids' matching (B, T)."
            )
        if resolved_ple_ids is None:
            resolved_ple_ids = input_ids
        ple_b, ple_t = _infer_2d_shape_and_validate(
            resolved_ple_ids, "ple_input_ids", vocab_size=vocab_check
        )
        if (ple_b, ple_t) != (bsz, seq_len):
            raise PLEOffloadError(
                f"ple_input_ids shape {(ple_b, ple_t)} does not match input shape {(bsz, seq_len)}"
            )
    elif resolved_ple_ids is not None:
        ple_b, ple_t = _infer_2d_shape_and_validate(
            resolved_ple_ids, "ple_input_ids", vocab_size=vocab_check
        )
        if (ple_b, ple_t) != (bsz, seq_len):
            raise PLEOffloadError(
                f"ple_input_ids shape {(ple_b, ple_t)} does not match input shape {(bsz, seq_len)}"
            )

    if attention_mask is not None:
        mask_b, mask_len = _infer_2d_shape_and_validate(
            attention_mask, "attention_mask", vocab_size=None, allow_bool_values=True
        )
        if mask_b != bsz:
            raise PLEOffloadError(
                f"attention_mask batch size {mask_b} != input batch size {bsz}"
            )
        if mask_len < seq_len:
            raise PLEOffloadError(
                f"attention_mask length {mask_len} < input sequence length {seq_len}"
            )
        if resolved_ple_ids is not None and mask_padded_with_eos and seq_len > 0:
            eos_pad_id = config.backbone.eos_token_id[0]
            resolved_ple_ids = _mask_ple_ids_with_eos(
                resolved_ple_ids, attention_mask, seq_len, eos_pad_id
            )

    kwargs: dict[str, Any] = {}
    if has_ids:
        kwargs["input_ids"] = input_ids
    else:
        kwargs["inputs_embeds"] = inputs_embeds
    if resolved_ple_ids is not None:
        kwargs["ple_input_ids"] = resolved_ple_ids
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    return kwargs
