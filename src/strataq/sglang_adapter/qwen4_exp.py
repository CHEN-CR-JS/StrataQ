"""Clean-room MIT SGLang >= 1.0.0 (`Qwen4ExpForConditionalGeneration`) integration contract.

Derived strictly from published MemT-1.0 math (arXiv 2610.26825v3) and public Apache-2.0
`sgl-project/sglang` >= 1.0.0 `Qwen4Exp` APIs. Pure Python 3.11+ stdlib at import time
(zero eager `torch`, `transformers`, or `sglang` imports).
"""

from __future__ import annotations

import contextlib
import hmac
import importlib
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, TypeGuard

from strataq.config import ConfigValidationError, MemTQwen4Config
from strataq.snapshot import SNAPSHOT_CODEC, compute_snapshot_identity

__all__ = [
    "ALLOWED_SGLANG_ATTENTION_BACKENDS",
    "ALLOWED_SGLANG_DTYPES",
    "ALLOWED_SGLANG_MODEL_TYPES",
    "ALLOWED_SGLANG_PLE_DTYPES",
    "ALLOWED_SGLANG_QUANTIZATIONS",
    "DISALLOWED_SGLANG_FLAGS",
    "MIN_SGLANG_VERSION",
    "SGLANG_ARCHITECTURE",
    "SKIPPED_WEIGHT_PREFIXES",
    "AltStreamSyncGuard",
    "ParsedSemVer",
    "Qwen4ExpHookHandle",
    "Qwen4ExpHookPlan",
    "Qwen4ExpLayerHookSpec",
    "SGLangAdapterError",
    "SGLangConfigError",
    "SGLangHookError",
    "SGLangQwen4Config",
    "SGLangVersionError",
    "build_qwen4_exp_hook_plan",
    "compute_sglang_snapshot_identity",
    "is_memt_adapter_weight",
    "is_skipped_sglang_weight",
    "is_strataq_adapter_weight",
    "map_sglang_weight_key",
    "normalize_model_type",
    "normalize_sglang_config",
    "partition_checkpoint_weight_keys",
    "register_qwen4_exp_hooks",
    "require_sglang",
    "slice_memory_readout_for_tp",
    "validate_alt_stream_sync",
    "validate_model_type",
    "validate_quantization",
    "validate_sglang_attention_backend",
    "validate_sglang_config",
    "validate_sglang_dtype",
    "validate_sglang_memory_layers",
    "validate_sglang_qwen4_config",
    "validate_sglang_version",
    "verify_sglang_snapshot_identity",
    "parse_sglang_version",
]


class SGLangAdapterError(ValueError):
    """Base error for SGLang >= 1.0.0 Qwen4Exp MemT integration."""

    def __init__(self, *args: object) -> None:
        super().__init__(*args)


class SGLangVersionError(SGLangAdapterError):
    """Raised when SGLang version string is invalid or older than 1.0.0."""


class SGLangConfigError(SGLangAdapterError):
    """Raised when SGLangQwen4Config violates Qwen4Exp or MemT serving constraints."""


class SGLangHookError(SGLangAdapterError):
    """Raised on Qwen4Exp hook registration, TP slicing, CUDA graph, or alt_stream sync failure."""


SGLANG_ARCHITECTURE: Final[str] = "Qwen4ExpForConditionalGeneration"
MIN_SGLANG_VERSION: Final[tuple[int, int, int]] = (1, 0, 0)
ALLOWED_SGLANG_MODEL_TYPES: Final[frozenset[str]] = frozenset(
    {"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "strataq_qwen4_moe", "memt_qwen4_moe"}
)
ALLOWED_SGLANG_ATTENTION_BACKENDS: Final[frozenset[str]] = frozenset(
    {"sdpa", "eager", "qsa_native"}
)
ALLOWED_SGLANG_DTYPES: Final[frozenset[str]] = frozenset({"auto", "bfloat16", "fp8"})
ALLOWED_SGLANG_QUANTIZATIONS: Final[frozenset[str | None]] = frozenset(
    {None, "fp8", "blockwise_fp8"}
)
ALLOWED_SGLANG_PLE_DTYPES: Final[frozenset[str | None]] = frozenset(
    {None, "bfloat16", "float8_e4m3fn"}
)
DISALLOWED_SGLANG_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "enable_lora",
        "lora_paths",
        "enable_torch_compile",
        "enable_dp_attention",
        "enable_mixed_chunk",
        "enable_multimodal",
        "speculative_algorithm",
    }
)
SKIPPED_WEIGHT_PREFIXES: Final[tuple[str, ...]] = (
    "model.visual.",
    "visual.",
    "model.mtp.",
    "mtp.",
)
_ADAPTER_KEY_TEMPLATE: Final[str] = "model.language_model.layers.{layer_idx}.self_attn.strataq.{param_name}"
_STRATAQ_WEIGHT_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:model\.(?:language_model\.)?)?layers\.(?P<layer_idx>0|[1-9][0-9]*)"
    r"\.self_attn\.(?:strataq|memt)\.(?P<param_name>[^\s\x00-\x1f\x7f]+)$"
)
_MEMT_WEIGHT_RE: Final[re.Pattern[str]] = _STRATAQ_WEIGHT_RE

# Strict SemVer + PEP-440 version pattern:
# Rejects leading zeros in major/minor/patch, 2-part or 4-part numerics, leading 'v',
# dangling separators, and unknown pre-release tags.
_SEMVER_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:(?:[.-]?)(?P<pre_kind>dev|post|rc|a|b)(?:[.-]?)(?P<pre_num>0|[1-9][0-9]*))?"
    r"(?:\+(?P<local>[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*))?$"
)
_STAGE_RANK: Final[dict[str, int]] = {
    "dev": -4,
    "a": -3,
    "b": -2,
    "rc": -1,
    "": 0,
    "post": 1,
}


def _is_strict_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_torch_tensor_no_import(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    tensor_cls = getattr(torch_mod, "Tensor", None)
    return tensor_cls is not None and isinstance(obj, tensor_cls)


@dataclass(frozen=True)
class ParsedSemVer:
    """Strict SemVer / PEP-440 parsed SGLang version supporting exact release-stage ordering."""

    major: int
    minor: int
    patch: int
    prerelease: str = ""
    prerelease_kind: str = ""
    prerelease_num: int | None = None
    local: str = ""
    raw: str = field(default="", compare=False)
    valid: bool = field(default=True, compare=False)

    @property
    def core_tuple(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    @property
    def is_prerelease(self) -> bool:
        return self.prerelease_kind in ("dev", "a", "b", "rc")

    @property
    def is_postrelease(self) -> bool:
        return self.prerelease_kind == "post"

    def _sort_key(self) -> tuple[int, int, int, int, int, str]:
        rank = _STAGE_RANK.get(self.prerelease_kind, 0)
        num = -1 if self.prerelease_num is None else self.prerelease_num
        return (self.major, self.minor, self.patch, rank, num, self.local)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, ParsedSemVer):
            return NotImplemented
        return self._sort_key() < other._sort_key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, ParsedSemVer):
            return NotImplemented
        return self._sort_key() <= other._sort_key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, ParsedSemVer):
            return NotImplemented
        return self._sort_key() > other._sort_key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, ParsedSemVer):
            return NotImplemented
        return self._sort_key() >= other._sort_key()


def parse_sglang_version(version: str) -> ParsedSemVer:
    """Parse a strict SemVer / PEP-440 SGLang version string into `ParsedSemVer`."""
    if not isinstance(version, str):
        raise SGLangVersionError(
            f"SGLang version must be a string, got {type(version).__name__}"
        )
    stripped = version.strip()
    if not stripped:
        raise SGLangVersionError("SGLang version string cannot be empty")
    if stripped != version:
        raise SGLangVersionError(
            f"SGLang version {version!r} must not contain leading or trailing whitespace"
        )
    match = _SEMVER_RE.fullmatch(stripped)
    if match is None:
        raise SGLangVersionError(
            f"Malformed SGLang version {version!r}; expected strict X.Y.Z[pre][+local] "
            "(no leading 'v', no leading zeros, no 2-part or 4-part numerics)"
        )
    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch = int(match.group("patch"))
    pre_kind = match.group("pre_kind") or ""
    pre_num_str = match.group("pre_num")
    pre_num = int(pre_num_str) if pre_num_str is not None else None
    prerelease = f"{pre_kind}{pre_num}" if pre_kind else ""
    local = match.group("local") or ""
    return ParsedSemVer(
        major=major,
        minor=minor,
        patch=patch,
        prerelease=prerelease,
        prerelease_kind=pre_kind,
        prerelease_num=pre_num,
        local=local,
        raw=stripped,
        valid=(major, minor, patch) >= MIN_SGLANG_VERSION,
    )


def validate_sglang_version(
    version: str,
    *,
    min_version: tuple[int, int, int] = MIN_SGLANG_VERSION,
    allow_prerelease: bool = True,
) -> ParsedSemVer:
    """Validate that SGLang version is >= 1.0.0 (rejecting legacy 0.5.16 and malformed versions)."""
    if not isinstance(allow_prerelease, bool):
        raise SGLangVersionError(
            f"allow_prerelease must be bool, got {allow_prerelease!r}"
        )
    if (
        not isinstance(min_version, tuple)
        or len(min_version) != 3
        or not all(_is_strict_int(x) and x >= 0 for x in min_version)
    ):
        raise SGLangVersionError(f"min_version must be 3-tuple of ints >= 0, got {min_version!r}")

    parsed = parse_sglang_version(version)
    min_ver_obj = ParsedSemVer(min_version[0], min_version[1], min_version[2])
    min_str = ".".join(str(x) for x in min_version)

    ok = (parsed.core_tuple >= min_version) if allow_prerelease else (parsed >= min_ver_obj)
    if not ok:
        raise SGLangVersionError(
            f"SGLang version {version!r} is incompatible with {SGLANG_ARCHITECTURE}; "
            f"requires sglang >= {min_str} (legacy 0.5.x releases lack Qwen4Exp support)"
        )
    return parsed


def require_sglang(
    min_version: tuple[int, int, int] = MIN_SGLANG_VERSION,
    *,
    allow_prerelease: bool = True,
) -> tuple[Any, ParsedSemVer]:
    """Lazily import `sglang` and enforce version >= 1.0.0."""
    try:
        sglang = importlib.import_module("sglang")
    except ImportError as exc:
        raise ImportError(
            "SGLang >= 1.0.0 is required for Qwen4Exp serving integration. "
            "Install optional dependencies with: pip install 'strataq[sglang]'"
        ) from exc
    raw_ver = getattr(sglang, "__version__", "")
    parsed = validate_sglang_version(
        str(raw_ver), min_version=min_version, allow_prerelease=allow_prerelease
    )
    return sglang, parsed


@dataclass
class SGLangQwen4Config:
    """Serving runtime configuration for SGLang >= 1.0.0 Qwen4ExpForConditionalGeneration."""

    dtype: str = "bfloat16"
    quantization: str | None = None
    disable_radix_cache: bool = True
    tp_size: int = 1
    tp_rank: int = 0
    pp_size: int = 1
    nnodes: int = 1
    enable_lora: bool = False
    enable_torch_compile: bool = False
    enable_dp_attention: bool = False
    enable_mixed_chunk: bool = False
    trust_remote_code: bool = False
    allow_trust_remote_code: bool = False
    ple_offload_embedding: bool = True
    ple_embedding_dtype: str | None = None
    overlap_indexer: bool = True
    disable_cuda_graph: bool = True
    allow_cuda_graph_read: bool = False
    max_sessions: int = 8
    sglang_version: str | None = None
    extra_server_args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": SGLANG_ARCHITECTURE,
            "dtype": self.dtype,
            "quantization": self.quantization,
            "disable_radix_cache": self.disable_radix_cache,
            "tp_size": self.tp_size,
            "tp_rank": self.tp_rank,
            "pp_size": self.pp_size,
            "nnodes": self.nnodes,
            "enable_lora": self.enable_lora,
            "enable_torch_compile": self.enable_torch_compile,
            "enable_dp_attention": self.enable_dp_attention,
            "enable_mixed_chunk": self.enable_mixed_chunk,
            "trust_remote_code": self.trust_remote_code,
            "allow_trust_remote_code": self.allow_trust_remote_code,
            "ple_offload_embedding": self.ple_offload_embedding,
            "ple_embedding_dtype": self.ple_embedding_dtype,
            "overlap_indexer": self.overlap_indexer,
            "disable_cuda_graph": self.disable_cuda_graph,
            "allow_cuda_graph_read": self.allow_cuda_graph_read,
            "max_sessions": self.max_sessions,
            "sglang_version": self.sglang_version,
            "extra_server_args": dict(self.extra_server_args),
        }


def validate_sglang_qwen4_config(
    server_cfg: SGLangQwen4Config,
    memt_config: MemTQwen4Config,
    *,
    strict: bool = False,
) -> list[str]:
    """Validate SGLang >= 1.0.0 server & MemT geometry, quantization, TP, and PLE traps."""
    if not isinstance(server_cfg, SGLangQwen4Config):
        raise SGLangConfigError(
            f"server_cfg must be SGLangQwen4Config, got {type(server_cfg).__name__}"
        )
    if not isinstance(memt_config, MemTQwen4Config):
        raise SGLangConfigError(
            f"memt_config must be MemTQwen4Config, got {type(memt_config).__name__}"
        )
    if not isinstance(strict, bool):
        raise SGLangConfigError(f"strict must be bool, got {strict!r}")

    try:
        memt_config.validate(strict=False)
    except ConfigValidationError as exc:
        raise SGLangConfigError(f"Invalid MemTQwen4Config: {exc}") from exc

    if server_cfg.sglang_version is not None:
        validate_sglang_version(server_cfg.sglang_version)

    warnings: list[str] = []

    if server_cfg.dtype not in ALLOWED_SGLANG_DTYPES:
        raise SGLangConfigError(
            f"Unsupported SGLang dtype {server_cfg.dtype!r}; "
            f"expected one of {sorted(ALLOWED_SGLANG_DTYPES)}"
        )
    if server_cfg.quantization not in ALLOWED_SGLANG_QUANTIZATIONS:
        raise SGLangConfigError(
            f"Unsupported SGLang quantization {server_cfg.quantization!r}; "
            "expected None, 'fp8', or 'blockwise_fp8'"
        )
    if server_cfg.ple_embedding_dtype not in ALLOWED_SGLANG_PLE_DTYPES:
        raise SGLangConfigError(
            f"Unsupported ple_embedding_dtype {server_cfg.ple_embedding_dtype!r}; "
            "expected None, 'bfloat16', or 'float8_e4m3fn'"
        )

    for bool_field in (
        "disable_radix_cache",
        "enable_lora",
        "enable_torch_compile",
        "enable_dp_attention",
        "enable_mixed_chunk",
        "trust_remote_code",
        "allow_trust_remote_code",
        "ple_offload_embedding",
        "overlap_indexer",
        "disable_cuda_graph",
        "allow_cuda_graph_read",
    ):
        if not isinstance(getattr(server_cfg, bool_field), bool):
            raise SGLangConfigError(
                f"SGLangQwen4Config.{bool_field} must be bool, "
                f"got {getattr(server_cfg, bool_field)!r}"
            )

    if server_cfg.disable_radix_cache is not True:
        raise SGLangConfigError(
            "disable_radix_cache=True is mandatory for MemT dynamic memory sessions "
            "(radix prefix sharing would leak KV states across independent memory states)"
        )
    if not _is_strict_int(server_cfg.pp_size) or server_cfg.pp_size != 1:
        raise SGLangConfigError(f"pp_size must be 1 for MemT serving, got {server_cfg.pp_size!r}")
    if not _is_strict_int(server_cfg.nnodes) or server_cfg.nnodes != 1:
        raise SGLangConfigError(f"nnodes must be 1 for MemT serving, got {server_cfg.nnodes!r}")
    if not _is_strict_int(server_cfg.max_sessions) or server_cfg.max_sessions < 1:
        raise SGLangConfigError(
            f"max_sessions must be an integer >= 1, got {server_cfg.max_sessions!r}"
        )

    for disallowed_attr in (
        "enable_lora",
        "enable_torch_compile",
        "enable_dp_attention",
        "enable_mixed_chunk",
    ):
        if getattr(server_cfg, disallowed_attr) is True:
            raise SGLangConfigError(
                f"{disallowed_attr}=True is incompatible with Qwen4Exp MemT hooks"
            )

    if not isinstance(server_cfg.extra_server_args, Mapping):
        raise SGLangConfigError("extra_server_args must be a mapping")
    for k, v in server_cfg.extra_server_args.items():
        if k in DISALLOWED_SGLANG_FLAGS and bool(v):
            raise SGLangConfigError(
                f"extra_server_args[{k!r}]={v!r} enables a flag disallowed by MemT Qwen4Exp"
            )
        if k == "disable_radix_cache" and v is not True:
            raise SGLangConfigError(
                f"extra_server_args cannot override disable_radix_cache={v!r}; must be True"
            )
        if k == "radix_cache" and bool(v):
            raise SGLangConfigError("extra_server_args cannot enable radix_cache=True")

    if server_cfg.trust_remote_code:
        if not server_cfg.allow_trust_remote_code:
            raise SGLangConfigError(
                "trust_remote_code=True requires allow_trust_remote_code=True; "
                "prefer tokenizer-compat/ with trust_remote_code=False"
            )
        warnings.append(
            "trust_remote_code=True enabled; prefer 'tokenizer-compat/' when root tiktoken "
            "code is not strictly required."
        )

    # Tensor parallelism validation.
    if not _is_strict_int(server_cfg.tp_size) or server_cfg.tp_size < 1:
        raise SGLangConfigError(f"tp_size must be an integer >= 1, got {server_cfg.tp_size!r}")
    if (
        not _is_strict_int(server_cfg.tp_rank)
        or server_cfg.tp_rank < 0
        or server_cfg.tp_rank >= server_cfg.tp_size
    ):
        raise SGLangConfigError(
            f"tp_rank={server_cfg.tp_rank!r} must satisfy 0 <= tp_rank < tp_size "
            f"({server_cfg.tp_size})"
        )
    if memt_config.memt.num_heads % server_cfg.tp_size != 0:
        raise SGLangConfigError(
            f"memt.num_heads ({memt_config.memt.num_heads}) must be divisible by "
            f"tp_size ({server_cfg.tp_size})"
        )
    if memt_config.backbone.num_attention_heads % server_cfg.tp_size != 0:
        raise SGLangConfigError(
            f"backbone.num_attention_heads ({memt_config.backbone.num_attention_heads}) "
            f"must be divisible by tp_size ({server_cfg.tp_size})"
        )
    kv_heads = memt_config.backbone.num_key_value_heads
    if kv_heads % server_cfg.tp_size != 0 and server_cfg.tp_size % kv_heads != 0:
        raise SGLangConfigError(
            f"backbone.num_key_value_heads ({kv_heads}) incompatible with tp_size "
            f"({server_cfg.tp_size})"
        )

    # Verify all memory layers are QSA indexed_attention layers.
    layer_types = memt_config.backbone.resolved_layer_types
    for idx in memt_config.memt.memory_layer_indices:
        if layer_types[idx] != "indexed_attention":
            raise SGLangConfigError(
                f"Memory layer {idx} is {layer_types[idx]!r}, expected QSA 'indexed_attention'"
            )

    # SGLang 1.0 Qwen4ExpPinnedHostEmbedding FP8 trap guard.
    if (
        server_cfg.ple_offload_embedding
        and memt_config.backbone.ple_layer_ids
        and memt_config.ple_precision == "fp8"
        and server_cfg.ple_embedding_dtype != "float8_e4m3fn"
    ):
        raise SGLangConfigError(
            "SGLang >= 1.0.0 Qwen4ExpPinnedHostEmbedding raises ValueError on FP8 PLE shards "
            "when ple_offload_embedding=True unless ple_embedding_dtype='float8_e4m3fn' is set"
        )

    # CUDA graph capture guard.
    if not server_cfg.disable_cuda_graph and not server_cfg.allow_cuda_graph_read:
        warnings.append(
            "disable_cuda_graph=False without allow_cuda_graph_read=True: MemT read hooks will "
            "block during CUDA graph capture unless static state buffers + alt_stream sync are "
            "explicitly enabled."
        )

    if (
        memt_config.backbone_precision == "fp8"
        and server_cfg.quantization is None
        and server_cfg.dtype != "fp8"
    ):
        warnings.append(
            "memt_config.backbone_precision='fp8' while SGLang quantization=None and "
            f"dtype={server_cfg.dtype!r}; set quantization='fp8' or 'blockwise_fp8' for FP8 weights."
        )

    if strict and warnings:
        raise SGLangConfigError(
            "Strict SGLang config validation failed on warnings: " + " | ".join(warnings)
        )
    return warnings


def slice_memory_readout_for_tp(
    readout: Any,
    total_num_heads: int,
    head_dim: int,
    tp_rank: int,
    tp_size: int,
) -> Any:
    """Slice MemT readout along the head-concatenated last dimension for tensor parallel rank."""
    if not _is_strict_int(total_num_heads) or total_num_heads < 1:
        raise SGLangHookError(f"total_num_heads must be >= 1, got {total_num_heads!r}")
    if not _is_strict_int(head_dim) or head_dim < 1:
        raise SGLangHookError(f"head_dim must be >= 1, got {head_dim!r}")
    if not _is_strict_int(tp_size) or tp_size < 1:
        raise SGLangHookError(f"tp_size must be >= 1, got {tp_size!r}")
    if not _is_strict_int(tp_rank) or tp_rank < 0 or tp_rank >= tp_size:
        raise SGLangHookError(f"tp_rank={tp_rank!r} out of range [0, {tp_size})")
    if total_num_heads % tp_size != 0:
        raise SGLangHookError(
            f"total_num_heads ({total_num_heads}) not divisible by tp_size ({tp_size})"
        )

    local_heads = total_num_heads // tp_size
    full_width = total_num_heads * head_dim
    col_start = tp_rank * local_heads * head_dim
    col_end = (tp_rank + 1) * local_heads * head_dim

    if _is_torch_tensor_no_import(readout):
        if readout.ndim not in (2, 3):
            raise SGLangHookError(
                f"readout tensor must be 2D or 3D, got shape {tuple(readout.shape)}"
            )
        if int(readout.shape[-1]) != full_width:
            raise SGLangHookError(
                f"readout last dim {readout.shape[-1]} != total_num_heads * head_dim ({full_width})"
            )
        return readout[..., col_start:col_end]

    if isinstance(readout, (str, bytes)) or not isinstance(readout, Sequence):
        raise SGLangHookError(
            f"readout must be a torch.Tensor or 2D/3D sequence, got {type(readout).__name__}"
        )
    if len(readout) == 0:
        return []

    first = readout[0]
    if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
        if len(first) > 0 and isinstance(first[0], Sequence) and not isinstance(
            first[0], (str, bytes)
        ):
            # 3D [B][T][H*D]
            out_3d: list[list[list[float]]] = []
            for batch in readout:
                batch_rows: list[list[float]] = []
                for tok in batch:
                    if len(tok) != full_width:
                        raise SGLangHookError(
                            f"3D readout token width {len(tok)} != expected {full_width}"
                        )
                    batch_rows.append(list(tok[col_start:col_end]))
                out_3d.append(batch_rows)
            return out_3d
        # 2D [T][H*D]
        out_2d: list[list[float]] = []
        for row in readout:
            if len(row) != full_width:
                raise SGLangHookError(
                    f"2D readout width {len(row)} != expected {full_width}"
                )
            out_2d.append(list(row[col_start:col_end]))
        return out_2d

    raise SGLangHookError("readout sequence must be 2D [T, H*D] or 3D [B, T, H*D]")


def _detect_cuda_graph_capture(is_capturing_fn: Callable[[], bool] | None) -> bool:
    if is_capturing_fn is not None:
        return bool(is_capturing_fn())
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None and callable(getattr(cuda_mod, "is_current_stream_capturing", None)):
            try:
                if cuda_mod.is_available():
                    return bool(cuda_mod.is_current_stream_capturing())
            except Exception:
                return False
    return False


class AltStreamSyncGuard:
    """Non-blocking `alt_stream` synchronization & CUDA graph capture guard for Qwen4Exp QSA layers.

    Uses strictly non-blocking `current_stream.wait_stream(alt_stream)` (never host-blocking
    `torch.cuda.synchronize()`) so Qwen4Exp's overlapped sparse indexer completes before MemT
    pre-`o_proj` readout injection or commit capture.
    """

    def __init__(
        self,
        *,
        overlap_indexer: bool = True,
        allow_cuda_graph_read: bool = False,
    ) -> None:
        if not isinstance(overlap_indexer, bool):
            raise SGLangHookError(
                f"overlap_indexer must be bool, got {overlap_indexer!r}"
            )
        if not isinstance(allow_cuda_graph_read, bool):
            raise SGLangHookError(
                f"allow_cuda_graph_read must be bool, got {allow_cuda_graph_read!r}"
            )
        self.overlap_indexer: bool = overlap_indexer
        self.allow_cuda_graph_read: bool = allow_cuda_graph_read
        self.sync_count: int = 0
        self.sync_log: list[tuple[int, str]] = []

    def synchronize_before_readout(
        self,
        layer: Any,
        layer_idx: int,
        *,
        current_stream_fn: Callable[[], Any] | None = None,
        is_capturing_fn: Callable[[], bool] | None = None,
        is_commit: bool = False,
    ) -> bool:
        capturing = _detect_cuda_graph_capture(is_capturing_fn)
        if capturing and is_commit:
            raise SGLangHookError(
                f"Layer {layer_idx}: MemT commit is forbidden inside CUDA graph capture"
            )
        if capturing and not self.allow_cuda_graph_read:
            raise SGLangHookError(
                f"Layer {layer_idx}: MemT readout blocked during CUDA graph capture "
                "unless allow_cuda_graph_read=True with static state buffers"
            )

        alt_stream = getattr(layer, "alt_stream", None)
        if self.overlap_indexer and alt_stream is not None:
            cur_stream: Any = None
            if current_stream_fn is not None:
                cur_stream = current_stream_fn()
            else:
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and hasattr(torch_mod, "cuda"):
                    with contextlib.suppress(Exception):
                        if torch_mod.cuda.is_available():
                            cur_stream = torch_mod.cuda.current_stream()

            if cur_stream is None or not callable(getattr(cur_stream, "wait_stream", None)):
                raise SGLangHookError(
                    f"Layer {layer_idx}: overlap_indexer=True with active alt_stream requires "
                    "a current stream exposing non-blocking wait_stream(alt_stream)"
                )
            cur_stream.wait_stream(alt_stream)
            self.sync_count += 1
            self.sync_log.append((layer_idx, "wait_stream"))
            return True
        return False


@dataclass(frozen=True)
class Qwen4ExpLayerHookSpec:
    """Per-QSA-layer SGLang Qwen4Exp hook geometry & TP slice specification."""

    layer_idx: int
    qkv_proj_path: str
    o_proj_path: str
    hidden_size: int
    total_num_heads: int
    head_dim: int
    tp_rank: int
    tp_size: int
    local_num_heads: int
    head_start: int
    head_end: int
    local_readout_width: int
    requires_alt_stream_sync: bool


@dataclass(frozen=True)
class Qwen4ExpHookPlan:
    """Validated SGLang >= 1.0.0 Qwen4Exp hook plan bound to `qwen4-text-raw-v1` identity."""

    architecture: str
    specs: tuple[Qwen4ExpLayerHookSpec, ...]
    memory_layer_indices: tuple[int, ...]
    tp_rank: int
    tp_size: int
    overlap_indexer: bool
    cuda_graph_read_allowed: bool
    snapshot_codec: str
    snapshot_identity: str

    def spec_for_layer(self, layer_idx: int) -> Qwen4ExpLayerHookSpec:
        for spec in self.specs:
            if spec.layer_idx == layer_idx:
                return spec
        raise SGLangHookError(f"Layer {layer_idx} is not in Qwen4ExpHookPlan")


def compute_sglang_snapshot_identity(
    config: MemTQwen4Config,
    tokenizer_template_sha256: str = "",
) -> str:
    """Compute canonical `qwen4-text-raw-v1` SHA-256 snapshot identity for SGLang serving."""
    return compute_snapshot_identity(
        config, tokenizer_template_sha256=tokenizer_template_sha256
    )


def verify_sglang_snapshot_identity(
    config: MemTQwen4Config,
    snapshot_identity: str,
    *,
    tokenizer_template_sha256: str = "",
) -> bool:
    """Constant-time verification of a snapshot identity against MemTQwen4Config + template."""
    if not isinstance(snapshot_identity, str) or not snapshot_identity:
        return False
    expected = compute_sglang_snapshot_identity(
        config, tokenizer_template_sha256=tokenizer_template_sha256
    )
    return hmac.compare_digest(expected.encode("utf-8"), snapshot_identity.encode("utf-8"))


def build_qwen4_exp_hook_plan(
    config: MemTQwen4Config,
    server_cfg: SGLangQwen4Config | None = None,
    *,
    tp_rank: int | None = None,
    tp_size: int | None = None,
    tokenizer_template_sha256: str = "",
) -> Qwen4ExpHookPlan:
    """Build and validate a SGLang Qwen4Exp hook plan across all QSA memory layers."""
    eff_server = SGLangQwen4Config() if server_cfg is None else server_cfg
    if tp_size is not None or tp_rank is not None:
        eff_server = SGLangQwen4Config(
            dtype=eff_server.dtype,
            quantization=eff_server.quantization,
            disable_radix_cache=eff_server.disable_radix_cache,
            tp_size=eff_server.tp_size if tp_size is None else tp_size,
            tp_rank=eff_server.tp_rank if tp_rank is None else tp_rank,
            pp_size=eff_server.pp_size,
            nnodes=eff_server.nnodes,
            enable_lora=eff_server.enable_lora,
            enable_torch_compile=eff_server.enable_torch_compile,
            enable_dp_attention=eff_server.enable_dp_attention,
            enable_mixed_chunk=eff_server.enable_mixed_chunk,
            trust_remote_code=eff_server.trust_remote_code,
            allow_trust_remote_code=eff_server.allow_trust_remote_code,
            ple_offload_embedding=eff_server.ple_offload_embedding,
            ple_embedding_dtype=eff_server.ple_embedding_dtype,
            overlap_indexer=eff_server.overlap_indexer,
            disable_cuda_graph=eff_server.disable_cuda_graph,
            allow_cuda_graph_read=eff_server.allow_cuda_graph_read,
            max_sessions=eff_server.max_sessions,
            sglang_version=eff_server.sglang_version,
            extra_server_args=dict(eff_server.extra_server_args),
        )
    validate_sglang_qwen4_config(eff_server, config, strict=False)

    total_heads = config.memt.num_heads
    head_dim = config.memt.head_dim
    local_heads = total_heads // eff_server.tp_size
    head_start = eff_server.tp_rank * local_heads
    head_end = head_start + local_heads

    specs = tuple(
        Qwen4ExpLayerHookSpec(
            layer_idx=layer_idx,
            qkv_proj_path=f"model.layers.{layer_idx}.qkv_proj",
            o_proj_path=f"model.layers.{layer_idx}.o_proj",
            hidden_size=config.backbone.hidden_size,
            total_num_heads=total_heads,
            head_dim=head_dim,
            tp_rank=eff_server.tp_rank,
            tp_size=eff_server.tp_size,
            local_num_heads=local_heads,
            head_start=head_start,
            head_end=head_end,
            local_readout_width=local_heads * head_dim,
            requires_alt_stream_sync=eff_server.overlap_indexer,
        )
        for layer_idx in config.memt.memory_layer_indices
    )
    identity = compute_sglang_snapshot_identity(
        config, tokenizer_template_sha256=tokenizer_template_sha256
    )
    return Qwen4ExpHookPlan(
        architecture=SGLANG_ARCHITECTURE,
        specs=specs,
        memory_layer_indices=config.memt.memory_layer_indices,
        tp_rank=eff_server.tp_rank,
        tp_size=eff_server.tp_size,
        overlap_indexer=eff_server.overlap_indexer,
        cuda_graph_read_allowed=eff_server.allow_cuda_graph_read,
        snapshot_codec=SNAPSHOT_CODEC,
        snapshot_identity=identity,
    )


def _infer_last_dim(obj: Any) -> int | None:
    shape = getattr(obj, "shape", None)
    if shape is not None and len(shape) >= 1:
        return int(shape[-1])
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) and len(obj) > 0:
        cur: Any = obj
        while isinstance(cur, Sequence) and not isinstance(cur, (str, bytes)) and len(cur) > 0:
            nxt = cur[0]
            if not isinstance(nxt, Sequence) or isinstance(nxt, (str, bytes)):
                return len(cur)
            cur = nxt
    return None


def _add_readout_out_of_place(attn_output: Any, readout_slice: Any) -> Any:
    if _is_torch_tensor_no_import(attn_output):
        rhs = readout_slice
        if _is_torch_tensor_no_import(rhs) and (
            rhs.device != attn_output.device or rhs.dtype != attn_output.dtype
        ):
            rhs = rhs.to(device=attn_output.device, dtype=attn_output.dtype)
        return attn_output + rhs

    if isinstance(attn_output, Sequence) and not isinstance(attn_output, (str, bytes)):
        if len(attn_output) != len(readout_slice):
            raise SGLangHookError(
                f"Shape mismatch adding readout: {len(attn_output)} != {len(readout_slice)}"
            )
        if len(attn_output) == 0:
            return []
        first = attn_output[0]
        if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
            return [
                _add_readout_out_of_place(a, b)
                for a, b in zip(attn_output, readout_slice, strict=True)
            ]
        return [float(a) + float(b) for a, b in zip(attn_output, readout_slice, strict=True)]

    return attn_output + readout_slice


class Qwen4ExpHookHandle:
    """Mutable runtime handle returned by `register_qwen4_exp_hooks`."""

    def __init__(
        self,
        plan: Qwen4ExpHookPlan,
        sync_guard: AltStreamSyncGuard,
        state: dict[str, Any],
        handles: list[Any],
    ) -> None:
        self.plan: Qwen4ExpHookPlan = plan
        self.sync_guard: AltStreamSyncGuard = sync_guard
        self._state: dict[str, Any] = state
        self._handles: list[Any] = handles
        self._removed: bool = False

    @property
    def removed(self) -> bool:
        return self._removed

    def set_memory_read(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise SGLangHookError(f"memory_read must be strict bool, got {enabled!r}")
        self._state["memory_read_enabled"] = enabled

    def set_states(self, states: Mapping[int, Any] | None) -> None:
        if states is None:
            self._state["active_states"] = None
            return
        if not isinstance(states, Mapping):
            raise SGLangHookError(
                f"states must be Mapping[int, Any] or None, got {type(states).__name__}"
            )
        allowed = set(self.plan.memory_layer_indices)
        cleaned: dict[int, Any] = {}
        for k, v in states.items():
            if not _is_strict_int(k) or int(k) not in allowed:
                raise SGLangHookError(
                    f"Invalid layer key {k!r} in states; expected subset of {sorted(allowed)}"
                )
            cleaned[int(k)] = v
        self._state["active_states"] = cleaned

    def set_commit_mode(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise SGLangHookError(f"commit_mode must be strict bool, got {enabled!r}")
        self._state["commit_mode"] = enabled
        if enabled:
            self._state["updated_states"].clear()

    def get_updated_states(self) -> dict[int, Any]:
        return dict(self._state["updated_states"])

    def clear_captured(self) -> None:
        self._state["captured_hidden"].clear()

    def remove(self) -> int:
        removed = 0
        for h in self._handles:
            with contextlib.suppress(Exception):
                h.remove()
            removed += 1
        self._handles.clear()
        self._state["captured_hidden"].clear()
        self._state["updated_states"].clear()
        self._removed = True
        return removed


def _resolve_sglang_layers(model: Any, min_len: int) -> Sequence[Any]:
    candidates = [
        getattr(getattr(model, "model", None), "layers", None),
        getattr(
            getattr(getattr(model, "language_model", None), "model", None),
            "layers",
            None,
        ),
        getattr(getattr(model, "language_model", None), "layers", None),
        getattr(model, "layers", None),
    ]
    for layers in candidates:
        if isinstance(layers, Sequence) and len(layers) >= min_len:
            return layers
    raise SGLangHookError(
        f"Could not locate SGLang Qwen4Exp decoder layers sequence of length >= {min_len}"
    )


def register_qwen4_exp_hooks(
    model: Any,
    blocks: Mapping[int, Any],
    config: MemTQwen4Config,
    *,
    server_cfg: SGLangQwen4Config | None = None,
    tp_rank: int | None = None,
    tp_size: int | None = None,
    overlap_indexer: bool | None = None,
    allow_cuda_graph_read: bool | None = None,
    current_stream_fn: Callable[[], Any] | None = None,
    is_capturing_fn: Callable[[], bool] | None = None,
    tokenizer_template_sha256: str = "",
) -> Qwen4ExpHookHandle:
    """Transactionally register `qkv_proj` & `o_proj` MemT pre-hooks on Qwen4Exp QSA layers."""
    plan = build_qwen4_exp_hook_plan(
        config,
        server_cfg=server_cfg,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tokenizer_template_sha256=tokenizer_template_sha256,
    )
    eff_overlap = plan.overlap_indexer if overlap_indexer is None else overlap_indexer
    eff_cg_read = (
        plan.cuda_graph_read_allowed if allow_cuda_graph_read is None else allow_cuda_graph_read
    )
    if eff_overlap != plan.overlap_indexer or eff_cg_read != plan.cuda_graph_read_allowed:
        from dataclasses import replace

        plan = replace(
            plan,
            overlap_indexer=eff_overlap,
            cuda_graph_read_allowed=eff_cg_read,
        )
    sync_guard = AltStreamSyncGuard(
        overlap_indexer=eff_overlap,
        allow_cuda_graph_read=eff_cg_read,
    )

    if not isinstance(blocks, Mapping):
        raise SGLangHookError(f"blocks must be a Mapping, got {type(blocks).__name__}")

    max_layer = max(plan.memory_layer_indices)
    layers = _resolve_sglang_layers(model, max_layer + 1)

    # Phase 1: Validate every QSA layer & block BEFORE registering any hook.
    validated_targets: list[tuple[Qwen4ExpLayerHookSpec, Any, Any]] = []
    for spec in plan.specs:
        if spec.layer_idx not in blocks:
            raise SGLangHookError(f"Missing Qwen4MemoryBlock for QSA layer {spec.layer_idx}")
        blk = blocks[spec.layer_idx]
        if not callable(getattr(blk, "forward_read", None)) or not callable(
            getattr(blk, "forward_commit", None)
        ):
            raise SGLangHookError(
                f"Block for layer {spec.layer_idx} must expose callable forward_read & forward_commit"
            )
        layer = layers[spec.layer_idx]
        if hasattr(layer, "is_qsa") and not bool(layer.is_qsa):
            raise SGLangHookError(
                f"Refusing to attach MemT hook to non-QSA layer {spec.layer_idx} (is_qsa=False)"
            )
        qkv_proj = getattr(layer, "qkv_proj", None)
        o_proj = getattr(layer, "o_proj", None)
        if qkv_proj is None or not callable(getattr(qkv_proj, "register_forward_pre_hook", None)):
            raise SGLangHookError(
                f"Layer {spec.layer_idx} lacks qkv_proj.register_forward_pre_hook"
            )
        if o_proj is None or not callable(getattr(o_proj, "register_forward_pre_hook", None)):
            raise SGLangHookError(
                f"Layer {spec.layer_idx} lacks o_proj.register_forward_pre_hook"
            )

        # Cross-check layer TP metadata if present.
        layer_tp_size = getattr(layer, "attn_tp_size", None)
        layer_tp_rank = getattr(layer, "attn_tp_rank", None)
        layer_local_heads = getattr(layer, "num_heads", None)
        layer_head_dim = getattr(layer, "head_dim", None)
        if _is_strict_int(layer_tp_size) and int(layer_tp_size) != spec.tp_size:
            raise SGLangHookError(
                f"Layer {spec.layer_idx} attn_tp_size={layer_tp_size} != plan tp_size={spec.tp_size}"
            )
        if _is_strict_int(layer_tp_rank) and int(layer_tp_rank) != spec.tp_rank:
            raise SGLangHookError(
                f"Layer {spec.layer_idx} attn_tp_rank={layer_tp_rank} != plan tp_rank={spec.tp_rank}"
            )
        if _is_strict_int(layer_local_heads) and int(layer_local_heads) != spec.local_num_heads:
            raise SGLangHookError(
                f"Layer {spec.layer_idx} num_heads={layer_local_heads} != "
                f"expected local_num_heads={spec.local_num_heads}"
            )
        if _is_strict_int(layer_head_dim) and int(layer_head_dim) != spec.head_dim:
            raise SGLangHookError(
                f"Layer {spec.layer_idx} head_dim={layer_head_dim} != expected {spec.head_dim}"
            )

        validated_targets.append((spec, layer, blk))

    runtime_state: dict[str, Any] = {
        "memory_read_enabled": True,
        "commit_mode": False,
        "active_states": None,
        "captured_hidden": {},
        "updated_states": {},
    }

    registered_handles: list[Any] = []
    try:
        for spec, layer, blk in validated_targets:
            def _make_qkv_hook(layer_spec: Qwen4ExpLayerHookSpec) -> Callable[[Any, tuple[Any, ...]], None]:
                def _qkv_pre_hook(_mod: Any, args: tuple[Any, ...]) -> None:
                    if not args:
                        raise SGLangHookError(
                            f"Layer {layer_spec.layer_idx} qkv_proj pre-hook received empty args"
                        )
                    hidden = args[0]
                    last_dim = _infer_last_dim(hidden)
                    if last_dim is not None and last_dim != layer_spec.hidden_size:
                        raise SGLangHookError(
                            f"Layer {layer_spec.layer_idx} qkv_proj input last dim {last_dim} != "
                            f"expected hidden_size {layer_spec.hidden_size}"
                        )
                    runtime_state["captured_hidden"][layer_spec.layer_idx] = hidden

                return _qkv_pre_hook

            def _make_oproj_hook(
                layer_spec: Qwen4ExpLayerHookSpec,
                layer_obj: Any,
                mem_blk: Any,
            ) -> Callable[[Any, tuple[Any, ...]], tuple[Any, ...] | None]:
                def _oproj_pre_hook(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
                    hidden = runtime_state["captured_hidden"].pop(layer_spec.layer_idx, None)
                    if hidden is None:
                        raise SGLangHookError(
                            f"Layer {layer_spec.layer_idx} o_proj pre-hook fired without "
                            "matching qkv_proj capture"
                        )
                    if not args:
                        raise SGLangHookError(
                            f"Layer {layer_spec.layer_idx} o_proj pre-hook received empty args"
                        )

                    is_commit = bool(runtime_state["commit_mode"])
                    sync_guard.synchronize_before_readout(
                        layer_obj,
                        layer_spec.layer_idx,
                        current_stream_fn=current_stream_fn,
                        is_capturing_fn=is_capturing_fn,
                        is_commit=is_commit,
                    )

                    active_states = runtime_state["active_states"]
                    cur_layer_state = (
                        active_states.get(layer_spec.layer_idx)
                        if isinstance(active_states, Mapping)
                        else None
                    )

                    if is_commit:
                        runtime_state["updated_states"][layer_spec.layer_idx] = (
                            mem_blk.forward_commit(hidden, cur_layer_state)
                        )

                    if not runtime_state["memory_read_enabled"] or cur_layer_state is None:
                        return None

                    raw_readout = mem_blk.forward_read(hidden, cur_layer_state)
                    sliced = slice_memory_readout_for_tp(
                        raw_readout,
                        total_num_heads=layer_spec.total_num_heads,
                        head_dim=layer_spec.head_dim,
                        tp_rank=layer_spec.tp_rank,
                        tp_size=layer_spec.tp_size,
                    )
                    combined = _add_readout_out_of_place(args[0], sliced)
                    return (combined, *args[1:])

                return _oproj_pre_hook

            h_qkv = layer.qkv_proj.register_forward_pre_hook(_make_qkv_hook(spec))
            registered_handles.append(h_qkv)
            h_oproj = layer.o_proj.register_forward_pre_hook(_make_oproj_hook(spec, layer, blk))
            registered_handles.append(h_oproj)
    except Exception:
        for handle in registered_handles:
            with contextlib.suppress(Exception):
                handle.remove()
        raise

    return Qwen4ExpHookHandle(
        plan=plan,
        sync_guard=sync_guard,
        state=runtime_state,
        handles=registered_handles,
    )


def is_skipped_sglang_weight(weight_name: str) -> bool:
    """Return True for visual, MTP, or rotary inv_freq weights skipped by Qwen4Exp text loading."""
    if not isinstance(weight_name, str):
        raise SGLangConfigError(f"weight_name must be str, got {type(weight_name).__name__}")
    if any(weight_name.startswith(prefix) for prefix in SKIPPED_WEIGHT_PREFIXES):
        return True
    if weight_name == "rotary_emb.inv_freq" or weight_name.endswith(".rotary_emb.inv_freq"):
        return True
    return False


def is_strataq_adapter_weight(weight_name: str) -> bool:
    """Return True if weight_name matches a StrataQ or legacy MemT adapter parameter key."""
    if not isinstance(weight_name, str):
        raise SGLangConfigError(f"weight_name must be str, got {type(weight_name).__name__}")
    return _STRATAQ_WEIGHT_RE.fullmatch(weight_name) is not None


is_memt_adapter_weight = is_strataq_adapter_weight


def map_sglang_weight_key(
    weight_name: str,
    *,
    config: MemTQwen4Config | None = None,
) -> tuple[str, str | None]:
    """Classify and remap a checkpoint weight key into ('skip'|'memt'|'backbone', mapped_key)."""
    if not isinstance(weight_name, str) or not weight_name.strip():
        raise SGLangConfigError(f"weight_name must be a non-empty string, got {weight_name!r}")

    if is_skipped_sglang_weight(weight_name):
        return ("skip", None)

    memt_match = _MEMT_WEIGHT_RE.fullmatch(weight_name)
    if memt_match is not None:
        layer_idx = int(memt_match.group("layer_idx"))
        param_name = memt_match.group("param_name")
        if config is not None and layer_idx not in config.memt.memory_layer_indices:
            raise SGLangConfigError(
                f"MemT adapter weight {weight_name!r} targets non-memory layer {layer_idx} "
                f"(configured: {list(config.memt.memory_layer_indices)})"
            )
        canonical = _ADAPTER_KEY_TEMPLATE.format(layer_idx=layer_idx, param_name=param_name)
        return ("memt", canonical)

    mapped = weight_name
    if mapped.startswith("model.language_model."):
        mapped = "model." + mapped[len("model.language_model.") :]
    mapped = mapped.replace(".self_attn.", ".")
    return ("backbone", mapped)


def partition_checkpoint_weight_keys(
    weight_names: Iterable[str],
    *,
    config: MemTQwen4Config | None = None,
) -> dict[str, Any]:
    """Partition checkpoint keys into backbone, memt, and skipped groups (rejecting collisions)."""
    backbone: dict[str, str] = {}
    memt: dict[str, str] = {}
    skipped: list[str] = []
    seen_sources: set[str] = set()
    seen_backbone_targets: dict[str, str] = {}
    seen_memt_targets: dict[str, str] = {}

    for raw_key in weight_names:
        if raw_key in seen_sources:
            raise SGLangConfigError(f"Duplicate source weight key: {raw_key!r}")
        seen_sources.add(raw_key)
        kind, mapped = map_sglang_weight_key(raw_key, config=config)
        if kind == "skip":
            skipped.append(raw_key)
        elif kind == "memt":
            assert mapped is not None
            if mapped in seen_memt_targets:
                raise SGLangConfigError(
                    f"MemT weight key collision: {seen_memt_targets[mapped]!r} and "
                    f"{raw_key!r} both map to {mapped!r}"
                )
            seen_memt_targets[mapped] = raw_key
            memt[raw_key] = mapped
        else:
            assert mapped is not None
            if mapped in seen_backbone_targets:
                raise SGLangConfigError(
                    f"Backbone weight key collision: {seen_backbone_targets[mapped]!r} and "
                    f"{raw_key!r} both map to {mapped!r}"
                )
            seen_backbone_targets[mapped] = raw_key
            backbone[raw_key] = mapped

    return {"backbone": backbone, "memt": memt, "skipped": skipped}


def normalize_model_type(model_type: str) -> str:
    """Validate and normalize Qwen4 model_type variants to SGLang `qwen4_exp`."""
    if not isinstance(model_type, str) or model_type not in ALLOWED_SGLANG_MODEL_TYPES:
        raise SGLangConfigError(
            f"Unsupported SGLang model_type {model_type!r}; expected one of "
            f"{sorted(ALLOWED_SGLANG_MODEL_TYPES)} (legacy qwen3_5_moe and non-Qwen4 backbones "
            "are not compatible with Qwen4ExpForConditionalGeneration)"
        )
    return "qwen4_exp"


def validate_model_type(model_type: str) -> str:
    """Validate a Qwen4 SGLang model_type string and return its normalized name."""
    return normalize_model_type(model_type)


def validate_quantization(quantization: str | None) -> str | None:
    """Validate supported SGLang Qwen4Exp quantization / precision schemes (BF16 or FP8)."""
    if quantization is None:
        return None
    if not isinstance(quantization, str):
        raise SGLangConfigError(
            f"Unsupported SGLang quantization {quantization!r}; expected None, 'bf16', "
            "'bfloat16', 'fp8', or 'blockwise_fp8'"
        )
    low = quantization.strip().lower()
    if quantization != low or low == "":
        raise SGLangConfigError(
            f"Unsupported SGLang quantization {quantization!r}; expected lowercase BF16 or FP8"
        )
    if low in ("bf16", "bfloat16"):
        return "bfloat16"
    if low in ("fp8", "blockwise_fp8", "float8_e4m3fn"):
        return low
    raise SGLangConfigError(
        f"Unsupported SGLang quantization {quantization!r}; Qwen4Exp MemT serving supports "
        "only BF16 (None/'bf16'/'bfloat16') and FP8 ('fp8'/'blockwise_fp8')"
    )


def validate_sglang_dtype(dtype: str) -> str:
    """Validate SGLang weight/activation dtype for Qwen4Exp MemT serving."""
    if not isinstance(dtype, str) or not dtype:
        raise SGLangConfigError(f"Unsupported SGLang dtype {dtype!r}; expected BF16 or FP8")
    low = dtype.strip().lower()
    if dtype != low:
        raise SGLangConfigError(f"Unsupported SGLang dtype {dtype!r}")
    if low in ("bf16", "bfloat16"):
        return "bfloat16"
    if low in ("auto", "fp8", "float8_e4m3fn"):
        return low
    raise SGLangConfigError(
        f"Unsupported SGLang dtype {dtype!r}; expected one of 'auto', 'bf16', 'bfloat16', 'fp8'"
    )


def validate_sglang_attention_backend(attn_implementation: str) -> str:
    """Validate Qwen4 QSA attention backend, rejecting unsupported flash_attention_2."""
    if not isinstance(attn_implementation, str) or attn_implementation not in ALLOWED_SGLANG_ATTENTION_BACKENDS:
        raise SGLangConfigError(
            f"Unsupported SGLang attention backend {attn_implementation!r}; Qwen4 QSA "
            "indexed_attention forbids 'flash_attention_2' (use 'sdpa', 'eager', or 'qsa_native')"
        )
    return attn_implementation


def validate_sglang_memory_layers(
    memory_layer_indices: Sequence[int],
    *,
    num_hidden_layers: int = 40,
    full_attention_interval: int = 4,
) -> tuple[int, ...]:
    """Validate that MemT SGLang hook layer indices are non-empty, unique, in-range QSA layers."""
    if not _is_strict_int(num_hidden_layers) or num_hidden_layers < 1:
        raise SGLangConfigError(
            f"num_hidden_layers must be a positive int, got {num_hidden_layers!r}"
        )
    if not _is_strict_int(full_attention_interval) or full_attention_interval < 1:
        raise SGLangConfigError(
            f"full_attention_interval must be a positive int, got {full_attention_interval!r}"
        )
    if isinstance(memory_layer_indices, (str, bytes)) or not isinstance(
        memory_layer_indices, Sequence
    ):
        raise SGLangConfigError(
            f"memory_layer_indices must be a sequence of ints, got {type(memory_layer_indices).__name__}"
        )
    if len(memory_layer_indices) == 0:
        raise SGLangConfigError("memory_layer_indices must be non-empty")

    seen: set[int] = set()
    validated: list[int] = []
    for idx in memory_layer_indices:
        if not _is_strict_int(idx):
            raise SGLangConfigError(f"memory_layer_indices entry must be int, got {idx!r}")
        if idx < 0 or idx >= num_hidden_layers:
            raise SGLangConfigError(
                f"memory layer index {idx} out of range [0, {num_hidden_layers})"
            )
        if idx in seen:
            raise SGLangConfigError(f"Duplicate memory layer index {idx}")
        if (idx + 1) % full_attention_interval != 0:
            raise SGLangConfigError(
                f"Layer {idx} is a linear_attention layer, not a QSA indexed_attention layer "
                f"(expected (idx + 1) % {full_attention_interval} == 0)"
            )
        seen.add(idx)
        validated.append(int(idx))
    return tuple(validated)


def validate_alt_stream_sync(alt_stream_sync: bool | Mapping[str, Any]) -> bool:
    """Validate that Qwen4Exp overlapped sparse indexer alt_stream synchronization is enabled."""
    if isinstance(alt_stream_sync, bool):
        if alt_stream_sync is not True:
            raise SGLangHookError(
                "alt_stream_sync must be True when Qwen4Exp overlapped sparse indexer is active "
                "(unsynchronized alt_stream risks reading stale QSA outputs)"
            )
        return True
    if isinstance(alt_stream_sync, Mapping):
        if alt_stream_sync.get("allow_unsynced_alt_stream") is True:
            raise SGLangHookError("allow_unsynced_alt_stream=True is forbidden for MemT hooks")
        if alt_stream_sync.get("synchronized") is not True:
            raise SGLangHookError(
                "alt_stream sync descriptor must set synchronized=True before o_proj injection"
            )
        return True
    raise SGLangHookError(
        f"alt_stream_sync must be True or a synchronized mapping, got {alt_stream_sync!r}"
    )


def _derive_default_server_config(memt_config: MemTQwen4Config) -> SGLangQwen4Config:
    quant = "fp8" if memt_config.backbone_precision == "fp8" else None
    ple_dtype = "float8_e4m3fn" if memt_config.ple_precision == "fp8" else "bfloat16"
    return SGLangQwen4Config(
        dtype="bfloat16",
        quantization=quant,
        ple_offload_embedding=bool(memt_config.backbone.ple_layer_ids),
        ple_embedding_dtype=ple_dtype if memt_config.backbone.ple_layer_ids else None,
        overlap_indexer=True,
    )


def validate_sglang_config(
    config: MemTQwen4Config | SGLangQwen4Config | Mapping[str, Any],
    server_cfg: SGLangQwen4Config | None = None,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Validate a MemTQwen4Config, SGLangQwen4Config, or dict serving payload for SGLang >= 1.0."""
    if isinstance(config, MemTQwen4Config):
        eff_server = (
            _derive_default_server_config(config) if server_cfg is None else server_cfg
        )
        warnings = validate_sglang_qwen4_config(eff_server, config, strict=strict)
        validate_model_type(config.backbone.model_type)
        validate_quantization(
            None if config.backbone_precision == "bf16" else config.backbone_precision
        )
        validate_sglang_attention_backend(config.backbone.attn_implementation)
        plan = build_qwen4_exp_hook_plan(config, eff_server)
        return {
            "valid": True,
            "architecture": SGLANG_ARCHITECTURE,
            "model_type": "qwen4_exp",
            "normalized_model_type": "qwen4_exp",
            "dtype": eff_server.dtype,
            "quantization": eff_server.quantization,
            "memory_layer_indices": list(plan.memory_layer_indices),
            "hook_targets": [
                {
                    "layer_idx": s.layer_idx,
                    "qkv_proj": s.qkv_proj_path,
                    "o_proj": s.o_proj_path,
                    "requires_alt_stream_sync": s.requires_alt_stream_sync,
                }
                for s in plan.specs
            ],
            "alt_stream_sync": eff_server.overlap_indexer,
            "warnings": warnings,
        }

    if isinstance(config, SGLangQwen4Config):
        if config.sglang_version is not None:
            validate_sglang_version(config.sglang_version)
        validate_sglang_dtype(config.dtype)
        validate_quantization(config.quantization)
        if config.disable_radix_cache is not True:
            raise SGLangConfigError("disable_radix_cache=True is mandatory for MemT serving")
        for flag in ("enable_lora", "enable_torch_compile", "enable_dp_attention", "enable_mixed_chunk"):
            if getattr(config, flag) is True:
                raise SGLangConfigError(f"{flag}=True is disallowed for Qwen4Exp MemT serving")
        return {
            "valid": True,
            "architecture": SGLANG_ARCHITECTURE,
            "model_type": "qwen4_exp",
            "normalized_model_type": "qwen4_exp",
            "dtype": config.dtype,
            "quantization": config.quantization,
            "alt_stream_sync": config.overlap_indexer,
            "warnings": [],
        }

    if isinstance(config, Mapping):
        data = dict(config)
    elif callable(getattr(config, "to_dict", None)):
        raw_d = config.to_dict()
        if not isinstance(raw_d, Mapping):
            raise SGLangConfigError("config.to_dict() must return a mapping")
        data = dict(raw_d)
    else:
        raise SGLangConfigError(
            f"Unsupported config object for SGLang validation: {type(config).__name__}"
        )

    raw_bb = data.get("backbone")
    bb_map: Mapping[str, Any] = raw_bb if isinstance(raw_bb, Mapping) else {}
    raw_memt = data.get("memt")
    memt_map: Mapping[str, Any] = raw_memt if isinstance(raw_memt, Mapping) else {}

    for ver_key in ("sglang_version", "version"):
        if ver_key in data and data[ver_key] is not None:
            validate_sglang_version(data[ver_key])

    normalized_mt = "qwen4_exp"
    if "model_type" in data:
        normalized_mt = normalize_model_type(data["model_type"])
    if "model_type" in bb_map:
        normalized_mt = normalize_model_type(bb_map["model_type"])

    resolved_quant: str | None = None
    for q_key in ("quantization", "quant_method", "backbone_precision"):
        if q_key in data:
            resolved_quant = validate_quantization(data[q_key])

    resolved_dtype = "bfloat16"
    for d_key in ("dtype", "torch_dtype", "weight_dtype"):
        if d_key in data and data[d_key] is not None:
            resolved_dtype = validate_sglang_dtype(data[d_key])

    for a_key in ("attn_implementation", "attention_backend", "attn_backend"):
        if a_key in data and data[a_key] is not None:
            validate_sglang_attention_backend(data[a_key])
        if a_key in bb_map and bb_map[a_key] is not None:
            validate_sglang_attention_backend(bb_map[a_key])

    raw_num_layers = data.get("num_hidden_layers", bb_map.get("num_hidden_layers", 40))
    raw_interval = data.get("full_attention_interval", bb_map.get("full_attention_interval", 4))
    num_layers = int(raw_num_layers if raw_num_layers is not None else 40)
    interval = int(raw_interval if raw_interval is not None else 4)
    resolved_layers: tuple[int, ...] = tuple(
        i for i in range(num_layers) if (i + 1) % interval == 0
    )
    for l_key in ("memory_layer_indices", "hook_layer_indices", "qsa_layer_indices"):
        if l_key in data and data[l_key] is not None:
            resolved_layers = validate_sglang_memory_layers(
                data[l_key],
                num_hidden_layers=num_layers,
                full_attention_interval=interval,
            )
        elif l_key in memt_map and memt_map[l_key] is not None:
            resolved_layers = validate_sglang_memory_layers(
                memt_map[l_key],
                num_hidden_layers=num_layers,
                full_attention_interval=interval,
            )

    if data.get("allow_unsynced_alt_stream") is True:
        raise SGLangHookError("allow_unsynced_alt_stream=True is forbidden for MemT hooks")
    for s_key in (
        "alt_stream_sync",
        "require_alt_stream_sync",
        "sync_alt_stream",
        "indexer_alt_stream_sync",
        "alt_stream_synchronized",
    ):
        if s_key in data and data[s_key] is not None:
            validate_alt_stream_sync(data[s_key])

    for f_key in ("flags", "serving_flags", "extra_args"):
        flags_val = data.get(f_key)
        if isinstance(flags_val, Sequence) and not isinstance(flags_val, (str, bytes)):
            for item in flags_val:
                item_norm = str(item).lstrip("-").replace("-", "_")
                if item_norm in DISALLOWED_SGLANG_FLAGS:
                    raise SGLangConfigError(
                        f"Serving flag {item!r} is disallowed for Qwen4Exp MemT"
                    )
    extra_args_map = data.get("extra_server_args")
    if isinstance(extra_args_map, Mapping):
        for k, v in extra_args_map.items():
            if k in DISALLOWED_SGLANG_FLAGS and bool(v):
                raise SGLangConfigError(
                    f"extra_server_args[{k!r}]={v!r} enables a disallowed Qwen4Exp flag"
                )

    return {
        "valid": True,
        "architecture": SGLANG_ARCHITECTURE,
        "model_type": normalized_mt,
        "normalized_model_type": normalized_mt,
        "dtype": resolved_dtype,
        "quantization": resolved_quant,
        "memory_layer_indices": list(resolved_layers),
        "hook_targets": [
            {
                "layer_idx": layer_idx,
                "qkv_proj": f"model.layers.{layer_idx}.qkv_proj",
                "o_proj": f"model.layers.{layer_idx}.o_proj",
                "requires_alt_stream_sync": True,
            }
            for layer_idx in resolved_layers
        ],
        "alt_stream_sync": True,
        "warnings": [],
    }


def normalize_sglang_config(
    payload: MemTQwen4Config | SGLangQwen4Config | Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and normalize a Qwen4 serving configuration into canonical `qwen4_exp` form."""
    return validate_sglang_config(payload)

