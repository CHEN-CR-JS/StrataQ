"""Frozen-backbone MemTQwen4MoeForCausalLM adapter & post-HC / pre-o_proj hook controller.

Clean-room MIT implementation derived strictly from arXiv 2610.26825v3 and public Apache-2.0
Hugging Face transformers >= 5.27.1 `qwen4_moe` execution contracts.
Pure-Python validation, planning, and MemTHookController work with zero ML libraries installed;
PyTorch / transformers imports remain strictly lazy.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import inspect
import math
import re
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, TypeGuard

from strataq.backbone.ple_offload import (
    PLE_NGRAM_PARAM_SUFFIX,
    PLE_SHARD_KEY_RE,
    PLEOffloadError,
    build_ple_device_map,
    get_no_placement_params,
    load_ple_index_map,
    plan_sharded_ple_load,
    prepare_ple_forward_kwargs,
    stream_load_ple_shards_into_tensor,
)
from strataq.config import (
    ALLOWED_ATTN_IMPLEMENTATIONS,
    ConfigValidationError,
    MemTQwen4Config,
    normalize_layer_types,
)
from strataq.memory.state import SessionMemoryState, compute_layer_state_shape

if TYPE_CHECKING:
    from torch import Tensor

    from strataq.memory.block import Qwen4MemoryBlock
else:
    Tensor = Any
    Qwen4MemoryBlock = Any


def _has_torch_no_import() -> bool:
    """Return True if PyTorch is discoverable without eagerly importing it."""
    return importlib.util.find_spec("torch") is not None


def _require_torch_lazy() -> Any:
    """Lazily import PyTorch via strataq.memory.gdn2.require_torch."""
    from strataq.memory.gdn2 import require_torch as _req_torch

    return _req_torch()


has_torch = _has_torch_no_import
require_torch = _require_torch_lazy

__all__ = [
    "DEFAULT_BNB_4BIT_SKIP_MODULES",
    "FORBIDDEN_ATTN_IMPLEMENTATIONS",
    "IGNORED_CHECKPOINT_KEY_PATTERNS",
    "IGNORED_CHECKPOINT_KEY_PREFIXES",
    "MIN_TRANSFORMERS_VERSION",
    "PLE_NO_PLACEMENT_PARAM",
    "BackboneAdapterError",
    "BackboneHookPlan",
    "HookAttachmentSpec",
    "HookContractError",
    "MemTHookController",
    "MemTQwen4MoeForCausalLM",
    "PretrainedLoadPlan",
    "StrataQHookController",
    "StrataQQwen4MoeForCausalLM",
    "build_hook_plan",
    "build_pretrained_load_plan",
    "filter_text_only_state_dict_keys",
    "has_accelerate",
    "has_bitsandbytes",
    "has_transformers",
    "is_ignored_text_only_key",
    "normalize_text_only_hf_config_dict",
    "parse_version_tuple",
    "require_transformers",
    "strip_non_text_keys",
    "validate_attn_implementation",
    "validate_pre_oproj_input_shape",
    "validate_self_attn_input_shape",
]

MIN_TRANSFORMERS_VERSION: Final[tuple[int, int, int]] = (5, 27, 1)
IGNORED_CHECKPOINT_KEY_PREFIXES: Final[tuple[str, ...]] = (
    "model.visual.",
    "visual.",
    "mtp.",
)
IGNORED_CHECKPOINT_KEY_PATTERNS: Final[tuple[str, ...]] = (
    r"^mtp(\.|$)",
    r"^model\.visual(\.|$)",
    r"^visual(\.|$)",
)
_IGNORED_KEY_REGEXES: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pat) for pat in IGNORED_CHECKPOINT_KEY_PATTERNS
)
FORBIDDEN_ATTN_IMPLEMENTATIONS: Final[frozenset[str]] = frozenset(
    {"flash_attention_2", "flash_attention_3", "flex_attention"}
)
PLE_NO_PLACEMENT_PARAM: Final[str] = PLE_NGRAM_PARAM_SUFFIX
DEFAULT_BNB_4BIT_SKIP_MODULES: Final[tuple[str, ...]] = (
    "lm_head",
    "embed_tokens",
    "ple",
    "ngram_embedding",
    "attn_hyper_connection",
    "mlp_hyper_connection",
    "hyper_connection_mixer",
    "indexer",
    "gate",
)
_NON_TEXT_CONFIG_KEYS: Final[frozenset[str]] = frozenset(
    {
        "vision_config",
        "visual",
        "mtp",
        "mtp_layer_types",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    }
)
_VERSION_RE: Final[re.Pattern[str]] = re.compile(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?")


class BackboneAdapterError(RuntimeError):
    """Base error for MemTQwen4MoeForCausalLM loading, freezing, or runtime dispatch."""


class HookContractError(BackboneAdapterError, ValueError):
    """Raised when a MemT backbone hook detects a tensor geometry or invocation violation."""


def _is_layer_sequence(obj: Any) -> bool:
    """Return True for Python Sequences and indexable module containers like torch.nn.ModuleList."""
    if obj is None or isinstance(obj, (str, bytes, bytearray, Mapping)):
        return False
    if isinstance(obj, Sequence):
        return True
    # torch.nn.ModuleList inherits from nn.Module, not collections.abc.Sequence.
    # Reject raw tensors/arrays (which expose .shape and .dtype).
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        return False
    return (
        callable(getattr(obj, "__len__", None))
        and callable(getattr(obj, "__getitem__", None))
        and callable(getattr(obj, "__iter__", None))
    )


def _is_strict_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise BackboneAdapterError(f"{name} must be a strict bool, got {value!r}")
    return value


def parse_version_tuple(version_str: str) -> tuple[int, int, int]:
    """Parse a version string like '5.27.1', '5.28.0.dev0', or '5.27.1rc1' into (major, minor, patch)."""
    if not isinstance(version_str, str) or not version_str.strip():
        raise BackboneAdapterError(f"Version string must be a non-empty str, got {version_str!r}")
    match = _VERSION_RE.match(version_str)
    if match is None:
        raise BackboneAdapterError(f"Could not parse semantic version from {version_str!r}")
    major = int(match.group(1))
    minor = int(match.group(2)) if match.group(2) is not None else 0
    patch = int(match.group(3)) if match.group(3) is not None else 0
    return (major, minor, patch)


def has_transformers() -> bool:
    """Return True if Hugging Face transformers is discoverable without importing it."""
    return importlib.util.find_spec("transformers") is not None


def has_bitsandbytes() -> bool:
    """Return True if bitsandbytes is discoverable without importing it."""
    return importlib.util.find_spec("bitsandbytes") is not None


def has_accelerate() -> bool:
    """Return True if accelerate is discoverable without importing it."""
    return importlib.util.find_spec("accelerate") is not None


def require_transformers(
    min_version: tuple[int, int, int] = MIN_TRANSFORMERS_VERSION,
) -> Any:
    """Lazily import Hugging Face transformers and enforce >= 5.27.1 Qwen4Moe support."""
    try:
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise ImportError(
            "Hugging Face transformers >= 5.27.1 is required for Qwen4MoeForCausalLM. "
            "Install optional dependencies with: pip install 'strataq[torch]'"
        ) from exc

    raw_ver = getattr(transformers, "__version__", "")
    try:
        parsed_ver = parse_version_tuple(str(raw_ver))
    except BackboneAdapterError as exc:
        raise ImportError(
            f"Unable to parse installed transformers.__version__={raw_ver!r}; "
            f"requires transformers >= {'.'.join(str(x) for x in min_version)}"
        ) from exc

    if parsed_ver < min_version:
        raise ImportError(
            f"Installed transformers {raw_ver!r} is too old for Qwen4-35B-A3B; "
            f"requires transformers >= {'.'.join(str(x) for x in min_version)}"
        )
    if not hasattr(transformers, "Qwen4MoeForCausalLM") or not hasattr(
        transformers, "Qwen4MoeTextConfig"
    ):
        raise ImportError(
            f"Installed transformers {raw_ver!r} does not expose Qwen4MoeForCausalLM / "
            "Qwen4MoeTextConfig; upgrade to transformers >= 5.27.1"
        )
    return transformers


def validate_attn_implementation(attn_implementation: str) -> str:
    """Enforce Qwen4-supported attention backends ('sdpa' or 'eager'); block flash/flex."""
    if not isinstance(attn_implementation, str) or not attn_implementation.strip():
        raise ConfigValidationError(
            f"attn_implementation must be a non-empty string, got {attn_implementation!r}"
        )
    if attn_implementation in FORBIDDEN_ATTN_IMPLEMENTATIONS:
        raise ConfigValidationError(
            f"Unsupported attn_implementation={attn_implementation!r}: "
            "Qwen4MoePreTrainedModel sets _supports_flash_attn=False and "
            "_supports_flex_attn=False; use 'sdpa' or 'eager'"
        )
    if attn_implementation not in ALLOWED_ATTN_IMPLEMENTATIONS:
        raise ConfigValidationError(
            f"Invalid attn_implementation={attn_implementation!r}; "
            f"expected one of {sorted(ALLOWED_ATTN_IMPLEMENTATIONS)}"
        )
    return attn_implementation


def is_ignored_text_only_key(key: str) -> bool:
    """Return True if a checkpoint weight key belongs to visual or MTP modules stripped in text-only mode."""
    if not isinstance(key, str):
        raise ValueError(f"Weight key must be str, got {type(key).__name__}")
    return any(rx.match(key) is not None for rx in _IGNORED_KEY_REGEXES)


def filter_text_only_state_dict_keys(keys: Iterable[str]) -> tuple[list[str], list[str]]:
    """Partition state_dict keys into (kept_text_keys, stripped_visual_or_mtp_keys)."""
    kept: list[str] = []
    stripped: list[str] = []
    for key in keys:
        if is_ignored_text_only_key(key):
            stripped.append(key)
        else:
            kept.append(key)
    return kept, stripped


def strip_non_text_keys(state_dict: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Non-mutating filter dropping model.visual.*, visual.*, and mtp.* entries from a state_dict."""
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"state_dict must be a Mapping, got {type(state_dict).__name__}")
    kept: dict[str, Any] = {}
    stripped: list[str] = []
    for key, val in state_dict.items():
        if is_ignored_text_only_key(key):
            stripped.append(key)
        else:
            kept[key] = val
    return kept, stripped


def normalize_text_only_hf_config_dict(raw_config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a multimodal or text Qwen4 HF config dict into text-only Qwen4MoeTextConfig form."""
    if not isinstance(raw_config, Mapping):
        raise ConfigValidationError(
            f"raw_config must be a mapping, got {type(raw_config).__name__}"
        )

    if isinstance(raw_config.get("text_config"), Mapping):
        cfg = dict(raw_config["text_config"])
        if "attn_implementation" not in cfg and "attn_implementation" in raw_config:
            cfg["attn_implementation"] = raw_config["attn_implementation"]
    else:
        cfg = dict(raw_config)

    for key in _NON_TEXT_CONFIG_KEYS:
        cfg.pop(key, None)

    cfg["model_type"] = "qwen4_moe_text"
    cfg["mtp_num_hidden_layers"] = 0
    cfg["num_mtp_layers"] = 0

    if "layer_types" in cfg and cfg["layer_types"] is not None:
        cfg["layer_types"] = list(
            normalize_layer_types(cfg["layer_types"], target="indexed_attention")
        )

    if "attn_implementation" in cfg and cfg["attn_implementation"] is not None:
        cfg["attn_implementation"] = validate_attn_implementation(cfg["attn_implementation"])
    else:
        cfg["attn_implementation"] = "sdpa"

    if "eos_token_id" in cfg and cfg["eos_token_id"] is not None:
        eos = cfg["eos_token_id"]
        if _is_strict_int(eos):
            cfg["eos_token_id"] = [int(eos)]
        elif isinstance(eos, Sequence) and not isinstance(eos, (str, bytes)):
            coerced_eos: list[int] = []
            for elem in eos:
                if not _is_strict_int(elem):
                    raise ConfigValidationError(
                        f"eos_token_id entries must be ints, got {elem!r}"
                    )
                coerced_eos.append(int(elem))
            cfg["eos_token_id"] = coerced_eos
        else:
            raise ConfigValidationError(f"Invalid eos_token_id in HF config: {eos!r}")

    if "ple_layer_ids" in cfg and cfg["ple_layer_ids"] is not None:
        ple_ids = cfg["ple_layer_ids"]
        if isinstance(ple_ids, Sequence) and not isinstance(ple_ids, (str, bytes)):
            cfg["ple_layer_ids"] = [int(x) for x in ple_ids]

    if isinstance(cfg.get("rope_parameters"), Mapping):
        rp = dict(cfg["rope_parameters"])
        rp.setdefault("rope_type", "default")
        if "mrope_section" in rp and isinstance(rp["mrope_section"], Sequence):
            rp["mrope_section"] = [int(x) for x in rp["mrope_section"]]
        cfg["rope_parameters"] = rp

    return cfg


@dataclass(frozen=True)
class HookAttachmentSpec:
    """Exact QSA layer hook attachment geometry (post-attn_hyper_connection / pre-o_proj)."""

    layer_idx: int
    layer_type: str
    self_attn_path: str
    o_proj_path: str
    expected_input_dim: int
    forbidden_stream_dim: int
    expected_pre_oproj_dim: int
    expected_state_shape: tuple[int, ...]


@dataclass(frozen=True)
class BackboneHookPlan:
    """Validated plan of all MemT hook attachment points across Qwen4 QSA layers."""

    specs: tuple[HookAttachmentSpec, ...]
    memory_layer_indices: tuple[int, ...]
    hidden_size: int
    hc_stream_dim: int
    readout_width: int
    attn_implementation: str
    ignored_key_patterns: tuple[str, ...]
    expected_adapter_params: int
    expected_state_bytes_fp32: int

    def spec_for_layer(self, layer_idx: int) -> HookAttachmentSpec:
        if not _is_strict_int(layer_idx):
            raise HookContractError(f"layer_idx must be an integer, got {layer_idx!r}")
        for spec in self.specs:
            if spec.layer_idx == layer_idx:
                return spec
        raise HookContractError(
            f"Layer {layer_idx} is not in BackboneHookPlan "
            f"(available: {list(self.memory_layer_indices)})"
        )


def build_hook_plan(config: MemTQwen4Config) -> BackboneHookPlan:
    """Construct and validate the exact post-HC / pre-o_proj hook attachment plan."""
    if not isinstance(config, MemTQwen4Config):
        raise ConfigValidationError(
            f"config must be a MemTQwen4Config instance, got {type(config).__name__}"
        )
    config.validate(strict=False)
    attn_impl = validate_attn_implementation(config.backbone.attn_implementation)
    layer_types = config.backbone.resolved_layer_types
    hidden_size = config.backbone.hidden_size
    hc_stream_dim = config.backbone.hc_count * hidden_size
    readout_width = config.memt.num_heads * config.memt.head_dim
    state_shape = compute_layer_state_shape(config)

    specs: list[HookAttachmentSpec] = []
    for layer_idx in config.memt.memory_layer_indices:
        if layer_types[layer_idx] != "indexed_attention":
            raise HookContractError(
                f"Cannot attach MemT hook to non-QSA layer {layer_idx} "
                f"(layer_type={layer_types[layer_idx]!r})"
            )
        specs.append(
            HookAttachmentSpec(
                layer_idx=layer_idx,
                layer_type="indexed_attention",
                self_attn_path=f"model.layers.{layer_idx}.self_attn",
                o_proj_path=f"model.layers.{layer_idx}.self_attn.o_proj",
                expected_input_dim=hidden_size,
                forbidden_stream_dim=hc_stream_dim,
                expected_pre_oproj_dim=readout_width,
                expected_state_shape=state_shape,
            )
        )

    return BackboneHookPlan(
        specs=tuple(specs),
        memory_layer_indices=config.memt.memory_layer_indices,
        hidden_size=hidden_size,
        hc_stream_dim=hc_stream_dim,
        readout_width=readout_width,
        attn_implementation=attn_impl,
        ignored_key_patterns=IGNORED_CHECKPOINT_KEY_PATTERNS,
        expected_adapter_params=config.memory_param_count(),
        expected_state_bytes_fp32=config.state_bytes_fp32(),
    )


def validate_self_attn_input_shape(
    shape: Sequence[int],
    *,
    layer_idx: int,
    expected_hidden_size: int,
    hc_stream_dim: int,
) -> tuple[int, ...]:
    """Validate post-attn_hyper_connection hidden_states entering self_attn; reject 4-stream residual."""
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise HookContractError(
            f"Layer {layer_idx} self_attn input shape must be a sequence, got {shape!r}"
        )
    dims = tuple(int(d) for d in shape)
    if len(dims) not in (2, 3) or any(d < 0 for d in dims):
        raise HookContractError(
            f"Layer {layer_idx} self_attn hook expects 2D (T, H) or 3D (B, T, H) non-negative "
            f"shape, got {dims}"
        )
    last_dim = dims[-1]
    if hc_stream_dim != expected_hidden_size and last_dim == hc_stream_dim:
        raise HookContractError(
            f"Layer {layer_idx} self_attn hook received {hc_stream_dim}-d 4-stream "
            f"Hyper-Connection residual instead of {expected_hidden_size}-d "
            "post-attn_hyper_connection hidden state; attach hooks to self_attn, not decoder_layer"
        )
    if last_dim != expected_hidden_size:
        raise HookContractError(
            f"Layer {layer_idx} self_attn hook expected last dim {expected_hidden_size}, "
            f"got {last_dim} (shape={dims})"
        )
    return dims


def validate_pre_oproj_input_shape(
    shape: Sequence[int],
    *,
    layer_idx: int,
    expected_width: int,
    expected_batch_seq: tuple[int, ...],
) -> tuple[int, ...]:
    """Validate sigmoid-gated attention output immediately before self_attn.o_proj."""
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise HookContractError(
            f"Layer {layer_idx} o_proj input shape must be a sequence, got {shape!r}"
        )
    dims = tuple(int(d) for d in shape)
    if len(dims) != len(expected_batch_seq) + 1 or any(d < 0 for d in dims):
        raise HookContractError(
            f"Layer {layer_idx} o_proj hook expected rank {len(expected_batch_seq) + 1} "
            f"matching {expected_batch_seq}, got {dims}"
        )
    if dims[:-1] != expected_batch_seq:
        raise HookContractError(
            f"Layer {layer_idx} o_proj hook batch/seq dims {dims[:-1]} do not match "
            f"captured self_attn input {expected_batch_seq} (possible stale scratch buffer)"
        )
    if dims[-1] != expected_width:
        raise HookContractError(
            f"Layer {layer_idx} o_proj hook expected pre-o_proj width {expected_width}, "
            f"got {dims[-1]} (shape={dims})"
        )
    return dims


@dataclass(frozen=True)
class PretrainedLoadPlan:
    """Pure-Python plan governing Qwen4MoeForCausalLM.from_pretrained loading & quantization."""

    model_id_or_path: str
    backbone_precision: str
    ple_device: str
    ple_precision: str
    sharded_ple_loader: bool
    attn_implementation: str
    torch_dtype_name: str
    device_map: str | dict[str, Any] | None
    use_bitsandbytes_nf4: bool
    bnb_config_kwargs: dict[str, Any] | None
    ignored_key_patterns: tuple[str, ...]
    ple_no_placement_params: tuple[str, ...]
    trust_remote_code: bool
    local_files_only: bool
    notes: tuple[str, ...]


def build_pretrained_load_plan(
    model_id_or_path: str | Path,
    memt_config: MemTQwen4Config,
    *,
    attn_implementation: str | None = None,
    device_map: str | dict[str, Any] | None = "auto",
    trust_remote_code: bool = False,
    local_files_only: bool = False,
) -> PretrainedLoadPlan:
    """Validate and construct a pretrained Qwen4-35B-A3B load plan (BF16 / FP8 / 4-bit NF4)."""
    if not isinstance(model_id_or_path, (str, Path)):
        raise BackboneAdapterError(
            f"model_id_or_path must be str or Path, got {type(model_id_or_path).__name__}"
        )
    model_str = str(model_id_or_path).strip()
    if not model_str:
        raise BackboneAdapterError("model_id_or_path must be a non-empty path or repo ID")
    if not isinstance(memt_config, MemTQwen4Config):
        raise ConfigValidationError(
            f"memt_config must be a MemTQwen4Config instance, got {type(memt_config).__name__}"
        )
    _require_bool(trust_remote_code, "trust_remote_code")
    _require_bool(local_files_only, "local_files_only")

    memt_config.validate(strict=False)
    eff_attn = (
        memt_config.backbone.attn_implementation
        if attn_implementation is None
        else attn_implementation
    )
    eff_attn = validate_attn_implementation(eff_attn)

    notes: list[str] = []
    use_bnb = False
    bnb_kwargs: dict[str, Any] | None = None

    if memt_config.backbone_precision == "int4":
        use_bnb = True
        bnb_kwargs = {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bfloat16",
            "llm_int8_skip_modules": list(DEFAULT_BNB_4BIT_SKIP_MODULES),
        }
        notes.append("4-bit NF4 bitsandbytes quantization with BF16 compute; PLE & HC skipped.")
    elif memt_config.backbone_precision == "fp8":
        notes.append(
            "FP8 backbone uses checkpoint block-wise [128, 128] quantization_config with BF16 "
            "compute dtype for non-quantized weights."
        )
    else:
        notes.append("Native BF16 frozen backbone load.")

    ple_no_place = (
        get_no_placement_params(memt_config)
        if memt_config.ple_device in ("cpu", "auto") and memt_config.backbone.ple_layer_ids
        else ()
    )
    if ple_no_place:
        notes.append(
            f"Pinning {ple_no_place[0]} off GPU via _no_placement_params (ple_device="
            f"{memt_config.ple_device!r}, sharded_ple_loader={memt_config.sharded_ple_loader})."
        )

    return PretrainedLoadPlan(
        model_id_or_path=model_str,
        backbone_precision=memt_config.backbone_precision,
        ple_device=memt_config.ple_device,
        ple_precision=memt_config.ple_precision,
        sharded_ple_loader=memt_config.sharded_ple_loader,
        attn_implementation=eff_attn,
        torch_dtype_name="bfloat16",
        device_map=device_map,
        use_bitsandbytes_nf4=use_bnb,
        bnb_config_kwargs=bnb_kwargs,
        ignored_key_patterns=IGNORED_CHECKPOINT_KEY_PATTERNS,
        ple_no_placement_params=ple_no_place,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
        notes=tuple(notes),
    )


@dataclass
class _ForwardRuntimeContext:
    mode: Literal["read", "commit", "bypass"]
    memory_read_enabled: bool
    read_states: Mapping[int, Any] | None
    captured_hidden: dict[int, Any] = field(default_factory=dict)
    commit_hidden: dict[int, Any] = field(default_factory=dict)
    capture_for_commit: bool = False


def _infer_block_device(block: Any) -> Any:
    params_fn = getattr(block, "parameters", None)
    if callable(params_fn):
        try:
            first_param = next(iter(params_fn()))
        except StopIteration:
            return None
        return getattr(first_param, "device", None)
    return None


def _align_tensor_device(tensor: Any, target_device: Any) -> Any:
    if target_device is None:
        return tensor
    cur_dev = getattr(tensor, "device", None)
    if cur_dev is not None and cur_dev != target_device and hasattr(tensor, "to"):
        return tensor.to(device=target_device)
    return tensor


def _align_tensor_device_dtype(tensor: Any, reference: Any) -> Any:
    ref_dev = getattr(reference, "device", None)
    ref_dtype = getattr(reference, "dtype", None)
    cur_dev = getattr(tensor, "device", None)
    cur_dtype = getattr(tensor, "dtype", None)
    if (
        (ref_dev is not None and cur_dev is not None and cur_dev != ref_dev)
        or (ref_dtype is not None and cur_dtype is not None and cur_dtype != ref_dtype)
    ) and hasattr(tensor, "to"):
        kwargs: dict[str, Any] = {}
        if ref_dev is not None:
            kwargs["device"] = ref_dev
        if ref_dtype is not None:
            kwargs["dtype"] = ref_dtype
        return tensor.to(**kwargs)
    return tensor


class StrataQHookController:
    """Pure-Python & PyTorch hook controller enforcing exact post-HC / pre-o_proj StrataQ attachment."""

    def __init__(
        self,
        hook_plan: BackboneHookPlan,
        memory_blocks: Mapping[int, Any],
        *,
        memory_read_enabled: bool = True,
    ) -> None:
        if not isinstance(hook_plan, BackboneHookPlan):
            raise HookContractError(
                f"hook_plan must be a BackboneHookPlan, got {type(hook_plan).__name__}"
            )
        if not isinstance(memory_blocks, Mapping):
            raise HookContractError(
                f"memory_blocks must be a Mapping, got {type(memory_blocks).__name__}"
            )
        _require_bool(memory_read_enabled, "memory_read_enabled")

        expected_keys = set(hook_plan.memory_layer_indices)
        provided_keys = set(memory_blocks.keys())
        if provided_keys != expected_keys:
            missing = sorted(expected_keys - provided_keys)
            extra = sorted(provided_keys - expected_keys)
            raise HookContractError(
                f"memory_blocks layer keys mismatch: missing={missing}, extra={extra}"
            )

        self.hook_plan: BackboneHookPlan = hook_plan
        self.memory_blocks: dict[int, Any] = {
            idx: memory_blocks[idx] for idx in hook_plan.memory_layer_indices
        }
        self._memory_read_enabled: bool = memory_read_enabled
        self._ctx_stack: list[_ForwardRuntimeContext] = []
        self._hook_handles: list[Any] = []
        self._hooks_installed: bool = False

    @property
    def memory_read_enabled(self) -> bool:
        return self._memory_read_enabled

    @property
    def hooks_installed(self) -> bool:
        return self._hooks_installed

    @property
    def active_depth(self) -> int:
        return len(self._ctx_stack)

    def set_memory_read(self, enabled: bool) -> None:
        self._memory_read_enabled = _require_bool(enabled, "memory_read")

    def current_context(self) -> _ForwardRuntimeContext | None:
        return self._ctx_stack[-1] if self._ctx_stack else None

    @contextlib.contextmanager
    def push_context(
        self, ctx: _ForwardRuntimeContext
    ) -> Iterator[_ForwardRuntimeContext]:
        self._ctx_stack.append(ctx)
        try:
            yield ctx
        finally:
            ctx.captured_hidden.clear()
            ctx.commit_hidden.clear()
            if self._ctx_stack and self._ctx_stack[-1] is ctx:
                self._ctx_stack.pop()
            else:
                # Defensive cleanup if stack mutated unexpectedly.
                for idx in range(len(self._ctx_stack) - 1, -1, -1):
                    if self._ctx_stack[idx] is ctx:
                        self._ctx_stack.pop(idx)
                        break

    def make_self_attn_pre_hook(
        self, spec: HookAttachmentSpec
    ) -> Callable[[Any, tuple[Any, ...], dict[str, Any]], None]:
        def _pre_hook(
            _module: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> None:
            ctx = self.current_context()
            if ctx is None or ctx.mode == "bypass":
                return None

            if len(args) > 0:
                hidden_states = args[0]
            elif "hidden_states" in kwargs:
                hidden_states = kwargs["hidden_states"]
            else:
                raise HookContractError(
                    f"Layer {spec.layer_idx} self_attn pre-hook could not find hidden_states "
                    "in args[0] or kwargs['hidden_states']"
                )

            shape = getattr(hidden_states, "shape", None)
            if shape is None:
                raise HookContractError(
                    f"Layer {spec.layer_idx} self_attn hidden_states lacks .shape attribute"
                )

            validate_self_attn_input_shape(
                shape,
                layer_idx=spec.layer_idx,
                expected_hidden_size=spec.expected_input_dim,
                hc_stream_dim=spec.forbidden_stream_dim,
            )
            ctx.captured_hidden[spec.layer_idx] = hidden_states
            if ctx.capture_for_commit:
                ctx.commit_hidden[spec.layer_idx] = hidden_states
            return None

        return _pre_hook

    def make_o_proj_pre_hook(
        self, spec: HookAttachmentSpec
    ) -> Callable[
        [Any, tuple[Any, ...], dict[str, Any]],
        tuple[tuple[Any, ...], dict[str, Any]] | None,
    ]:
        block = self.memory_blocks[spec.layer_idx]

        def _pre_hook(
            _module: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
            ctx = self.current_context()
            if ctx is None or ctx.mode == "bypass":
                return None

            hidden_states = ctx.captured_hidden.pop(spec.layer_idx, None)
            if hidden_states is None:
                raise HookContractError(
                    f"Layer {spec.layer_idx} o_proj pre-hook fired without a preceding "
                    "self_attn pre-hook capture"
                )

            from_kwargs = False
            if len(args) > 0:
                attn_output = args[0]
            elif "input" in kwargs:
                attn_output = kwargs["input"]
                from_kwargs = True
            else:
                raise HookContractError(
                    f"Layer {spec.layer_idx} o_proj pre-hook could not find attn_output "
                    "in args[0] or kwargs['input']"
                )

            out_shape = getattr(attn_output, "shape", None)
            if out_shape is None:
                raise HookContractError(
                    f"Layer {spec.layer_idx} o_proj input lacks .shape attribute"
                )

            hidden_shape = tuple(int(d) for d in hidden_states.shape)
            validate_pre_oproj_input_shape(
                out_shape,
                layer_idx=spec.layer_idx,
                expected_width=spec.expected_pre_oproj_dim,
                expected_batch_seq=hidden_shape[:-1],
            )

            if not ctx.memory_read_enabled or ctx.read_states is None:
                return None

            layer_state = ctx.read_states.get(spec.layer_idx)
            if layer_state is None:
                return None

            block_dev = _infer_block_device(block)
            h_for_block = _align_tensor_device(hidden_states, block_dev)
            mem_out = block.forward_read(h_for_block, layer_state)
            mem_out = _align_tensor_device_dtype(mem_out, attn_output)

            combined = attn_output + mem_out
            if from_kwargs:
                new_kwargs = dict(kwargs)
                new_kwargs["input"] = combined
                return (args, new_kwargs)
            return ((combined, *args[1:]), kwargs)

        return _pre_hook

    def attach_to_layers(self, layers: Any) -> int:
        """Transactionally validate and attach self_attn + o_proj pre-hooks to all QSA layers."""
        if self._hooks_installed:
            raise BackboneAdapterError(
                "MemT hooks are already attached; call remove_hooks() first"
            )
        if not _is_layer_sequence(layers):
            raise HookContractError(
                f"layers must be a Sequence or ModuleList of decoder layers, got {type(layers).__name__}"
            )
        max_idx = max(self.hook_plan.memory_layer_indices)
        if len(layers) <= max_idx:
            raise HookContractError(
                f"Backbone has only {len(layers)} decoder layers; need at least {max_idx + 1}"
            )

        # Phase 1: Validate every target QSA layer BEFORE registering any hook.
        targets: list[tuple[HookAttachmentSpec, Any, Any]] = []
        for spec in self.hook_plan.specs:
            layer = layers[spec.layer_idx]
            ltype = getattr(layer, "layer_type", None)
            if ltype == "linear_attention":
                raise HookContractError(
                    f"Refusing to attach MemT hook to linear_attention layer {spec.layer_idx}"
                )
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is None or not callable(
                getattr(self_attn, "register_forward_pre_hook", None)
            ):
                raise HookContractError(
                    f"Layer {spec.layer_idx} lacks self_attn.register_forward_pre_hook"
                )
            o_proj = getattr(self_attn, "o_proj", None)
            if o_proj is None or not callable(
                getattr(o_proj, "register_forward_pre_hook", None)
            ):
                raise HookContractError(
                    f"Layer {spec.layer_idx} lacks self_attn.o_proj.register_forward_pre_hook"
                )

            in_f = getattr(o_proj, "in_features", None)
            out_f = getattr(o_proj, "out_features", None)
            if _is_strict_int(in_f) and int(in_f) != spec.expected_pre_oproj_dim:
                raise HookContractError(
                    f"Layer {spec.layer_idx} o_proj.in_features={in_f} != "
                    f"expected pre-o_proj width {spec.expected_pre_oproj_dim}"
                )
            if _is_strict_int(out_f) and int(out_f) != spec.expected_input_dim:
                raise HookContractError(
                    f"Layer {spec.layer_idx} o_proj.out_features={out_f} != "
                    f"expected hidden_size {spec.expected_input_dim}"
                )

            hc = getattr(layer, "attn_hyper_connection", None)
            if hc is not None:
                hc_n = getattr(hc, "hc_count", None)
                hc_h = getattr(hc, "hidden_size", None)
                if _is_strict_int(hc_n) and _is_strict_int(hc_h):
                    if int(hc_n) * int(hc_h) != spec.forbidden_stream_dim:
                        raise HookContractError(
                            f"Layer {spec.layer_idx} attn_hyper_connection width "
                            f"{int(hc_n) * int(hc_h)} != expected {spec.forbidden_stream_dim}"
                        )
            targets.append((spec, self_attn, o_proj))

        # Phase 2: Register with atomic rollback on failure.
        registered: list[Any] = []
        try:
            for spec, self_attn, o_proj in targets:
                h_attn = self_attn.register_forward_pre_hook(
                    self.make_self_attn_pre_hook(spec), with_kwargs=True
                )
                registered.append(h_attn)
                h_oproj = o_proj.register_forward_pre_hook(
                    self.make_o_proj_pre_hook(spec), with_kwargs=True
                )
                registered.append(h_oproj)
        except Exception:
            for handle in registered:
                with contextlib.suppress(Exception):
                    handle.remove()
            raise

        self._hook_handles = registered
        self._hooks_installed = True
        return len(self._hook_handles)

    def remove_hooks(self) -> int:
        """Idempotently remove all registered pre-hooks and clear active context stack."""
        removed = 0
        for handle in self._hook_handles:
            with contextlib.suppress(Exception):
                handle.remove()
            removed += 1
        self._hook_handles.clear()
        self._ctx_stack.clear()
        self._hooks_installed = False
        return removed


MemTHookController = StrataQHookController


def _resolve_decoder_layers(backbone: Any, expected_num_layers: int) -> Any:
    """Locate decoder layers (list/tuple/nn.ModuleList) on Qwen4 causal or multimodal backbones."""
    visited: set[int] = set()
    cur = backbone
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        model_attr = getattr(cur, "model", None)
        candidates = (
            getattr(model_attr, "layers", None),
            getattr(getattr(model_attr, "language_model", None), "layers", None),
            getattr(getattr(cur, "language_model", None), "layers", None),
            getattr(cur, "layers", None),
        )
        for layers in candidates:
            if _is_layer_sequence(layers) and len(layers) >= expected_num_layers:
                return layers
        cur = getattr(cur, "backbone", None)
    raise BackboneAdapterError(
        f"Could not locate decoder layers sequence of length >= {expected_num_layers} on "
        f"backbone of type {type(backbone).__name__}"
    )


def _infer_module_execution_device(module: Any) -> Any:
    hf_hook = getattr(module, "_hf_hook", None)
    if hf_hook is not None:
        exec_dev = getattr(hf_hook, "execution_device", None)
        if exec_dev is not None:
            return exec_dev
    weight = getattr(module, "weight", None)
    if weight is not None:
        dev = getattr(weight, "device", None)
        if dev is not None and getattr(dev, "type", None) != "meta":
            return dev
    params_fn = getattr(module, "parameters", None)
    if callable(params_fn):
        for param in params_fn():
            dev = getattr(param, "device", None)
            if dev is not None and getattr(dev, "type", None) != "meta":
                return dev
    return "cpu"


def _extract_linear_weight_for_init(
    linear_module: Any,
    *,
    expected_rows: tuple[int, ...],
    expected_cols: int,
    name: str,
) -> tuple[Any | None, str]:
    """Extract dense floating-point 2D weight from BF16/FP16/FP32, FP8, NF4, or meta modules."""
    t = require_torch()
    weight = getattr(linear_module, "weight", None)
    if weight is None or not isinstance(weight, t.Tensor):
        return None, "unsupported_quantized_module"

    if weight.device.type == "meta":
        return None, "meta_device"

    # Case 1: bitsandbytes 4-bit Params4bit
    quant_state = getattr(weight, "quant_state", None)
    if quant_state is not None:
        try:
            bnb_f = importlib.import_module("bitsandbytes.functional")
            deq = bnb_f.dequantize_4bit(weight.data, quant_state).detach()
        except Exception:
            return None, "bnb4_dequant_failed"
        if (
            deq.ndim == 2
            and int(deq.shape[0]) in expected_rows
            and int(deq.shape[1]) == expected_cols
        ):
            return deq, "qwen4_attention_bnb4_dequant"
        return None, "bnb4_shape_mismatch"

    # Case 2: FP8 block-wise or per-channel/tensor quantized weight
    if "float8" in str(weight.dtype):
        scale = getattr(linear_module, "weight_scale_inv", None)
        if scale is None:
            scale = getattr(linear_module, "weight_scale", None)
        if scale is None or not isinstance(scale, t.Tensor):
            return None, "fp8_missing_scale"
        if weight.ndim != 2:
            return None, "fp8_invalid_rank"
        m_rows, n_cols = int(weight.shape[0]), int(weight.shape[1])
        if m_rows not in expected_rows or n_cols != expected_cols:
            return None, "fp8_shape_mismatch"
        w_f32 = weight.detach().to(dtype=t.float32)
        s_f32 = scale.detach().to(device=w_f32.device, dtype=t.float32)
        if s_f32.ndim == 2 and tuple(s_f32.shape) != (m_rows, n_cols):
            s_exp = s_f32
            if int(s_exp.shape[0]) not in (1, m_rows):
                br = math.ceil(m_rows / int(s_exp.shape[0]))
                s_exp = s_exp.repeat_interleave(br, dim=0)[:m_rows]
            if int(s_exp.shape[1]) not in (1, n_cols):
                bc = math.ceil(n_cols / int(s_exp.shape[1]))
                s_exp = s_exp.repeat_interleave(bc, dim=1)[:, :n_cols]
            deq = w_f32 * s_exp
        else:
            deq = w_f32 * s_f32
        return deq, "qwen4_attention_fp8_dequant"

    # Case 3: Standard dense floating-point tensor
    if not weight.is_floating_point():
        return None, f"unsupported_dtype_{weight.dtype}"
    if (
        weight.ndim != 2
        or int(weight.shape[0]) not in expected_rows
        or int(weight.shape[1]) != expected_cols
    ):
        return None, f"{name}_shape_mismatch"
    return weight.detach(), "qwen4_attention"


def _coerce_torch_dtype(memory_dtype: Any) -> Any:
    t = require_torch()
    if memory_dtype is None:
        return t.float32
    if isinstance(memory_dtype, t.dtype):
        return memory_dtype
    if isinstance(memory_dtype, str):
        mapping = {
            "bf16": t.bfloat16,
            "bfloat16": t.bfloat16,
            "fp32": t.float32,
            "float32": t.float32,
            "fp16": t.float16,
            "float16": t.float16,
            "fp64": t.float64,
            "float64": t.float64,
        }
        key = memory_dtype.strip().lower()
        if key in mapping:
            return mapping[key]
    raise BackboneAdapterError(f"Unsupported memory_dtype specifier: {memory_dtype!r}")


def _slice_position_ids(position_ids: Any, start: int, end: int) -> Any:
    if position_ids is None:
        return None
    if getattr(position_ids, "ndim", 2) == 3:
        return position_ids[:, :, start:end]
    return position_ids[:, start:end]


class StrataQQwen4MoeForCausalLM:
    """Frozen Qwen4-35B-A3B backbone wrapped with parallel Qwen4MemoryBlock QSA hooks."""

    _torch_subclass_cache: dict[tuple[type[Any], type[Any]], type[Any]] = {}

    def __new__(
        cls,
        backbone: Any,
        memt_config: MemTQwen4Config,
        memory_blocks: Mapping[int, Qwen4MemoryBlock],
        *,
        hook_plan: BackboneHookPlan | None = None,
        init_report: Mapping[int, str] | None = None,
        memory_read_enabled: bool = True,
        freeze_backbone_params: bool = True,
    ) -> Any:
        _ = (
            backbone,
            memt_config,
            memory_blocks,
            hook_plan,
            init_report,
            memory_read_enabled,
            freeze_backbone_params,
        )
        t = require_torch()
        nn = t.nn
        if issubclass(cls, nn.Module):
            return nn.Module.__new__(cls)
        cache_key = (cls, nn.Module)
        runtime_cls = StrataQQwen4MoeForCausalLM._torch_subclass_cache.get(cache_key)
        if runtime_cls is None:
            runtime_cls = type(
                cls.__name__,
                (cls, nn.Module),
                {"__module__": cls.__module__},
            )
            StrataQQwen4MoeForCausalLM._torch_subclass_cache[cache_key] = runtime_cls
        return nn.Module.__new__(runtime_cls)

    def __init__(
        self,
        backbone: Any,
        memt_config: MemTQwen4Config,
        memory_blocks: Mapping[int, Qwen4MemoryBlock],
        *,
        hook_plan: BackboneHookPlan | None = None,
        init_report: Mapping[int, str] | None = None,
        memory_read_enabled: bool = True,
        freeze_backbone_params: bool = True,
    ) -> None:
        t = require_torch()
        nn = t.nn
        super().__init__()

        resolved_plan = build_hook_plan(memt_config) if hook_plan is None else hook_plan
        _require_bool(memory_read_enabled, "memory_read_enabled")
        _require_bool(freeze_backbone_params, "freeze_backbone_params")

        self.backbone: Any = backbone
        self.memt_config: MemTQwen4Config = memt_config
        self.hook_plan: BackboneHookPlan = resolved_plan
        self.init_report: dict[int, str] = (
            dict(init_report) if init_report is not None else {}
        )

        # Register memory blocks OUTSIDE self.backbone so freezing self.backbone never touches them.
        self.memory_blocks = nn.ModuleDict(
            {str(k): memory_blocks[k] for k in sorted(memory_blocks)}
        )
        self._memory_blocks_by_int: dict[int, Qwen4MemoryBlock] = {
            int(k): memory_blocks[int(k)] for k in sorted(memory_blocks)
        }
        self._controller = StrataQHookController(
            resolved_plan,
            self._memory_blocks_by_int,
            memory_read_enabled=memory_read_enabled,
        )
        self._input_require_grads_handle: Any = None
        self._orig_ckpt_funcs: dict[int, Any] = {}

        if freeze_backbone_params:
            self.freeze_backbone()
        else:
            for p in self.memory_blocks.parameters():
                p.requires_grad = True

        layers = _resolve_decoder_layers(backbone, memt_config.backbone.num_hidden_layers)
        self._controller.attach_to_layers(layers)

        # Preserve context replay if backbone already has gradient checkpointing active.
        if any(
            bool(getattr(layers[idx], "gradient_checkpointing", False))
            for idx in resolved_plan.memory_layer_indices
        ):
            self._wrap_qsa_checkpoint_funcs()
            self.enable_input_require_grads()

    @classmethod
    def from_backbone_model(
        cls,
        backbone: Any,
        memt_config: MemTQwen4Config,
        *,
        init_from_backbone: bool = True,
        strict_init: bool = False,
        init_seed: int = 42,
        memory_dtype: Any = None,
        memory_device: Any = None,
        memory_read_enabled: bool = True,
        freeze_backbone: bool = True,
    ) -> MemTQwen4MoeForCausalLM:
        """Wrap an existing Qwen4MoeForCausalLM backbone with parallel Qwen4MemoryBlock hooks."""
        from strataq.memory.block import Qwen4MemoryBlock as _MemBlock

        require_torch()
        _require_bool(init_from_backbone, "init_from_backbone")
        _require_bool(strict_init, "strict_init")
        _require_bool(memory_read_enabled, "memory_read_enabled")
        _require_bool(freeze_backbone, "freeze_backbone")

        hook_plan = build_hook_plan(memt_config)

        # Unwrap cleanly if caller passed an already-wrapped MemTQwen4MoeForCausalLM
        # (prevents duplicate hooks and duplicate Qwen4MemoryBlock modules).
        unwrap_seen: set[int] = set()
        while isinstance(backbone, MemTQwen4MoeForCausalLM) and id(backbone) not in unwrap_seen:
            unwrap_seen.add(id(backbone))
            if freeze_backbone:
                for param in backbone.parameters():
                    param.requires_grad = False
            backbone.remove_hooks()
            backbone = backbone.backbone

        bb_cfg = getattr(backbone, "config", None)
        if bb_cfg is not None:
            for cfg_obj in (bb_cfg, getattr(bb_cfg, "text_config", None)):
                if cfg_obj is None:
                    continue
                bb_attn = getattr(cfg_obj, "_attn_implementation", None) or getattr(
                    cfg_obj, "attn_implementation", None
                )
                if isinstance(bb_attn, str) and bb_attn:
                    validate_attn_implementation(bb_attn)

        if strict_init:
            if getattr(backbone, "visual", None) is not None or getattr(
                getattr(backbone, "model", None), "visual", None
            ) is not None:
                raise BackboneAdapterError(
                    "Backbone still contains active 'visual' module under strict_init=True; "
                    "load text-only Qwen4MoeForCausalLM"
                )
            if getattr(backbone, "mtp", None) is not None:
                raise BackboneAdapterError(
                    "Backbone still contains active 'mtp' module under strict_init=True"
                )

        layers = _resolve_decoder_layers(backbone, memt_config.backbone.num_hidden_layers)
        target_dtype = _coerce_torch_dtype(memory_dtype)

        blocks: dict[int, Any] = {}
        init_report: dict[int, str] = {}
        w = memt_config.memt.num_heads * memt_config.memt.head_dim
        kv_rows = memt_config.backbone.num_key_value_heads * memt_config.backbone.head_dim
        hidden = memt_config.backbone.hidden_size

        for spec in hook_plan.specs:
            layer = layers[spec.layer_idx]
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is None:
                raise HookContractError(
                    f"QSA layer {spec.layer_idx} does not expose 'self_attn'"
                )
            o_proj = getattr(self_attn, "o_proj", None)
            layer_dev = (
                memory_device
                if memory_device is not None
                else _infer_module_execution_device(o_proj if o_proj is not None else self_attn)
            )
            block = _MemBlock.from_config(memt_config, init_seed=init_seed + spec.layer_idx)
            block = block.to(device=layer_dev, dtype=target_dtype)

            if init_from_backbone:
                q_mod = getattr(self_attn, "q_proj", None)
                k_mod = getattr(self_attn, "k_proj", None)
                v_mod = getattr(self_attn, "v_proj", None)

                q_w, q_src = _extract_linear_weight_for_init(
                    q_mod, expected_rows=(2 * w, w), expected_cols=hidden, name="q_proj"
                )
                k_w, k_src = _extract_linear_weight_for_init(
                    k_mod, expected_rows=(kv_rows, w), expected_cols=hidden, name="k_proj"
                )
                v_w, v_src = _extract_linear_weight_for_init(
                    v_mod, expected_rows=(kv_rows, w), expected_cols=hidden, name="v_proj"
                )

                if q_w is not None and k_w is not None and v_w is not None:
                    block.init_from_qwen4_attention(
                        q_w, k_w, v_w, seed=init_seed + spec.layer_idx
                    )
                    sources = {q_src, k_src, v_src}
                    init_report[spec.layer_idx] = (
                        q_src if len(sources) == 1 else ",".join(sorted(sources))
                    )
                else:
                    reasons = [
                        f"{tag}:{src}"
                        for tag, ten, src in (
                            ("q_proj", q_w, q_src),
                            ("k_proj", k_w, k_src),
                            ("v_proj", v_w, v_src),
                        )
                        if ten is None
                    ]
                    reason_str = ";".join(reasons)
                    if strict_init:
                        raise BackboneAdapterError(
                            f"Strict Appendix B init failed on layer {spec.layer_idx}: {reason_str}"
                        )
                    block.reset_parameters(seed=init_seed + spec.layer_idx)
                    init_report[spec.layer_idx] = f"fallback_{reason_str}"
            else:
                init_report[spec.layer_idx] = "random_reset"

            blocks[spec.layer_idx] = block

        return cls(
            backbone=backbone,
            memt_config=memt_config,
            memory_blocks=blocks,
            hook_plan=hook_plan,
            init_report=init_report,
            memory_read_enabled=memory_read_enabled,
            freeze_backbone_params=freeze_backbone,
        )

    @classmethod
    def from_pretrained_qwen4(
        cls,
        model_id_or_path: str | Path,
        memt_config: MemTQwen4Config,
        *,
        attn_implementation: str | None = None,
        device_map: str | dict[str, Any] | None = "auto",
        init_from_backbone: bool = True,
        strict_init: bool = False,
        init_seed: int = 42,
        memory_dtype: Any = None,
        memory_device: Any = None,
        trust_remote_code: bool = False,
        adapter_path: str | Path | None = None,
        local_files_only: bool = False,
        **from_pretrained_kwargs: Any,
    ) -> MemTQwen4MoeForCausalLM:
        """Load frozen Qwen/Qwen4-35B-A3B (BF16/FP8/4-bit) with CPU PLE offload & attach MemT."""
        plan = build_pretrained_load_plan(
            model_id_or_path,
            memt_config,
            attn_implementation=attn_implementation,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )

        if "attn_implementation" in from_pretrained_kwargs:
            kw_attn = validate_attn_implementation(from_pretrained_kwargs["attn_implementation"])
            if kw_attn != plan.attn_implementation:
                raise ConfigValidationError(
                    f"Conflicting attn_implementation in kwargs ({kw_attn!r}) vs plan "
                    f"({plan.attn_implementation!r})"
                )

        t = require_torch()
        transformers = require_transformers(MIN_TRANSFORMERS_VERSION)
        qwen4_cls = transformers.Qwen4MoeForCausalLM

        # Guarantee PLE N-gram table stays off GPU in HF device placement.
        if plan.ple_no_placement_params:
            existing_no_place = list(getattr(qwen4_cls, "_no_placement_params", []) or [])
            for suffix in plan.ple_no_placement_params:
                if suffix not in existing_no_place:
                    existing_no_place.append(suffix)
            qwen4_cls._no_placement_params = existing_no_place

        load_kwargs: dict[str, Any] = dict(from_pretrained_kwargs)
        load_kwargs["attn_implementation"] = plan.attn_implementation
        load_kwargs["trust_remote_code"] = plan.trust_remote_code
        load_kwargs["local_files_only"] = plan.local_files_only
        if plan.device_map is not None:
            load_kwargs["device_map"] = plan.device_map

        if "dtype" not in load_kwargs and "torch_dtype" not in load_kwargs:
            sig = inspect.signature(qwen4_cls.from_pretrained)
            if "dtype" in sig.parameters:
                load_kwargs["dtype"] = t.bfloat16
            else:
                load_kwargs["torch_dtype"] = t.bfloat16

        if plan.use_bitsandbytes_nf4:
            if not has_bitsandbytes():
                raise ImportError(
                    "bitsandbytes >= 0.45 is required for backbone_precision='int4'. "
                    "Install optional dependencies with: pip install 'strataq[colab]'"
                )
            bnb_cfg = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=t.bfloat16,
                llm_int8_skip_modules=list(DEFAULT_BNB_4BIT_SKIP_MODULES),
            )
            load_kwargs["quantization_config"] = bnb_cfg

        backbone = _load_backbone_maybe_sharded_ple(
            qwen4_cls=qwen4_cls,
            transformers=transformers,
            model_id_or_path=plan.model_id_or_path,
            memt_config=memt_config,
            plan=plan,
            load_kwargs=load_kwargs,
        )

        wrapper = cls.from_backbone_model(
            backbone=backbone,
            memt_config=memt_config,
            init_from_backbone=(init_from_backbone and adapter_path is None),
            strict_init=strict_init,
            init_seed=init_seed,
            memory_dtype=memory_dtype,
            memory_device=memory_device,
            freeze_backbone=True,
        )
        if adapter_path is not None:
            wrapper.load_memt_adapter(adapter_path)
        return wrapper

    # ------------------------------------------------------------------
    # Freezing, gradient flow & gradient checkpointing preservation
    # ------------------------------------------------------------------
    def freeze_backbone(self) -> dict[str, int]:
        """Freeze every backbone parameter while keeping all Qwen4MemoryBlock params trainable."""
        frozen_params = 0
        for param in self.backbone.parameters():
            param.requires_grad = False
            frozen_params += int(param.numel())
        trainable_params = 0
        for param in self.memory_blocks.parameters():
            param.requires_grad = True
            trainable_params += int(param.numel())
        return {"frozen_params": frozen_params, "trainable_params": trainable_params}

    def assert_backbone_frozen(self) -> None:
        """Raise BackboneAdapterError if any backbone param is trainable or memory param frozen."""
        bad_bb = [n for n, p in self.backbone.named_parameters() if p.requires_grad]
        if bad_bb:
            raise BackboneAdapterError(
                f"Backbone parameters unexpectedly require grad: {bad_bb[:5]}"
            )
        bad_mem = [n for n, p in self.memory_blocks.named_parameters() if not p.requires_grad]
        if bad_mem:
            raise BackboneAdapterError(
                f"Memory block parameters unexpectedly frozen: {bad_mem[:5]}"
            )

    def enable_input_require_grads(self) -> None:
        """Register a grad-guarded input embedding hook so frozen-backbone checkpointing preserves grads."""
        t = require_torch()
        if self._input_require_grads_handle is not None:
            return
        embed_mod: Any = None
        get_emb = getattr(self.backbone, "get_input_embeddings", None)
        if callable(get_emb):
            embed_mod = get_emb()
        if embed_mod is None:
            embed_mod = getattr(getattr(self.backbone, "model", None), "embed_tokens", None)
        if embed_mod is None:
            embed_mod = getattr(
                getattr(getattr(self.backbone, "model", None), "language_model", None),
                "embed_tokens",
                None,
            )
        if embed_mod is None:
            embed_mod = getattr(getattr(self.backbone, "language_model", None), "embed_tokens", None)
        if embed_mod is None or not callable(getattr(embed_mod, "register_forward_hook", None)):
            raise BackboneAdapterError(
                "Could not locate input embedding module to enable input_require_grads"
            )

        def _make_inputs_require_grad(_module: Any, _inputs: Any, output: Any) -> Any:
            if t.is_grad_enabled() and isinstance(output, t.Tensor) and not output.requires_grad:
                output.requires_grad_(True)
            return output

        self._input_require_grads_handle = embed_mod.register_forward_hook(
            _make_inputs_require_grad
        )

    def disable_input_require_grads(self) -> None:
        """Remove input-require-grads hook if installed (idempotent)."""
        if self._input_require_grads_handle is not None:
            with contextlib.suppress(Exception):
                self._input_require_grads_handle.remove()
            self._input_require_grads_handle = None

    def _wrap_qsa_checkpoint_funcs(self) -> None:
        layers = _resolve_decoder_layers(
            self.backbone, self.memt_config.backbone.num_hidden_layers
        )
        controller = self._controller
        for layer_idx in self.hook_plan.memory_layer_indices:
            if layer_idx in self._orig_ckpt_funcs:
                continue
            layer = layers[layer_idx]
            orig_ckpt = getattr(layer, "_gradient_checkpointing_func", None)
            if not callable(orig_ckpt):
                continue
            self._orig_ckpt_funcs[layer_idx] = orig_ckpt

            def _make_wrapper(orig_fn: Any) -> Callable[..., Any]:
                def _wrapped_ckpt(func: Any, *args: Any, **kwargs: Any) -> Any:
                    captured_ctx = controller.current_context()
                    if captured_ctx is None:
                        return orig_fn(func, *args, **kwargs)
                    snap_mode = captured_ctx.mode
                    snap_read = captured_ctx.memory_read_enabled
                    snap_states = captured_ctx.read_states

                    def _replayed(*inner_args: Any, **inner_kwargs: Any) -> Any:
                        if controller.current_context() is captured_ctx:
                            return func(*inner_args, **inner_kwargs)
                        replay_ctx = _ForwardRuntimeContext(
                            mode=snap_mode,
                            memory_read_enabled=snap_read,
                            read_states=snap_states,
                            captured_hidden={},
                            commit_hidden={},
                            capture_for_commit=False,
                        )
                        with controller.push_context(replay_ctx):
                            return func(*inner_args, **inner_kwargs)

                    return orig_fn(_replayed, *args, **kwargs)

                return _wrapped_ckpt

            layer._gradient_checkpointing_func = _make_wrapper(orig_ckpt)

    def _restore_qsa_checkpoint_funcs(self) -> None:
        if not self._orig_ckpt_funcs:
            return
        layers = _resolve_decoder_layers(
            self.backbone, self.memt_config.backbone.num_hidden_layers
        )
        for layer_idx, orig_fn in self._orig_ckpt_funcs.items():
            layers[layer_idx]._gradient_checkpointing_func = orig_fn
        self._orig_ckpt_funcs.clear()

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Enable gradient checkpointing on backbone while preserving QSA MemT hook replay."""
        self._restore_qsa_checkpoint_funcs()
        ckpt_kwargs = {"use_reentrant": False}
        if gradient_checkpointing_kwargs is not None:
            ckpt_kwargs.update(gradient_checkpointing_kwargs)
        enable_fn = getattr(self.backbone, "gradient_checkpointing_enable", None)
        if callable(enable_fn):
            enable_fn(gradient_checkpointing_kwargs=ckpt_kwargs)
        self.enable_input_require_grads()
        self._wrap_qsa_checkpoint_funcs()

    def gradient_checkpointing_disable(self) -> None:
        """Disable gradient checkpointing and restore original QSA checkpointing functions."""
        self._restore_qsa_checkpoint_funcs()
        disable_fn = getattr(self.backbone, "gradient_checkpointing_disable", None)
        if callable(disable_fn):
            disable_fn()
        self.disable_input_require_grads()

    # ------------------------------------------------------------------
    # Runtime state coercion, forward, commit, generate & adapter I/O
    # ------------------------------------------------------------------
    def set_memory_read(self, enabled: bool) -> None:
        self._controller.set_memory_read(enabled)

    def get_memory_read(self) -> bool:
        return self._controller.memory_read_enabled

    def _coerce_memory_states(
        self,
        memory_states: Mapping[int, Tensor] | SessionMemoryState | None,
    ) -> dict[int, Tensor] | None:
        if memory_states is None:
            return None
        allowed = set(self.hook_plan.memory_layer_indices)
        if isinstance(memory_states, SessionMemoryState):
            state_dict = memory_states.to_torch_dict()
            invalid_layers = [k for k in state_dict if k not in allowed]
            if invalid_layers:
                raise BackboneAdapterError(
                    f"SessionMemoryState contains invalid layer indices {invalid_layers}; "
                    f"allowed memory layers: {sorted(allowed)}"
                )
            return state_dict
        if not isinstance(memory_states, Mapping):
            raise BackboneAdapterError(
                "memory_states must be None, SessionMemoryState, or Mapping[int, Tensor], "
                f"got {type(memory_states).__name__}"
            )
        out: dict[int, Tensor] = {}
        for k, val in memory_states.items():
            if not _is_strict_int(k) or int(k) not in allowed:
                raise BackboneAdapterError(
                    f"Invalid memory_states layer key {k!r}; allowed memory layers: "
                    f"{sorted(allowed)}"
                )
            out[int(k)] = val
        return out

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        cache: Any = None,
        past_key_values: Any = None,
        inputs_embeds: Tensor | None = None,
        labels: Tensor | None = None,
        use_cache: bool | None = None,
        ple_input_ids: Tensor | None = None,
        memory_states: Mapping[int, Tensor] | SessionMemoryState | None = None,
        memory_read: bool | None = None,
        logits_to_keep: int | Tensor = 0,
        **kwargs: Any,
    ) -> Any:
        """Differentiable forward pass injecting parallel MemT memory readouts pre-o_proj."""
        if cache is not None and past_key_values is not None:
            raise BackboneAdapterError(
                "Provide at most one of 'cache' or deprecated 'past_key_values', not both"
            )
        resolved_cache = cache if cache is not None else past_key_values

        if input_ids is not None:
            ids_shape = getattr(input_ids, "shape", None)
            if ids_shape is not None:
                if len(ids_shape) != 2:
                    raise BackboneAdapterError(
                        f"input_ids must be 2D (B, T), got shape {tuple(ids_shape)}"
                    )
                if int(ids_shape[0]) < 1 or int(ids_shape[1]) < 1:
                    raise BackboneAdapterError(
                        f"input_ids must have batch_size >= 1 and seq_len >= 1, "
                        f"got shape {tuple(ids_shape)}"
                    )

        if (
            (inputs_embeds is not None and ple_input_ids is None and self.memt_config.backbone.ple_layer_ids)
            or (ple_input_ids is not None and (input_ids is not None or inputs_embeds is not None))
        ):
            try:
                prepare_ple_forward_kwargs(
                    self.memt_config,
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    ple_input_ids=ple_input_ids,
                    attention_mask=attention_mask,
                    mask_padded_with_eos=False,
                    validate_token_range=False,
                )
            except PLEOffloadError as exc:
                raise BackboneAdapterError(str(exc)) from exc

        eff_read = (
            self.get_memory_read()
            if memory_read is None
            else _require_bool(memory_read, "memory_read")
        )
        coerced_states = self._coerce_memory_states(memory_states)

        bb_kwargs: dict[str, Any] = dict(kwargs)
        if input_ids is not None:
            bb_kwargs["input_ids"] = input_ids
        if inputs_embeds is not None:
            bb_kwargs["inputs_embeds"] = inputs_embeds
        if attention_mask is not None:
            bb_kwargs["attention_mask"] = attention_mask
        if position_ids is not None:
            bb_kwargs["position_ids"] = position_ids
        if labels is not None:
            bb_kwargs["labels"] = labels
        if use_cache is not None:
            bb_kwargs["use_cache"] = use_cache
        if ple_input_ids is not None:
            bb_kwargs["ple_input_ids"] = ple_input_ids
        if resolved_cache is not None:
            bb_sig = inspect.signature(self.backbone.forward)
            if "cache" in bb_sig.parameters:
                bb_kwargs["cache"] = resolved_cache
            else:
                bb_kwargs["past_key_values"] = resolved_cache
        is_default_zero = _is_strict_int(logits_to_keep) and int(logits_to_keep) == 0
        if not is_default_zero:
            bb_kwargs["logits_to_keep"] = logits_to_keep

        ctx = _ForwardRuntimeContext(
            mode="read",
            memory_read_enabled=eff_read,
            read_states=coerced_states,
        )
        with self._controller.push_context(ctx):
            out = self.backbone(**bb_kwargs)
        if (
            isinstance(out, dict)
            and "cache" in out
            and out["cache"] is not None
            and "past_key_values" not in out
        ):
            if isinstance(out, OrderedDict):
                OrderedDict.__setitem__(out, "past_key_values", out["cache"])
            else:
                dict.__setitem__(out, "past_key_values", out["cache"])
        return out

    def commit_memory_states(
        self,
        input_ids: Tensor | None = None,
        states: Mapping[int, Tensor] | SessionMemoryState | None = None,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        ple_input_ids: Tensor | None = None,
        read_during_commit: bool | None = None,
        chunk_tokens: int | None = None,
        window_steps: int | None = None,
        use_checkpoint: bool | None = None,
        reset_cache_per_chunk: bool = True,
        **backbone_kwargs: Any,
    ) -> dict[int, Tensor]:
        """Chunked history commit into Stable GDN-2 memory states with per-chunk cache isolation."""
        t = require_torch()
        _require_bool(reset_cache_per_chunk, "reset_cache_per_chunk")

        try:
            ple_checked = prepare_ple_forward_kwargs(
                self.memt_config,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                ple_input_ids=ple_input_ids,
                attention_mask=attention_mask,
                mask_padded_with_eos=True,
                validate_token_range=False,
            )
        except PLEOffloadError as exc:
            raise BackboneAdapterError(str(exc)) from exc

        eff_chunk_tokens = (
            self.memt_config.memt.chunk_tokens if chunk_tokens is None else chunk_tokens
        )
        eff_window_steps = (
            self.memt_config.memt.window_steps if window_steps is None else window_steps
        )
        if not _is_strict_int(eff_chunk_tokens) or eff_chunk_tokens < 1:
            raise BackboneAdapterError(
                f"chunk_tokens must be an integer >= 1, got {eff_chunk_tokens!r}"
            )
        if not _is_strict_int(eff_window_steps) or eff_window_steps < 1:
            raise BackboneAdapterError(
                f"window_steps must be an integer >= 1, got {eff_window_steps!r}"
            )

        eff_read = (
            self.get_memory_read()
            if read_during_commit is None
            else _require_bool(read_during_commit, "read_during_commit")
        )

        cur_states: dict[int, Tensor] = (
            {} if states is None else dict(self._coerce_memory_states(states) or {})
        )

        primary = input_ids if input_ids is not None else inputs_embeds
        assert primary is not None
        bsz = int(primary.shape[0])
        seq_len = int(primary.shape[1])

        if seq_len == 0:
            out_zero: dict[int, Tensor] = {}
            for layer_idx in self.hook_plan.memory_layer_indices:
                blk = self._memory_blocks_by_int[layer_idx]
                if layer_idx in cur_states and cur_states[layer_idx] is not None:
                    cur_v = cur_states[layer_idx]
                    out_zero[layer_idx] = (
                        cur_v.detach() if hasattr(cur_v, "fast_state") else cur_v.to(dtype=t.float32).clone()
                    )
                else:
                    out_zero[layer_idx] = blk.allocate_empty_state(
                        batch_size=bsz, dtype=t.float32
                    )
            return out_zero

        resolved_ple_ids = ple_checked.get("ple_input_ids")
        runner = getattr(getattr(self.backbone, "model", None), "language_model", None)
        if runner is None or not callable(runner):
            runner = getattr(self.backbone, "language_model", None)
        if runner is None or not callable(runner):
            runner = getattr(self.backbone, "model", None)
        if runner is None or not callable(runner):
            runner = self.backbone
        runner_sig = inspect.signature(runner.forward)
        runner_has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in runner_sig.parameters.values()
        )
        layers = _resolve_decoder_layers(
            self.backbone, self.memt_config.backbone.num_hidden_layers
        )

        for start in range(0, seq_len, eff_chunk_tokens):
            end = min(start + eff_chunk_tokens, seq_len)
            chunk_ids = input_ids[:, start:end] if input_ids is not None else None
            chunk_embeds = inputs_embeds[:, start:end, :] if inputs_embeds is not None else None
            chunk_mask = attention_mask[:, start:end] if attention_mask is not None else None
            chunk_pos = _slice_position_ids(position_ids, start, end)
            chunk_ple = resolved_ple_ids[:, start:end] if resolved_ple_ids is not None else None

            needs_backbone_grad = t.is_grad_enabled() and (
                (chunk_embeds is not None and bool(chunk_embeds.requires_grad))
                or (eff_read and bool(cur_states))
            )

            call_kwargs: dict[str, Any] = dict(backbone_kwargs)
            if chunk_ids is not None:
                call_kwargs["input_ids"] = chunk_ids
            if chunk_embeds is not None:
                call_kwargs["inputs_embeds"] = chunk_embeds
            if chunk_mask is not None:
                call_kwargs["attention_mask"] = chunk_mask
            if chunk_pos is not None:
                call_kwargs["position_ids"] = chunk_pos
            if chunk_ple is not None and (
                "ple_input_ids" in runner_sig.parameters
                or (chunk_embeds is not None and runner_has_var_kw)
            ):
                call_kwargs["ple_input_ids"] = chunk_ple
            if reset_cache_per_chunk:
                if "use_cache" in runner_sig.parameters:
                    call_kwargs["use_cache"] = False
                if "cache" in runner_sig.parameters:
                    call_kwargs["cache"] = None
                elif "past_key_values" in runner_sig.parameters:
                    call_kwargs["past_key_values"] = None

            ctx = _ForwardRuntimeContext(
                mode="commit",
                memory_read_enabled=eff_read,
                read_states=cur_states if (eff_read and cur_states) else None,
                capture_for_commit=True,
            )

            saved_ckpt_flags: dict[int, bool] = {}
            captured: dict[int, Tensor] = {}
            with self._controller.push_context(ctx):
                if needs_backbone_grad:
                    try:
                        for layer_idx in self.hook_plan.memory_layer_indices:
                            layer = layers[layer_idx]
                            if hasattr(layer, "gradient_checkpointing"):
                                saved_ckpt_flags[layer_idx] = bool(layer.gradient_checkpointing)
                                layer.gradient_checkpointing = False
                        runner(**call_kwargs)
                    finally:
                        for layer_idx, prev_flag in saved_ckpt_flags.items():
                            layers[layer_idx].gradient_checkpointing = prev_flag
                else:
                    with t.no_grad():
                        runner(**call_kwargs)
                captured = dict(ctx.commit_hidden)

            missing = [
                idx for idx in self.hook_plan.memory_layer_indices if idx not in captured
            ]
            if missing:
                raise HookContractError(
                    f"commit_memory_states failed to capture hidden states for QSA layers {missing}"
                )

            next_states: dict[int, Tensor] = {}
            for layer_idx in self.hook_plan.memory_layer_indices:
                blk = self._memory_blocks_by_int[layer_idx]
                h_layer = _align_tensor_device(captured[layer_idx], _infer_block_device(blk))
                next_states[layer_idx] = blk.forward_commit(
                    h_layer,
                    cur_states.get(layer_idx),
                    window_steps=eff_window_steps,
                    chunk_tokens=eff_chunk_tokens,
                    use_checkpoint=use_checkpoint,
                )
            cur_states = next_states

        return cur_states

    def generate(
        self,
        *args: Any,
        memory_states: Mapping[int, Tensor] | SessionMemoryState | None = None,
        memory_read: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Delegate autoregressive generation to backbone while injecting MemT readouts."""
        eff_read = (
            self.get_memory_read()
            if memory_read is None
            else _require_bool(memory_read, "memory_read")
        )
        coerced_states = self._coerce_memory_states(memory_states)
        ctx = _ForwardRuntimeContext(
            mode="read",
            memory_read_enabled=eff_read,
            read_states=coerced_states,
        )
        with self._controller.push_context(ctx):
            return self.backbone.generate(*args, **kwargs)

    def allocate_memory_states(
        self,
        batch_size: int = 1,
        device: Any = None,
        dtype: Any = None,
    ) -> dict[int, Tensor]:
        return {
            idx: self._memory_blocks_by_int[idx].allocate_empty_state(
                batch_size=batch_size, device=device, dtype=dtype
            )
            for idx in self.hook_plan.memory_layer_indices
        }

    def memory_parameter_groups(self, weight_decay: float = 0.01) -> list[dict[str, Any]]:
        from strataq.memory.block import collect_memory_parameter_groups

        return collect_memory_parameter_groups(
            self._memory_blocks_by_int, weight_decay=weight_decay
        )

    def trainable_param_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if not p.requires_grad)

    def save_strataq_adapter(
        self,
        path: str | Path,
        dtype: Any = None,
        *,
        use_pure_python: bool = False,
    ) -> dict[str, Any]:
        from strataq.memory.block import save_strataq_adapter

        return save_strataq_adapter(
            self._memory_blocks_by_int,
            self.memt_config,
            path,
            dtype=dtype,
            use_pure_python=use_pure_python,
        )

    save_memt_adapter = save_strataq_adapter

    def load_strataq_adapter(
        self,
        path: str | Path,
        strict: bool = True,
        map_location: str | Any = "cpu",
        *,
        use_pure_python: bool = False,
    ) -> dict[str, Any]:
        from strataq.memory.block import load_strataq_adapter

        return load_strataq_adapter(
            self._memory_blocks_by_int,
            path,
            strict=strict,
            map_location=map_location,
            use_pure_python=use_pure_python,
        )

    load_memt_adapter = load_strataq_adapter

    def remove_hooks(self) -> int:
        """Restore checkpoint wrappers, remove input-grad hook, and uninstall all MemT hooks."""
        self._restore_qsa_checkpoint_funcs()
        extra = 1 if self._input_require_grads_handle is not None else 0
        self.disable_input_require_grads()
        return self._controller.remove_hooks() + extra

    def reattach_hooks(self) -> int:
        """Re-attach MemT self_attn + o_proj pre-hooks after a prior remove_hooks() call."""
        layers = _resolve_decoder_layers(
            self.backbone, self.memt_config.backbone.num_hidden_layers
        )
        attached = self._controller.attach_to_layers(layers)
        if getattr(self.backbone, "is_gradient_checkpointing", False):
            self.enable_input_require_grads()
            self._wrap_qsa_checkpoint_funcs()
        return attached


def _load_backbone_maybe_sharded_ple(
    *,
    qwen4_cls: Any,
    transformers: Any,
    model_id_or_path: str,
    memt_config: MemTQwen4Config,
    plan: PretrainedLoadPlan,
    load_kwargs: dict[str, Any],
) -> Any:
    """Load Qwen4MoeForCausalLM, using O(1)-RAM sharded PLE streaming when local BF16 shards exist."""
    model_dir = Path(model_id_or_path)
    index_path = model_dir / "model.safetensors.index.json"
    config_path = model_dir / "config.json"

    if (
        plan.sharded_ple_loader
        and has_accelerate()
        and memt_config.backbone_precision == "bf16"
        and not plan.use_bitsandbytes_nf4
        and memt_config.ple_device in ("cpu", "auto")
        and memt_config.backbone.ple_layer_ids
        and model_dir.is_dir()
        and index_path.is_file()
        and config_path.is_file()
    ):
        weight_map = load_ple_index_map(index_path)
        has_sharded_ple = any(PLE_SHARD_KEY_RE.fullmatch(k) is not None for k in weight_map)
        if has_sharded_ple:
            ple_plan = plan_sharded_ple_load(
                memt_config,
                shard_index_map=weight_map,
                checkpoint_dir=model_dir,
            )
            all_shards_exist = all(Path(s.file_path).is_file() for s in ple_plan.shards)
            if all_shards_exist:
                return _stream_load_local_qwen4_checkpoint(
                    qwen4_cls=qwen4_cls,
                    transformers=transformers,
                    model_dir=model_dir,
                    weight_map=weight_map,
                    memt_config=memt_config,
                    plan=plan,
                    ple_plan=ple_plan,
                )

    return qwen4_cls.from_pretrained(model_id_or_path, **load_kwargs)


def _resolve_target_device_for_key(
    key: str,
    device_map: Mapping[str, str | int],
    default_device: str | int,
) -> str | int:
    if key in device_map:
        return device_map[key]
    parts = key.split(".")
    for end in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:end])
        if prefix in device_map:
            return device_map[prefix]
    return default_device


def _stream_load_local_qwen4_checkpoint(
    *,
    qwen4_cls: Any,
    transformers: Any,
    model_dir: Path,
    weight_map: Mapping[str, str],
    memt_config: MemTQwen4Config,
    plan: PretrainedLoadPlan,
    ple_plan: Any,
) -> Any:
    """Instantiate Qwen4MoeForCausalLM and stream PLE shards without 82 GB BF16 concat spike."""
    import json

    from strataq.backbone.ple_offload import _resolve_shard_file_path

    t = require_torch()
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    norm_cfg = normalize_text_only_hf_config_dict(raw_cfg)
    norm_cfg["attn_implementation"] = plan.attn_implementation
    hf_cfg = transformers.Qwen4MoeTextConfig(**norm_cfg)
    hf_cfg._attn_implementation = plan.attn_implementation

    # Determine primary execution device for non-PLE modules.
    if isinstance(plan.device_map, dict):
        non_ple_devs = [
            v for k, v in plan.device_map.items() if PLE_NGRAM_PARAM_SUFFIX not in k
        ]
        primary_device: str | int = non_ple_devs[0] if non_ple_devs else (
            "cuda:0" if t.cuda.is_available() else "cpu"
        )
    elif isinstance(plan.device_map, str) and plan.device_map not in ("auto", "balanced"):
        primary_device = plan.device_map
    else:
        primary_device = "cuda:0" if t.cuda.is_available() else "cpu"

    resolved_device_map = (
        dict(plan.device_map)
        if isinstance(plan.device_map, dict)
        else build_ple_device_map(
            memt_config,
            primary_device=primary_device,
            ple_device="cpu",
            allow_gpu_ple=False,
        )
    )

    accelerate = importlib.import_module("accelerate")
    with accelerate.init_empty_weights():
        backbone = qwen4_cls(hf_cfg)

    # Group non-PLE, non-ignored weight keys by safetensors file and validate paths.
    by_file: dict[str, list[str]] = {}
    for key, rel_file in weight_map.items():
        if is_ignored_text_only_key(key) or PLE_SHARD_KEY_RE.fullmatch(key) is not None:
            continue
        safe_shard_path = _resolve_shard_file_path(rel_file, model_dir)
        by_file.setdefault(safe_shard_path, []).append(key)

    from strataq.snapshot import read_safetensors_file, safetensor_record_to_torch

    param_map = dict(backbone.named_parameters())
    buffer_map = dict(backbone.named_buffers())
    has_st = importlib.util.find_spec("safetensors") is not None

    def _assign_if_known(key: str, tensor: Any) -> None:
        target_key = (
            key.removeprefix("model.language_model.")
            if key.startswith("model.language_model.")
            else key
        )
        if target_key in param_map or f"model.{target_key}" in param_map:
            resolved_key = target_key if target_key in param_map else f"model.{target_key}"
            dev = _resolve_target_device_for_key(resolved_key, resolved_device_map, primary_device)
            _assign_module_tensor(backbone, resolved_key, tensor.to(device=dev), is_param=True)
        elif target_key in buffer_map or f"model.{target_key}" in buffer_map:
            resolved_key = target_key if target_key in buffer_map else f"model.{target_key}"
            dev = _resolve_target_device_for_key(resolved_key, resolved_device_map, primary_device)
            _assign_module_tensor(backbone, resolved_key, tensor.to(device=dev), is_param=False)

    with t.no_grad():
        for safe_shard_path, keys in by_file.items():
            if has_st:
                st_mod = importlib.import_module("safetensors")
                with st_mod.safe_open(safe_shard_path, framework="pt", device="cpu") as fh:
                    for key in keys:
                        _assign_if_known(key, fh.get_tensor(key))
            else:
                records, _ = read_safetensors_file(safe_shard_path)
                for key in keys:
                    if key not in records:
                        continue
                    _assign_if_known(key, safetensor_record_to_torch(records[key], device="cpu"))

        # Stream each PLE table directly into a single CPU tensor without 82 GB concat spike.
        for spec in ple_plan.table_specs:
            ple_tensor = stream_load_ple_shards_into_tensor(
                ple_plan, spec.layer_idx, device="cpu", allow_gpu_ple=False
            )
            _assign_module_tensor(backbone, spec.param_name, ple_tensor, is_param=True)

        # Materialize any remaining non-persistent meta buffers (e.g. rotary_emb.inv_freq).
        for buf_name, buf in list(backbone.named_buffers()):
            if getattr(buf, "is_meta", False):
                dev = _resolve_target_device_for_key(buf_name, resolved_device_map, primary_device)
                _assign_module_tensor(
                    backbone,
                    buf_name,
                    t.zeros(buf.shape, dtype=buf.dtype, device=dev),
                    is_param=False,
                )
        init_weights = getattr(backbone, "_init_weights", None)
        if callable(init_weights):
            for mod in backbone.modules():
                if hasattr(mod, "inv_freq") and hasattr(mod, "rope_init_fn"):
                    inv_freq, _ = mod.rope_init_fn(mod.config, device=primary_device)
                    mod.register_buffer("inv_freq", inv_freq, persistent=False)

    return backbone


def _assign_module_tensor(
    root: Any,
    dotted_name: str,
    tensor: Any,
    *,
    is_param: bool = True,
) -> None:
    t = require_torch()
    parts = dotted_name.split(".")
    parent = root
    for attr in parts[:-1]:
        parent = getattr(parent, attr)
    leaf = parts[-1]
    if is_param:
        setattr(parent, leaf, t.nn.Parameter(tensor, requires_grad=False))
    else:
        parent.register_buffer(leaf, tensor)


_TORCH_AVAILABLE: Final[bool] = _has_torch_no_import()
_HAS_TORCH_HELPER: Final[Callable[[], bool]] = has_torch
MemTQwen4MoeForCausalLM = StrataQQwen4MoeForCausalLM
