"""SGLang >= 1.0.0 Qwen4ExpForConditionalGeneration serving adapter contract.

Uses PEP 562 lazy attribute exports so importing `strataq.sglang_adapter` never eagerly
imports torch, transformers, sglang, numpy, or safetensors.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from strataq.sglang_adapter.qwen4_exp import (
        ALLOWED_SGLANG_ATTENTION_BACKENDS,
        ALLOWED_SGLANG_DTYPES,
        ALLOWED_SGLANG_MODEL_TYPES,
        ALLOWED_SGLANG_PLE_DTYPES,
        ALLOWED_SGLANG_QUANTIZATIONS,
        DISALLOWED_SGLANG_FLAGS,
        MIN_SGLANG_VERSION,
        SGLANG_ARCHITECTURE,
        SKIPPED_WEIGHT_PREFIXES,
        AltStreamSyncGuard,
        ParsedSemVer,
        Qwen4ExpHookHandle,
        Qwen4ExpHookPlan,
        Qwen4ExpLayerHookSpec,
        SGLangAdapterError,
        SGLangConfigError,
        SGLangHookError,
        SGLangQwen4Config,
        SGLangVersionError,
        build_qwen4_exp_hook_plan,
        compute_sglang_snapshot_identity,
        is_memt_adapter_weight,
        is_skipped_sglang_weight,
        is_strataq_adapter_weight,
        map_sglang_weight_key,
        normalize_model_type,
        normalize_sglang_config,
        parse_sglang_version,
        partition_checkpoint_weight_keys,
        register_qwen4_exp_hooks,
        require_sglang,
        slice_memory_readout_for_tp,
        validate_alt_stream_sync,
        validate_model_type,
        validate_quantization,
        validate_sglang_attention_backend,
        validate_sglang_config,
        validate_sglang_dtype,
        validate_sglang_memory_layers,
        validate_sglang_qwen4_config,
        validate_sglang_version,
        verify_sglang_snapshot_identity,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ALLOWED_SGLANG_ATTENTION_BACKENDS": (
        "strataq.sglang_adapter.qwen4_exp",
        "ALLOWED_SGLANG_ATTENTION_BACKENDS",
    ),
    "ALLOWED_SGLANG_DTYPES": ("strataq.sglang_adapter.qwen4_exp", "ALLOWED_SGLANG_DTYPES"),
    "ALLOWED_SGLANG_MODEL_TYPES": (
        "strataq.sglang_adapter.qwen4_exp",
        "ALLOWED_SGLANG_MODEL_TYPES",
    ),
    "ALLOWED_SGLANG_PLE_DTYPES": (
        "strataq.sglang_adapter.qwen4_exp",
        "ALLOWED_SGLANG_PLE_DTYPES",
    ),
    "ALLOWED_SGLANG_QUANTIZATIONS": (
        "strataq.sglang_adapter.qwen4_exp",
        "ALLOWED_SGLANG_QUANTIZATIONS",
    ),
    "DISALLOWED_SGLANG_FLAGS": (
        "strataq.sglang_adapter.qwen4_exp",
        "DISALLOWED_SGLANG_FLAGS",
    ),
    "MIN_SGLANG_VERSION": ("strataq.sglang_adapter.qwen4_exp", "MIN_SGLANG_VERSION"),
    "SGLANG_ARCHITECTURE": ("strataq.sglang_adapter.qwen4_exp", "SGLANG_ARCHITECTURE"),
    "SKIPPED_WEIGHT_PREFIXES": (
        "strataq.sglang_adapter.qwen4_exp",
        "SKIPPED_WEIGHT_PREFIXES",
    ),
    "AltStreamSyncGuard": ("strataq.sglang_adapter.qwen4_exp", "AltStreamSyncGuard"),
    "ParsedSemVer": ("strataq.sglang_adapter.qwen4_exp", "ParsedSemVer"),
    "Qwen4ExpHookHandle": ("strataq.sglang_adapter.qwen4_exp", "Qwen4ExpHookHandle"),
    "Qwen4ExpHookPlan": ("strataq.sglang_adapter.qwen4_exp", "Qwen4ExpHookPlan"),
    "Qwen4ExpLayerHookSpec": ("strataq.sglang_adapter.qwen4_exp", "Qwen4ExpLayerHookSpec"),
    "SGLangAdapterError": ("strataq.sglang_adapter.qwen4_exp", "SGLangAdapterError"),
    "SGLangConfigError": ("strataq.sglang_adapter.qwen4_exp", "SGLangConfigError"),
    "SGLangHookError": ("strataq.sglang_adapter.qwen4_exp", "SGLangHookError"),
    "SGLangQwen4Config": ("strataq.sglang_adapter.qwen4_exp", "SGLangQwen4Config"),
    "SGLangVersionError": ("strataq.sglang_adapter.qwen4_exp", "SGLangVersionError"),
    "build_qwen4_exp_hook_plan": (
        "strataq.sglang_adapter.qwen4_exp",
        "build_qwen4_exp_hook_plan",
    ),
    "compute_sglang_snapshot_identity": (
        "strataq.sglang_adapter.qwen4_exp",
        "compute_sglang_snapshot_identity",
    ),
    "is_memt_adapter_weight": ("strataq.sglang_adapter.qwen4_exp", "is_memt_adapter_weight"),
    "is_skipped_sglang_weight": (
        "strataq.sglang_adapter.qwen4_exp",
        "is_skipped_sglang_weight",
    ),
    "is_strataq_adapter_weight": ("strataq.sglang_adapter.qwen4_exp", "is_strataq_adapter_weight"),
    "map_sglang_weight_key": ("strataq.sglang_adapter.qwen4_exp", "map_sglang_weight_key"),
    "normalize_model_type": ("strataq.sglang_adapter.qwen4_exp", "normalize_model_type"),
    "normalize_sglang_config": (
        "strataq.sglang_adapter.qwen4_exp",
        "normalize_sglang_config",
    ),
    "parse_sglang_version": ("strataq.sglang_adapter.qwen4_exp", "parse_sglang_version"),
    "partition_checkpoint_weight_keys": (
        "strataq.sglang_adapter.qwen4_exp",
        "partition_checkpoint_weight_keys",
    ),
    "register_qwen4_exp_hooks": (
        "strataq.sglang_adapter.qwen4_exp",
        "register_qwen4_exp_hooks",
    ),
    "require_sglang": ("strataq.sglang_adapter.qwen4_exp", "require_sglang"),
    "slice_memory_readout_for_tp": (
        "strataq.sglang_adapter.qwen4_exp",
        "slice_memory_readout_for_tp",
    ),
    "validate_alt_stream_sync": (
        "strataq.sglang_adapter.qwen4_exp",
        "validate_alt_stream_sync",
    ),
    "validate_model_type": ("strataq.sglang_adapter.qwen4_exp", "validate_model_type"),
    "validate_quantization": ("strataq.sglang_adapter.qwen4_exp", "validate_quantization"),
    "validate_sglang_attention_backend": (
        "strataq.sglang_adapter.qwen4_exp",
        "validate_sglang_attention_backend",
    ),
    "validate_sglang_config": ("strataq.sglang_adapter.qwen4_exp", "validate_sglang_config"),
    "validate_sglang_dtype": ("strataq.sglang_adapter.qwen4_exp", "validate_sglang_dtype"),
    "validate_sglang_memory_layers": (
        "strataq.sglang_adapter.qwen4_exp",
        "validate_sglang_memory_layers",
    ),
    "validate_sglang_qwen4_config": (
        "strataq.sglang_adapter.qwen4_exp",
        "validate_sglang_qwen4_config",
    ),
    "validate_sglang_version": (
        "strataq.sglang_adapter.qwen4_exp",
        "validate_sglang_version",
    ),
    "verify_sglang_snapshot_identity": (
        "strataq.sglang_adapter.qwen4_exp",
        "verify_sglang_snapshot_identity",
    ),
}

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


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = importlib.import_module(mod_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
