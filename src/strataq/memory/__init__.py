"""MemT-1.0 parametric memory engine (pure-Python reference math, state pool, PyTorch GDN-2)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from strataq.memory.reference_math import (
    DEFAULT_EPS,
    DEFAULT_SOFTCAP_TAU,
    DEFAULT_WY_TILE_TOKENS,
    compute_decay_bias_init,
    compute_gates,
    finite_difference_gradcheck,
    gradcheck_stable_gdn2_write_read,
    inv_softplus,
    l2norm,
    logsigmoid,
    memory_read_snapshot,
    memory_read_snapshot_backward,
    rms_norm_gated,
    sigmoid,
    silu,
    softcap_silu,
    softplus,
    spectral_norm_bound_check,
    stable_gdn2_chunk_wy,
    stable_gdn2_sequence,
    stable_gdn2_step,
    stable_gdn2_step_backward,
)
from strataq.memory.state import (
    LayerMemoryState,
    MemoryStateError,
    MemoryStatePool,
    PoolCapacityError,
    SessionExistsError,
    SessionMemoryState,
    SessionNotFoundError,
    compute_layer_state_shape,
)

if TYPE_CHECKING:
    from strataq.memory.auto_profile import (
        STRATAQ_MEMORY_PRESETS,
        detect_accelerator_vram_gib,
        detect_host_ram_gib,
        resolve_strataq_memory_profile,
    )
    from strataq.memory.block import (
        ADAPTER_FORMAT,
        ADAPTER_KEY_REGEX,
        ADAPTER_KEY_TEMPLATE,
        ALLOWED_ADAPTER_FORMATS,
        Qwen4MemoryBlock,
        collect_memory_parameter_groups,
        expected_memory_block_param_count,
        format_adapter_key,
        load_memt_adapter,
        load_strataq_adapter,
        parse_adapter_key,
        save_memt_adapter,
        save_strataq_adapter,
    )
    from strataq.memory.gdn2 import (
        DEFAULT_CHUNK_TOKENS,
        WY_TILE_TOKENS,
        MemTRMSNormGated,
        StrataQRMSNormGated,
        compute_gates_torch,
        has_fla_triton,
        has_torch,
        l2norm_torch,
        memory_read_snapshot_torch,
        require_torch,
        softcap_silu_torch,
        stable_gdn2_chunk_wy_torch,
        stable_gdn2_sequence_torch,
        stable_gdn2_step_torch,
        stable_gdn2_windowed_commit,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # auto_profile.py
    "STRATAQ_MEMORY_PRESETS": ("strataq.memory.auto_profile", "STRATAQ_MEMORY_PRESETS"),
    "detect_accelerator_vram_gib": ("strataq.memory.auto_profile", "detect_accelerator_vram_gib"),
    "detect_host_ram_gib": ("strataq.memory.auto_profile", "detect_host_ram_gib"),
    "resolve_strataq_memory_profile": (
        "strataq.memory.auto_profile",
        "resolve_strataq_memory_profile",
    ),
    # gdn2.py
    "DEFAULT_CHUNK_TOKENS": ("strataq.memory.gdn2", "DEFAULT_CHUNK_TOKENS"),
    "WY_TILE_TOKENS": ("strataq.memory.gdn2", "WY_TILE_TOKENS"),
    "MemTRMSNormGated": ("strataq.memory.gdn2", "MemTRMSNormGated"),
    "StrataQRMSNormGated": ("strataq.memory.gdn2", "StrataQRMSNormGated"),
    "compute_gates_torch": ("strataq.memory.gdn2", "compute_gates_torch"),
    "has_fla_triton": ("strataq.memory.gdn2", "has_fla_triton"),
    "has_torch": ("strataq.memory.gdn2", "has_torch"),
    "l2norm_torch": ("strataq.memory.gdn2", "l2norm_torch"),
    "memory_read_snapshot_torch": ("strataq.memory.gdn2", "memory_read_snapshot_torch"),
    "require_torch": ("strataq.memory.gdn2", "require_torch"),
    "softcap_silu_torch": ("strataq.memory.gdn2", "softcap_silu_torch"),
    "stable_gdn2_chunk_wy_torch": ("strataq.memory.gdn2", "stable_gdn2_chunk_wy_torch"),
    "stable_gdn2_sequence_torch": ("strataq.memory.gdn2", "stable_gdn2_sequence_torch"),
    "stable_gdn2_step_torch": ("strataq.memory.gdn2", "stable_gdn2_step_torch"),
    "stable_gdn2_windowed_commit": ("strataq.memory.gdn2", "stable_gdn2_windowed_commit"),
    # block.py
    "ADAPTER_FORMAT": ("strataq.memory.block", "ADAPTER_FORMAT"),
    "ADAPTER_KEY_REGEX": ("strataq.memory.block", "ADAPTER_KEY_REGEX"),
    "ADAPTER_KEY_TEMPLATE": ("strataq.memory.block", "ADAPTER_KEY_TEMPLATE"),
    "ALLOWED_ADAPTER_FORMATS": ("strataq.memory.block", "ALLOWED_ADAPTER_FORMATS"),
    "Qwen4MemoryBlock": ("strataq.memory.block", "Qwen4MemoryBlock"),
    "collect_memory_parameter_groups": (
        "strataq.memory.block",
        "collect_memory_parameter_groups",
    ),
    "expected_memory_block_param_count": (
        "strataq.memory.block",
        "expected_memory_block_param_count",
    ),
    "format_adapter_key": ("strataq.memory.block", "format_adapter_key"),
    "load_memt_adapter": ("strataq.memory.block", "load_memt_adapter"),
    "load_strataq_adapter": ("strataq.memory.block", "load_strataq_adapter"),
    "parse_adapter_key": ("strataq.memory.block", "parse_adapter_key"),
    "save_memt_adapter": ("strataq.memory.block", "save_memt_adapter"),
    "save_strataq_adapter": ("strataq.memory.block", "save_strataq_adapter"),
}

__all__ = [
    # reference_math
    "DEFAULT_EPS",
    "DEFAULT_SOFTCAP_TAU",
    "DEFAULT_WY_TILE_TOKENS",
    "compute_decay_bias_init",
    "compute_gates",
    "finite_difference_gradcheck",
    "gradcheck_stable_gdn2_write_read",
    "inv_softplus",
    "l2norm",
    "logsigmoid",
    "memory_read_snapshot",
    "memory_read_snapshot_backward",
    "rms_norm_gated",
    "sigmoid",
    "silu",
    "softcap_silu",
    "softplus",
    "spectral_norm_bound_check",
    "stable_gdn2_chunk_wy",
    "stable_gdn2_sequence",
    "stable_gdn2_step",
    "stable_gdn2_step_backward",
    # state
    "LayerMemoryState",
    "MemoryStateError",
    "MemoryStatePool",
    "PoolCapacityError",
    "SessionExistsError",
    "SessionMemoryState",
    "SessionNotFoundError",
    "compute_layer_state_shape",
    # gdn2 (lazy)
    "DEFAULT_CHUNK_TOKENS",
    "WY_TILE_TOKENS",
    "MemTRMSNormGated",
    "StrataQRMSNormGated",
    "compute_gates_torch",
    "has_fla_triton",
    "has_torch",
    "l2norm_torch",
    "memory_read_snapshot_torch",
    "require_torch",
    "softcap_silu_torch",
    "stable_gdn2_chunk_wy_torch",
    "stable_gdn2_sequence_torch",
    "stable_gdn2_step_torch",
    "stable_gdn2_windowed_commit",
    # auto_profile (lazy)
    "STRATAQ_MEMORY_PRESETS",
    "detect_accelerator_vram_gib",
    "detect_host_ram_gib",
    "resolve_strataq_memory_profile",
    # block (lazy)
    "ADAPTER_FORMAT",
    "ADAPTER_KEY_REGEX",
    "ADAPTER_KEY_TEMPLATE",
    "ALLOWED_ADAPTER_FORMATS",
    "Qwen4MemoryBlock",
    "collect_memory_parameter_groups",
    "expected_memory_block_param_count",
    "format_adapter_key",
    "load_memt_adapter",
    "load_strataq_adapter",
    "parse_adapter_key",
    "save_memt_adapter",
    "save_strataq_adapter",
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
