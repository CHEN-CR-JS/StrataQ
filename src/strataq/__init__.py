"""StrataQ — Stratified QSA Evolving Tensor Memory for Qwen/Qwen4-35B-A3B (Clean-Room MIT).

Clean-room MIT architectural evolution from the published MemT-1.0 parametric memory
specification (arXiv:2610.26825v3, MemTensor/MemT-1.0). Zero runtime dependencies outside
Python 3.11+ standard library at import time.
"""

from __future__ import annotations

import importlib as _importlib
from typing import Any as _Any

from strataq.config import (
    COLAB_GPU_SPECS,
    ColabGPUSpec,
    ConfigValidationError,
    MemTConfig,
    MemTQwen4Config,
    Qwen4BackboneSpec,
    ResourcePlan,
    StrataQConfig,
    StrataQMemoryConfig,
    normalize_layer_types,
    plan_colab_resources,
)
from strataq.snapshot import (
    ALLOWED_SNAPSHOT_FORMATS,
    LEGACY_SNAPSHOT_FORMATS,
    SNAPSHOT_CODEC,
    SNAPSHOT_FORMAT,
    SafeTensorRecord,
    SnapshotError,
    compute_legacy_snapshot_identity,
    compute_snapshot_identity,
    hash_tokenizer_template,
    inspect_memory_snapshot,
    load_memory_snapshot,
    pack_fp32_tensor,
    save_memory_snapshot,
    unpack_fp32_tensor,
)

__version__ = "0.1.0"

_LAZY_L2_BANK_EXPORTS = frozenset(
    {
        "ALLOWED_STRATAQ_L2_BANK_FORMATS",
        "MEMT_V4_L2_BANK_FORMAT",
        "STRATAQ_L2_BANK_FORMAT",
        "ensure_l2_bank_sys_cache",
        "load_memt_v4_l2_bank",
        "load_strataq_l2_bank",
        "save_memt_v4_l2_bank",
        "save_strataq_l2_bank",
    }
)


def __getattr__(name: str) -> _Any:
    if name in _LAZY_L2_BANK_EXPORTS:
        mod = _importlib.import_module("strataq.memory.qsa_l2_page_bank")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "__version__",
    "ALLOWED_SNAPSHOT_FORMATS",
    "ALLOWED_STRATAQ_L2_BANK_FORMATS",
    "COLAB_GPU_SPECS",
    "ColabGPUSpec",
    "ConfigValidationError",
    "LEGACY_SNAPSHOT_FORMATS",
    "MEMT_V4_L2_BANK_FORMAT",
    "MemTConfig",
    "MemTQwen4Config",
    "Qwen4BackboneSpec",
    "ResourcePlan",
    "SNAPSHOT_CODEC",
    "SNAPSHOT_FORMAT",
    "STRATAQ_L2_BANK_FORMAT",
    "SafeTensorRecord",
    "SnapshotError",
    "StrataQConfig",
    "StrataQMemoryConfig",
    "compute_legacy_snapshot_identity",
    "compute_snapshot_identity",
    "ensure_l2_bank_sys_cache",
    "hash_tokenizer_template",
    "inspect_memory_snapshot",
    "load_memory_snapshot",
    "load_memt_v4_l2_bank",
    "load_strataq_l2_bank",
    "normalize_layer_types",
    "pack_fp32_tensor",
    "plan_colab_resources",
    "save_memory_snapshot",
    "save_memt_v4_l2_bank",
    "save_strataq_l2_bank",
    "unpack_fp32_tensor",
]
