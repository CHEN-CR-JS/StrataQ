"""StrataQ — Stratified QSA Evolving Tensor Memory for Qwen/Qwen4-35B-A3B (Clean-Room MIT).

Clean-room MIT architectural evolution from the published MemT-1.0 parametric memory
specification (arXiv:2610.26825v3, MemTensor/MemT-1.0). Zero runtime dependencies outside
Python 3.11+ standard library at import time.
"""

from __future__ import annotations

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

__all__ = [
    "__version__",
    "ALLOWED_SNAPSHOT_FORMATS",
    "COLAB_GPU_SPECS",
    "ColabGPUSpec",
    "ConfigValidationError",
    "LEGACY_SNAPSHOT_FORMATS",
    "MemTConfig",
    "MemTQwen4Config",
    "Qwen4BackboneSpec",
    "ResourcePlan",
    "SNAPSHOT_CODEC",
    "SNAPSHOT_FORMAT",
    "SafeTensorRecord",
    "SnapshotError",
    "StrataQConfig",
    "StrataQMemoryConfig",
    "compute_legacy_snapshot_identity",
    "compute_snapshot_identity",
    "hash_tokenizer_template",
    "inspect_memory_snapshot",
    "load_memory_snapshot",
    "normalize_layer_types",
    "pack_fp32_tensor",
    "plan_colab_resources",
    "save_memory_snapshot",
    "unpack_fp32_tensor",
]
