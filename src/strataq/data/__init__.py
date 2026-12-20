"""Clean-room MIT data pipeline for Qwen4-35B-A3B MemT-1.0 adaptation.

Pure Python 3.12 stdlib (zero eager ML imports):
- 2048-token chunking & EOS=248046 packed-sequence boundary isolation
- Deterministic 5-category synthetic memory dataset generation & JSONL I/O
"""

from __future__ import annotations

from strataq.data.chunking import (
    DEFAULT_CHUNK_TOKENS,
    DEFAULT_EOS_TOKEN_ID,
    PackedTrajectory,
    chunk_token_sequence,
    format_unified_trajectory,
    pack_trajectories,
)
from strataq.data.synthetic_datasets import (
    MEMORY_CATEGORIES,
    MemorySample,
    generate_synthetic_memory_dataset,
    load_dataset_jsonl,
    save_dataset_jsonl,
)

__all__ = [
    "DEFAULT_CHUNK_TOKENS",
    "DEFAULT_EOS_TOKEN_ID",
    "MEMORY_CATEGORIES",
    "MemorySample",
    "PackedTrajectory",
    "chunk_token_sequence",
    "format_unified_trajectory",
    "generate_synthetic_memory_dataset",
    "load_dataset_jsonl",
    "pack_trajectories",
    "save_dataset_jsonl",
]
