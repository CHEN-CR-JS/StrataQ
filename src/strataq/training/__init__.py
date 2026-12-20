"""Clean-room MIT training & distillation pipeline for Qwen4-35B-A3B MemT-1.0.

Pure Python 3.12 stdlib at import time (zero eager `torch` imports):
- Stage 1 CPT cross-entropy & Stage 2 Top-64 Forward KL distillation losses
- WSD learning-rate schedule & Appendix B.2 weight-decay exclusion groups
- Compact offline Top-64 teacher logit cache (avoids dual-model Colab VRAM)
- Frozen-backbone `MemTTrainer` with CPU-safe `dry_run()` and resumable checkpoints
"""

from __future__ import annotations

from strataq.training.losses import (
    cpt_cross_entropy_loss,
    cross_entropy_loss_ref,
    top_k_forward_kl_from_cached,
    top_k_forward_kl_loss,
    top_k_forward_kl_loss_ref,
)
from strataq.training.schedule import (
    WSDSchedule,
    build_optimizer_param_groups,
)
from strataq.training.teacher_cache import (
    TeacherTopKBatch,
    TeacherTopKCache,
)
from strataq.training.trainer import (
    ALLOWED_STAGES,
    DryRunReport,
    MemTTrainer,
    StrataQTrainer,
    TrainConfig,
)

__all__ = [
    "ALLOWED_STAGES",
    "DryRunReport",
    "MemTTrainer",
    "StrataQTrainer",
    "TeacherTopKBatch",
    "TeacherTopKCache",
    "TrainConfig",
    "WSDSchedule",
    "build_optimizer_param_groups",
    "cpt_cross_entropy_loss",
    "cross_entropy_loss_ref",
    "top_k_forward_kl_from_cached",
    "top_k_forward_kl_loss",
    "top_k_forward_kl_loss_ref",
]
