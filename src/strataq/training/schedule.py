"""Warmup-Stable-Decay (WSD) LR schedule and Appendix B.2 optimizer parameter groups.

Implements the exact MemT-1.0 WSD learning-rate schedule (linear warmup, constant peak
plateau, cosine decay to `min_lr`, and monotonic clamp beyond `total_steps`) and weight-decay
exclusions for `decay_bias` and `decay_scale_log`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


def _require_strict_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (not bool), got {value!r}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (not bool), got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


@dataclass(frozen=True)
class WSDSchedule:
    """Warmup-Stable-Decay learning-rate schedule with linear warmup and cosine decay."""

    peak_lr: float
    min_lr: float
    warmup_steps: int
    total_steps: int
    decay_steps: int

    def __post_init__(self) -> None:
        peak = _require_finite_float(self.peak_lr, "peak_lr")
        low = _require_finite_float(self.min_lr, "min_lr")
        warm = _require_strict_int(self.warmup_steps, "warmup_steps", min_value=0)
        total = _require_strict_int(self.total_steps, "total_steps", min_value=1)
        decay = _require_strict_int(self.decay_steps, "decay_steps", min_value=0)

        if peak <= 0.0:
            raise ValueError(f"peak_lr must be > 0, got {peak}")
        if low < 0.0:
            raise ValueError(f"min_lr must be >= 0, got {low}")
        if low > peak:
            raise ValueError(f"min_lr ({low}) must be <= peak_lr ({peak})")
        if warm + decay > total:
            raise ValueError(
                f"warmup_steps ({warm}) + decay_steps ({decay}) exceeds total_steps ({total})"
            )

    @property
    def stable_steps(self) -> int:
        return self.total_steps - self.warmup_steps - self.decay_steps

    @property
    def decay_start_step(self) -> int:
        return self.total_steps - self.decay_steps

    def lr_at(self, step: int) -> float:
        """Compute exact learning rate at `step >= 0` with monotonic clamping past `total_steps`."""
        s = _require_strict_int(step, "step", min_value=0)

        if self.warmup_steps > 0 and s < self.warmup_steps:
            return self.peak_lr * (s / self.warmup_steps)

        if self.decay_steps == 0:
            return self.peak_lr

        if s <= self.decay_start_step:
            return self.peak_lr

        if s >= self.total_steps:
            return self.min_lr

        frac = (s - self.decay_start_step) / self.decay_steps
        cosine = 0.5 * (1.0 + math.cos(math.pi * frac))
        return self.min_lr + cosine * (self.peak_lr - self.min_lr)

    def to_dict(self) -> dict[str, Any]:
        return {
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
            "warmup_steps": self.warmup_steps,
            "stable_steps": self.stable_steps,
            "decay_steps": self.decay_steps,
            "total_steps": self.total_steps,
        }


def build_optimizer_param_groups(
    blocks: Mapping[int, Any] | Iterable[Any],
    *,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Aggregate AdamW parameter groups across memory blocks, excluding decay params from WD."""
    wd = _require_finite_float(weight_decay, "weight_decay")
    if wd < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {wd}")

    block_list = list(blocks.values()) if isinstance(blocks, Mapping) else list(blocks)
    decay_params: list[Any] = []
    no_decay_params: list[Any] = []
    seen_ids: set[int] = set()

    for blk in block_list:
        if callable(getattr(blk, "parameter_groups", None)):
            for grp in blk.parameter_groups(weight_decay=wd):
                target = no_decay_params if float(grp.get("weight_decay", wd)) == 0.0 else decay_params
                for p in grp["params"]:
                    if id(p) not in seen_ids and getattr(p, "requires_grad", True):
                        seen_ids.add(id(p))
                        target.append(p)
        elif callable(getattr(blk, "named_parameters", None)):
            for name, p in blk.named_parameters():
                if not getattr(p, "requires_grad", True) or id(p) in seen_ids:
                    continue
                seen_ids.add(id(p))
                if name.endswith(("decay_bias", "decay_scale_log")):
                    no_decay_params.append(p)
                else:
                    decay_params.append(p)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": wd})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups
