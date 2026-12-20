"""Stage 1 CPT Cross-Entropy & Stage 2 Top-K Forward KL Distillation losses.

Pure Python 3.12 stdlib at import time (zero eager `torch` imports).
Provides bit-accurate pure-Python reference implementations alongside
differentiable PyTorch implementations for Google Colab GPU execution.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def _require_strict_int(value: Any, name: str, *, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (not bool), got {value!r}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be > 0 and finite, got {value!r}")
    return fval


def _log_sum_exp(values: Sequence[float]) -> float:
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def _validate_mask_ref(
    mask: Sequence[float | int | bool] | None,
    expected_len: int,
) -> list[float]:
    if mask is None:
        return [1.0] * expected_len
    if isinstance(mask, (str, bytes)) or not isinstance(mask, Sequence):
        raise ValueError(f"mask must be a sequence, got {type(mask).__name__}")
    if len(mask) != expected_len:
        raise ValueError(f"mask length {len(mask)} != sequence length {expected_len}")
    weights: list[float] = []
    for idx, elem in enumerate(mask):
        w = 1.0 if elem is True else (0.0 if elem is False else float(elem))
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"mask[{idx}] must be finite and >= 0, got {elem!r}")
        weights.append(w)
    return weights


def cross_entropy_loss_ref(
    logits: Sequence[Sequence[float]],
    targets: Sequence[int],
    mask: Sequence[float | int | bool] | None = None,
    *,
    ignore_index: int = -100,
) -> float:
    """Pure-Python reference next-token cross-entropy loss for Stage 1 CPT verification."""
    if len(logits) != len(targets):
        raise ValueError(f"logits length {len(logits)} != targets length {len(targets)}")
    weights = _validate_mask_ref(mask, len(logits))
    total_loss = 0.0
    total_w = 0.0
    for idx, (row, tgt) in enumerate(zip(logits, targets, strict=True)):
        if isinstance(tgt, bool) or not isinstance(tgt, int):
            raise ValueError(f"targets[{idx}] must be an integer, got {tgt!r}")
        if tgt == ignore_index:
            continue
        w = weights[idx]
        if w <= 0.0:
            continue
        if not row:
            raise ValueError(f"logits[{idx}] must be non-empty")
        if tgt < 0 or tgt >= len(row):
            raise ValueError(f"targets[{idx}]={tgt} out of range for vocab_size={len(row)}")
        vals = [float(x) for x in row]
        if any(not math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite logit in logits[{idx}]")
        lse = _log_sum_exp(vals)
        nll = lse - vals[tgt]
        total_loss += w * nll
        total_w += w
    return 0.0 if total_w == 0.0 else total_loss / total_w


def top_k_forward_kl_loss_ref(
    teacher_logits: Sequence[Sequence[float]],
    student_logits: Sequence[Sequence[float]],
    k: int = 64,
    temperature: float = 1.0,
    mask: Sequence[float | int | bool] | None = None,
    *,
    full_vocab_student_norm: bool = False,
) -> float:
    """Pure-Python reference Top-K Forward KL divergence for Stage 2 MemT-1.0 distillation.

    Selects the teacher's Top-`min(k, V)` indices per position, renormalizes teacher
    probabilities over the Top-K set, computes student log-probabilities over either the
    Top-K support (default) or the full vocabulary (`full_vocab_student_norm=True`), and
    averages `T^2 * sum_{i in TopK} p_i * (log p_i - log q_i)` over unmasked positions.
    """
    k_val = _require_strict_int(k, "k", min_value=1)
    temp = _require_positive_finite(temperature, "temperature")

    if isinstance(teacher_logits, (str, bytes)) or not isinstance(teacher_logits, Sequence):
        raise ValueError("teacher_logits must be a 2D sequence of floats")
    if isinstance(student_logits, (str, bytes)) or not isinstance(student_logits, Sequence):
        raise ValueError("student_logits must be a 2D sequence of floats")
    if len(teacher_logits) != len(student_logits):
        raise ValueError(
            f"teacher_logits length {len(teacher_logits)} != "
            f"student_logits length {len(student_logits)}"
        )

    weights = _validate_mask_ref(mask, len(teacher_logits))
    if not teacher_logits:
        return 0.0

    total_kl = 0.0
    total_w = 0.0
    temp_sq = temp * temp

    for pos, (t_row, s_row) in enumerate(zip(teacher_logits, student_logits, strict=True)):
        if len(t_row) != len(s_row):
            raise ValueError(
                f"Vocab dimension mismatch at position {pos}: "
                f"teacher={len(t_row)} vs student={len(s_row)}"
            )
        if not t_row:
            raise ValueError(f"Empty logit row at position {pos}")
        t_vals = [float(x) for x in t_row]
        s_vals = [float(x) for x in s_row]
        if any(not math.isfinite(x) for x in t_vals):
            raise ValueError(f"Non-finite teacher logit at position {pos}")
        if any(not math.isfinite(x) for x in s_vals):
            raise ValueError(f"Non-finite student logit at position {pos}")

        w = weights[pos]
        if w <= 0.0:
            continue

        eff_k = min(k_val, len(t_vals))
        top_indices = sorted(range(len(t_vals)), key=lambda i: t_vals[i], reverse=True)[:eff_k]
        t_scaled = [t_vals[i] / temp for i in top_indices]
        t_lse = _log_sum_exp(t_scaled)
        log_p = [x - t_lse for x in t_scaled]

        if full_vocab_student_norm:
            s_all_scaled = [v / temp for v in s_vals]
            s_lse = _log_sum_exp(s_all_scaled)
            log_q = [s_all_scaled[i] - s_lse for i in top_indices]
        else:
            s_scaled = [s_vals[i] / temp for i in top_indices]
            s_lse = _log_sum_exp(s_scaled)
            log_q = [x - s_lse for x in s_scaled]

        kl = sum(math.exp(lp) * (lp - lq) for lp, lq in zip(log_p, log_q, strict=True))
        # Clamp tiny negative IEEE-754 rounding noise near 0.
        if kl < 0.0 and kl > -1e-12:
            kl = 0.0
        total_kl += w * temp_sq * kl
        total_w += w

    return 0.0 if total_w == 0.0 else total_kl / total_w


def _require_torch() -> Any:
    import importlib

    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for tensor loss computation. "
            "Use `top_k_forward_kl_loss_ref` on CPU-only environments without torch."
        ) from exc


def top_k_forward_kl_loss(
    teacher_logits: Any,
    student_logits: Any,
    k: int = 64,
    temperature: float = 1.0,
    mask: Any = None,
    *,
    full_vocab_student_norm: bool = False,
) -> Any:
    """Differentiable PyTorch Top-K Forward KL loss matching `top_k_forward_kl_loss_ref`.

    Supports 2D `(T, V)` and 3D `(B, T, V)` (or arbitrary `(..., V)`) logit tensors.
    """
    t = _require_torch()
    k_val = _require_strict_int(k, "k", min_value=1)
    temp = _require_positive_finite(temperature, "temperature")

    if teacher_logits.shape != student_logits.shape:
        raise ValueError(
            f"teacher_logits shape {tuple(teacher_logits.shape)} != "
            f"student_logits shape {tuple(student_logits.shape)}"
        )
    if teacher_logits.ndim < 2:
        raise ValueError(
            f"Expected at least 2D logits (..., V), got shape {tuple(teacher_logits.shape)}"
        )

    vocab_size = int(teacher_logits.shape[-1])
    if vocab_size <= 0:
        raise ValueError("Vocab dimension must be > 0")
    eff_k = min(k_val, vocab_size)

    t_flat = teacher_logits.reshape(-1, vocab_size).float()
    s_flat = student_logits.reshape(-1, vocab_size).float()
    num_pos = int(t_flat.shape[0])

    top_t_vals, top_idx = t.topk(t_flat, k=eff_k, dim=-1)
    log_p = t.nn.functional.log_softmax(top_t_vals / temp, dim=-1)
    p = log_p.exp()

    if full_vocab_student_norm:
        s_log_all = t.nn.functional.log_softmax(s_flat / temp, dim=-1)
        log_q = t.gather(s_log_all, dim=-1, index=top_idx)
    else:
        s_top_vals = t.gather(s_flat, dim=-1, index=top_idx)
        log_q = t.nn.functional.log_softmax(s_top_vals / temp, dim=-1)

    per_pos_kl = (p * (log_p - log_q)).sum(dim=-1) * (temp * temp)

    if mask is None:
        return per_pos_kl.mean() if num_pos > 0 else per_pos_kl.sum() * 0.0

    m_flat = mask.reshape(-1).to(device=per_pos_kl.device, dtype=t.float32)
    if int(m_flat.shape[0]) != num_pos:
        raise ValueError(
            f"mask flattened length {int(m_flat.shape[0])} != logit positions {num_pos}"
        )
    denom = m_flat.sum()
    if float(denom.item()) <= 0.0:
        return (per_pos_kl * 0.0).sum()
    return (per_pos_kl * m_flat).sum() / denom


def top_k_forward_kl_from_cached(
    teacher_indices: Any,
    teacher_topk_logits: Any,
    student_logits: Any,
    *,
    temperature: float = 1.0,
    mask: Any = None,
    full_vocab_student_norm: bool = False,
) -> Any:
    """Compute Stage 2 Forward KL distillation loss from offline cached Top-K teacher outputs."""
    t = _require_torch()
    temp = _require_positive_finite(temperature, "temperature")

    vocab_size = int(student_logits.shape[-1])
    s_flat = student_logits.reshape(-1, vocab_size).float()
    idx_flat = teacher_indices.reshape(-1, int(teacher_indices.shape[-1])).long().to(s_flat.device)
    t_flat = teacher_topk_logits.reshape(-1, int(teacher_topk_logits.shape[-1])).float().to(
        s_flat.device
    )
    if idx_flat.shape != t_flat.shape:
        raise ValueError(
            f"teacher_indices shape {tuple(idx_flat.shape)} != "
            f"teacher_topk_logits shape {tuple(t_flat.shape)}"
        )
    if int(idx_flat.shape[0]) != int(s_flat.shape[0]):
        raise ValueError(
            f"Cached teacher positions {int(idx_flat.shape[0])} != "
            f"student positions {int(s_flat.shape[0])}"
        )

    log_p = t.nn.functional.log_softmax(t_flat / temp, dim=-1)
    p = log_p.exp()
    if full_vocab_student_norm:
        s_log_all = t.nn.functional.log_softmax(s_flat / temp, dim=-1)
        log_q = t.gather(s_log_all, dim=-1, index=idx_flat)
    else:
        s_top = t.gather(s_flat, dim=-1, index=idx_flat)
        log_q = t.nn.functional.log_softmax(s_top / temp, dim=-1)

    per_pos_kl = (p * (log_p - log_q)).sum(dim=-1) * (temp * temp)
    if mask is None:
        return per_pos_kl.mean() if int(per_pos_kl.shape[0]) > 0 else per_pos_kl.sum() * 0.0
    m_flat = mask.reshape(-1).to(device=per_pos_kl.device, dtype=t.float32)
    denom = m_flat.sum()
    if float(denom.item()) <= 0.0:
        return (per_pos_kl * 0.0).sum()
    return (per_pos_kl * m_flat).sum() / denom


def cpt_cross_entropy_loss(
    logits: Any,
    labels: Any,
    *,
    ignore_index: int = -100,
) -> Any:
    """Standard shifted next-token cross-entropy loss for Stage 1 CPT."""
    t = _require_torch()
    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_labels = labels[..., 1:].contiguous().long()
    return t.nn.functional.cross_entropy(
        shift_logits.view(-1, int(shift_logits.shape[-1])),
        shift_labels.view(-1),
        ignore_index=ignore_index,
    )
