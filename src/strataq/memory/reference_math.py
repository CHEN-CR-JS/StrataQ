"""Pure-Python exact reference mathematics for Stable GDN-2 parametric memory.

Clean-room MIT implementation derived strictly from the published MemT-1.0 mathematical
specification (arXiv 2610.26825v3). Uses Python 3.11+ standard library only so it runs
natively on CPU-only environments as an exact float64 oracle for PyTorch kernels.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Final, TypeGuard, overload

__all__ = [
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
]

DEFAULT_EPS: Final[float] = 1e-6
DEFAULT_SOFTCAP_TAU: Final[float] = 2.0
DEFAULT_WY_TILE_TOKENS: Final[int] = 64


def _is_sequence_node(value: Any) -> TypeGuard[Sequence[Any]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_eps(eps: float, fn_name: str) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError(f"{fn_name} requires finite eps >= 0, got {eps!r}")
    try:
        feps = float(eps)
    except OverflowError as exc:
        raise ValueError(f"{fn_name} requires finite eps >= 0, got {eps!r}") from exc
    if not math.isfinite(feps) or feps < 0.0:
        raise ValueError(f"{fn_name} requires finite eps >= 0, got {eps!r}")
    return feps


def _validate_tau(tau: float, fn_name: str) -> float:
    if isinstance(tau, bool) or not isinstance(tau, (int, float)):
        raise ValueError(f"{fn_name} requires finite tau > 0, got {tau!r}")
    try:
        ftau = float(tau)
    except OverflowError as exc:
        raise ValueError(f"{fn_name} requires finite tau > 0, got {tau!r}") from exc
    if not math.isfinite(ftau) or ftau <= 0.0:
        raise ValueError(f"{fn_name} requires finite tau > 0, got {tau!r}")
    return ftau


def _validate_real_scalar(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number (not bool), got {value!r}")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float64: {value!r}") from exc


def _nested_sequence_shape(seq: Any, name: str) -> tuple[int, ...]:
    if not _is_sequence_node(seq):
        raise ValueError(f"{name} must be a sequence, got {type(seq).__name__}")
    n = len(seq)
    if n == 0:
        return (0,)
    first = seq[0]
    if _is_sequence_node(first):
        sub_shape = _nested_sequence_shape(first, name)
        for item in seq[1:]:
            if not _is_sequence_node(item):
                raise ValueError(f"Ragged sequence in {name}: mixed scalar and nested sequence")
            item_shape = _nested_sequence_shape(item, name)
            if item_shape != sub_shape:
                raise ValueError(
                    f"Ragged sequence in {name}: expected sub-shape {sub_shape}, got {item_shape}"
                )
        return (n, *sub_shape)
    for item in seq:
        if _is_sequence_node(item):
            raise ValueError(f"Ragged sequence in {name}: mixed scalar and nested sequence")
    return (n,)


def sigmoid(x: float) -> float:
    """Overflow-safe scalar logistic sigmoid."""
    fx = float(x)
    if fx >= 0.0:
        return 1.0 / (1.0 + math.exp(-fx))
    z = math.exp(fx)
    return z / (1.0 + z)


def logsigmoid(x: float) -> float:
    """Overflow-safe scalar log(sigmoid(x)) <= 0."""
    fx = float(x)
    if fx >= 0.0:
        return -math.log1p(math.exp(-fx))
    return fx - math.log1p(math.exp(fx))


def softplus(x: float) -> float:
    """Overflow-safe C^inf softplus log(1 + exp(x)) >= 0."""
    fx = float(x)
    return max(fx, 0.0) + math.log1p(math.exp(-abs(fx)))


def inv_softplus(y: float) -> float:
    """Numerically exact inverse softplus log(exp(y) - 1) for y > 0."""
    fy = float(y)
    if not math.isfinite(fy) or fy <= 0.0:
        raise ValueError(f"inv_softplus requires finite y > 0, got {y!r}")
    if fy > 40.0:
        return fy + math.log1p(-math.exp(-fy))
    return math.log(math.expm1(fy))


def silu(x: float) -> float:
    """Overflow-safe scalar SiLU activation x * sigmoid(x)."""
    fx = float(x)
    if math.isnan(fx):
        return float("nan")
    if fx >= 0.0:
        return fx / (1.0 + math.exp(-fx))
    z = math.exp(fx)
    if z == 0.0:
        return 0.0
    return (fx * z) / (1.0 + z)


def _silu_grad(x: float) -> float:
    """Overflow-safe derivative d/dx [x * sigmoid(x)] without (+-inf) * 0 NaN hazards."""
    if math.isnan(x):
        return float("nan")
    if x >= 0.0:
        z = math.exp(-x)
        if z == 0.0:
            return 1.0
        sig = 1.0 / (1.0 + z)
        return sig * (1.0 + (x * z) * sig)
    z = math.exp(x)
    if z == 0.0:
        return 0.0
    sig = z / (1.0 + z)
    return sig + (x * sig) / (1.0 + z)


def _l2norm_1d(vec: Sequence[float], eps: float) -> list[float]:
    n = len(vec)
    if n == 0:
        return []
    floats = [float(v) for v in vec]
    max_abs = max(abs(v) for v in floats)
    if max_abs == 0.0:
        return [0.0] * n
    if max_abs > 1e150 or max_abs < 1e-150:
        sqrt_eps = math.sqrt(eps)
        scale_ref = max(max_abs, sqrt_eps)
        scaled = [v / scale_ref for v in floats]
        sq_sum = math.fsum(s * s for s in scaled)
        r_e = sqrt_eps / scale_ref
        inv = 1.0 / math.sqrt(sq_sum + r_e * r_e)
        return [s * inv for s in scaled]
    sq_sum = math.fsum(v * v for v in floats)
    inv = 1.0 / math.sqrt(sq_sum + eps)
    return [v * inv for v in floats]


def l2norm(vec_or_rows: Sequence[Any], eps: float = DEFAULT_EPS) -> list[Any]:
    """Row-wise L2 normalization along the last dimension: x / sqrt(||x||_2^2 + eps)."""
    feps = _validate_eps(eps, "l2norm")
    if not _is_sequence_node(vec_or_rows):
        raise ValueError(f"l2norm expects a sequence, got {type(vec_or_rows).__name__}")
    if len(vec_or_rows) == 0:
        return []
    first = vec_or_rows[0]
    if _is_sequence_node(first):
        return [l2norm(row, eps=feps) for row in vec_or_rows]
    return _l2norm_1d(vec_or_rows, eps=feps)


@overload
def softcap_silu(x: float, tau: float = DEFAULT_SOFTCAP_TAU) -> float: ...


@overload
def softcap_silu(x: Sequence[Any], tau: float = DEFAULT_SOFTCAP_TAU) -> list[Any]: ...


def softcap_silu(
    x: float | Sequence[Any],
    tau: float = DEFAULT_SOFTCAP_TAU,
) -> float | list[Any]:
    """MemT-1.0 bounded SiLU output gate: tau * tanh(silu(x) / tau)."""
    ftau = _validate_tau(tau, "softcap_silu")
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return ftau * math.tanh(silu(float(x)) / ftau)
    if _is_sequence_node(x):
        return [softcap_silu(elem, tau=ftau) for elem in x]
    raise ValueError(f"softcap_silu expects float or sequence, got {type(x).__name__}")


def _rms_norm_gated_1d(
    r_row: Sequence[float],
    g_row: Sequence[float],
    weight: Sequence[float],
    eps: float,
    tau: float,
) -> list[float]:
    dim = len(weight)
    if len(r_row) != dim or len(g_row) != dim:
        raise ValueError(
            f"rms_norm_gated last-dim mismatch: len(r)={len(r_row)}, len(g)={len(g_row)}, "
            f"len(weight)={dim}"
        )
    if dim == 0:
        return []
    rf = [float(v) for v in r_row]
    max_abs = max(abs(v) for v in rf)
    if max_abs == 0.0:
        return [0.0] * dim
    if max_abs > 1e150 or max_abs < 1e-150:
        sqrt_eps = math.sqrt(eps)
        scale_ref = max(max_abs, sqrt_eps)
        scaled = [v / scale_ref for v in rf]
        ms_scaled = math.fsum(s * s for s in scaled) / dim
        r_e = sqrt_eps / scale_ref
        inv_rms_scaled = 1.0 / math.sqrt(ms_scaled + r_e * r_e)
        r_norm = [s * inv_rms_scaled for s in scaled]
    else:
        ms = math.fsum(v * v for v in rf) / dim
        inv_rms = 1.0 / math.sqrt(ms + eps)
        r_norm = [v * inv_rms for v in rf]
    return [
        r_norm[j] * float(weight[j]) * softcap_silu(float(g_row[j]), tau=tau)
        for j in range(dim)
    ]


def rms_norm_gated(
    r: Sequence[Any],
    g: Sequence[Any],
    weight: Sequence[float],
    eps: float = DEFAULT_EPS,
    tau: float = DEFAULT_SOFTCAP_TAU,
) -> list[Any]:
    """MemT RMSNorm with SoftCapSiLU output gating.

    Explicitly multiplies by `weight` directly (initialized to 1.0), NOT `(1 + weight)`.
    """
    feps = _validate_eps(eps, "rms_norm_gated")
    ftau = _validate_tau(tau, "rms_norm_gated")
    if not _is_sequence_node(r) or not _is_sequence_node(g) or not _is_sequence_node(weight):
        raise ValueError("rms_norm_gated expects sequence inputs for r, g, and weight")
    if len(r) != len(g):
        raise ValueError(f"rms_norm_gated shape mismatch: len(r)={len(r)} != len(g)={len(g)}")
    if len(r) == 0:
        return []
    r_nested = _is_sequence_node(r[0])
    g_nested = _is_sequence_node(g[0])
    if r_nested != g_nested:
        raise ValueError("rms_norm_gated rank mismatch between r and g")
    if r_nested:
        return [
            rms_norm_gated(r_sub, g_sub, weight, eps=feps, tau=ftau)
            for r_sub, g_sub in zip(r, g, strict=True)
        ]
    return _rms_norm_gated_1d(r, g, weight, eps=feps, tau=ftau)


def _apply_elementwise(seq: Any, fn: Callable[[float], float]) -> Any:
    if _is_sequence_node(seq):
        return [_apply_elementwise(item, fn) for item in seq]
    return fn(float(seq))


def _normalize_neg_zero(val: float) -> float:
    return 0.0 if val == 0.0 else val


def compute_gates(
    erase_logits: Sequence[Any],
    write_logits: Sequence[Any],
    decay_preact: Sequence[Any],
    decay_scale_log: float | Sequence[float],
    decay_bias: Sequence[Any],
) -> tuple[Any, Any, Any]:
    """Compute Stable GDN-2 gates (erase_sqrt, write, log_decay).

    Supports:
    - Single-head 1D: `[K]`, scalar `decay_scale_log`, `[K]` bias
    - Multi-head 2D: `[H, K]`, `[H]` `decay_scale_log`, `[H, K]` or flat `[H * K]` bias
    - Sequence multi-head 3D: `[T, H, K]`, `[H]` `decay_scale_log`, `[H, K]` or flat `[H * K]` bias
    """
    e_shape = _nested_sequence_shape(erase_logits, "erase_logits")
    w_shape = _nested_sequence_shape(write_logits, "write_logits")
    p_shape = _nested_sequence_shape(decay_preact, "decay_preact")
    if len(e_shape) > 3:
        raise ValueError(
            f"compute_gates supports 1D [K], 2D [H, K], or 3D [T, H, K] inputs, "
            f"got rank {len(e_shape)} with shape {e_shape}"
        )
    if p_shape != e_shape:
        raise ValueError(
            f"decay_preact shape {p_shape} must match erase_logits shape {e_shape}"
        )
    if len(w_shape) != len(e_shape) or w_shape[:-1] != e_shape[:-1]:
        raise ValueError(
            f"write_logits leading shape {w_shape[:-1]} must match erase_logits leading shape "
            f"{e_shape[:-1]}"
        )
    if not _is_sequence_node(decay_bias):
        raise ValueError(
            f"decay_bias must be a sequence (not str/bytes/scalar), got {type(decay_bias).__name__}"
        )

    erase_sqrt = _apply_elementwise(
        erase_logits, lambda e: math.exp(0.5 * logsigmoid(e))
    )
    write = _apply_elementwise(write_logits, sigmoid)

    if len(decay_preact) == 0:
        return erase_sqrt, write, []

    rank = len(e_shape)
    # 1D: single head [K]
    if rank == 1:
        k_dim = len(decay_preact)
        if isinstance(decay_scale_log, (int, float)) and not isinstance(decay_scale_log, bool):
            scale = math.exp(_validate_real_scalar(decay_scale_log, "decay_scale_log"))
        elif _is_sequence_node(decay_scale_log):
            if len(decay_scale_log) != 1:
                raise ValueError(
                    f"Single-head compute_gates expects scalar or 1-elem decay_scale_log, "
                    f"got length {len(decay_scale_log)}"
                )
            scale = math.exp(_validate_real_scalar(decay_scale_log[0], "decay_scale_log[0]"))
        else:
            raise ValueError(
                f"Invalid decay_scale_log type: {type(decay_scale_log).__name__}"
            )
        if len(decay_bias) != k_dim:
            raise ValueError(
                f"decay_bias length {len(decay_bias)} != decay_preact length {k_dim}"
            )
        bias_1d = [_validate_real_scalar(decay_bias[d], f"decay_bias[{d}]") for d in range(k_dim)]
        log_decay_1d = [
            _normalize_neg_zero(-scale * softplus(float(decay_preact[d]) + bias_1d[d]))
            for d in range(k_dim)
        ]
        return erase_sqrt, write, log_decay_1d

    first = decay_preact[0]
    if rank == 2:
        # 2D: [H, K]
        num_heads = len(decay_preact)
        k_dim = len(first)
        if not _is_sequence_node(decay_scale_log) or len(decay_scale_log) != num_heads:
            raise ValueError(
                f"2D compute_gates expects decay_scale_log sequence of length {num_heads}"
            )
        bias_2d = _reshape_decay_bias_2d(decay_bias, num_heads, k_dim)
        scales = [
            math.exp(_validate_real_scalar(s, f"decay_scale_log[{i}]"))
            for i, s in enumerate(decay_scale_log)
        ]
        log_decay_2d: list[list[float]] = []
        for h in range(num_heads):
            row = decay_preact[h]
            if len(row) != k_dim:
                raise ValueError(f"Ragged decay_preact at head {h}: {len(row)} != {k_dim}")
            log_decay_2d.append(
                [
                    _normalize_neg_zero(-scales[h] * softplus(float(row[d]) + bias_2d[h][d]))
                    for d in range(k_dim)
                ]
            )
        return erase_sqrt, write, log_decay_2d

    # 3D: [T, H, K]
    num_heads = len(first)
    k_dim = len(first[0])
    if not _is_sequence_node(decay_scale_log) or len(decay_scale_log) != num_heads:
        raise ValueError(
            f"3D compute_gates expects decay_scale_log sequence of length {num_heads}"
        )
    bias_2d = _reshape_decay_bias_2d(decay_bias, num_heads, k_dim)
    scales = [
        math.exp(_validate_real_scalar(s, f"decay_scale_log[{i}]"))
        for i, s in enumerate(decay_scale_log)
    ]
    log_decay_3d: list[list[list[float]]] = []
    for t_idx, step_preact in enumerate(decay_preact):
        if len(step_preact) != num_heads:
            raise ValueError(f"decay_preact head count mismatch at t={t_idx}")
        step_ld: list[list[float]] = []
        for h in range(num_heads):
            row = step_preact[h]
            if len(row) != k_dim:
                raise ValueError(f"decay_preact key dim mismatch at t={t_idx}, h={h}")
            step_ld.append(
                [
                    _normalize_neg_zero(-scales[h] * softplus(float(row[d]) + bias_2d[h][d]))
                    for d in range(k_dim)
                ]
            )
        log_decay_3d.append(step_ld)
    return erase_sqrt, write, log_decay_3d


def _reshape_decay_bias_2d(
    decay_bias: Sequence[Any],
    num_heads: int,
    k_dim: int,
) -> list[list[float]]:
    if not _is_sequence_node(decay_bias):
        raise ValueError(
            f"decay_bias must be a sequence (not str/bytes/scalar), got {type(decay_bias).__name__}"
        )
    if len(decay_bias) == 0:
        raise ValueError("decay_bias cannot be empty")
    if _is_sequence_node(decay_bias[0]):
        if len(decay_bias) != num_heads:
            raise ValueError(
                f"2D decay_bias head count {len(decay_bias)} != expected {num_heads}"
            )
        out: list[list[float]] = []
        for h in range(num_heads):
            row = decay_bias[h]
            if not _is_sequence_node(row) or len(row) != k_dim:
                raise ValueError(f"2D decay_bias dim mismatch at head {h}")
            out.append(
                [_validate_real_scalar(v, f"decay_bias[{h}][{d}]") for d, v in enumerate(row)]
            )
        return out
    if len(decay_bias) != num_heads * k_dim:
        raise ValueError(
            f"Flat decay_bias length {len(decay_bias)} != num_heads * k_dim ({num_heads * k_dim})"
        )
    return [
        [
            _validate_real_scalar(decay_bias[h * k_dim + d], f"decay_bias[{h * k_dim + d}]")
            for d in range(k_dim)
        ]
        for h in range(num_heads)
    ]


def _validate_state_2d(state: Sequence[Sequence[float]]) -> tuple[int, int, list[list[float]]]:
    if not _is_sequence_node(state) or len(state) == 0:
        raise ValueError("state must be a non-empty 2D [K, V] sequence")
    k_dim = len(state)
    if not _is_sequence_node(state[0]) or len(state[0]) == 0:
        raise ValueError("state rows must be non-empty sequences of length V")
    v_dim = len(state[0])
    copied: list[list[float]] = []
    for row_idx, row in enumerate(state):
        if not _is_sequence_node(row) or len(row) != v_dim:
            raise ValueError(f"Ragged state matrix at row {row_idx}: expected length {v_dim}")
        row_floats: list[float] = []
        for col_idx, x in enumerate(row):
            if _is_sequence_node(x) or isinstance(x, bool) or not isinstance(x, (int, float)):
                raise ValueError(
                    f"state must be a 2D [K, V] numeric matrix; invalid element at "
                    f"[{row_idx}][{col_idx}]: {type(x).__name__}"
                )
            row_floats.append(float(x))
        copied.append(row_floats)
    return k_dim, v_dim, copied


def _broadcast_gate_1d(val: float | Sequence[float], dim: int, name: str) -> list[float]:
    if not isinstance(val, bool) and isinstance(val, (int, float)):
        return [float(val)] * dim
    if not _is_sequence_node(val) or len(val) != dim:
        got = len(val) if _is_sequence_node(val) else type(val).__name__
        raise ValueError(f"{name} must be a scalar or length-{dim} sequence, got {got}")
    return [float(x) for x in val]


def stable_gdn2_step(
    state: Sequence[Sequence[float]],
    k: Sequence[float],
    v: Sequence[float],
    erase_logits: float | Sequence[float],
    write_logits: float | Sequence[float],
    log_decay: float | Sequence[float],
    eps: float = DEFAULT_EPS,
) -> list[list[float]]:
    """Exact single-head, single-token Stable GDN-2 state update.

    M_i = (I - u_i^T u_i) D_i M_{i-1} + u_i^T (w_i * v_i)
        = D_i M_{i-1} + u_i^T (w_i * v_i - u_i D_i M_{i-1})
    where u_i = exp(0.5 * logsigmoid(e_i)) * L2Norm(k_i; eps), D_i = diag(exp(log_decay)).
    """
    feps = _validate_eps(eps, "stable_gdn2_step")
    k_dim, v_dim, mat = _validate_state_2d(state)
    if len(k) != k_dim:
        raise ValueError(f"Key-dimension mismatch: state has K={k_dim}, got len(k)={len(k)}")
    if len(v) != v_dim:
        raise ValueError(f"Value-dimension mismatch: state has V={v_dim}, got len(v)={len(v)}")
    e_vec = _broadcast_gate_1d(erase_logits, k_dim, "erase_logits")
    w_vec = _broadcast_gate_1d(write_logits, v_dim, "write_logits")
    ld_vec = _broadcast_gate_1d(log_decay, k_dim, "log_decay")

    k_norm = _l2norm_1d(k, eps=feps)
    u = [math.exp(0.5 * logsigmoid(e_vec[d])) * k_norm[d] for d in range(k_dim)]
    v_tilde = [sigmoid(w_vec[m]) * float(v[m]) for m in range(v_dim)]
    decays = [math.exp(ld_vec[d]) for d in range(k_dim)]

    dm = [[decays[d] * mat[d][m] for m in range(v_dim)] for d in range(k_dim)]
    u_dm = [math.fsum(u[d] * dm[d][m] for d in range(k_dim)) for m in range(v_dim)]
    z = [v_tilde[m] - u_dm[m] for m in range(v_dim)]

    return [[dm[d][m] + u[d] * z[m] for m in range(v_dim)] for d in range(k_dim)]


def stable_gdn2_sequence(
    state: Sequence[Sequence[float]],
    k_seq: Sequence[Sequence[float]],
    v_seq: Sequence[Sequence[float]],
    erase_logits_seq: Sequence[float | Sequence[float]],
    write_logits_seq: Sequence[float | Sequence[float]],
    log_decay_seq: Sequence[float | Sequence[float]],
    eps: float = DEFAULT_EPS,
) -> list[list[float]]:
    """Exact token-by-token Stable GDN-2 recurrence over a sequence of length T."""
    feps = _validate_eps(eps, "stable_gdn2_sequence")
    _, _, cur = _validate_state_2d(state)
    seq_len = len(k_seq)
    if (
        len(v_seq) != seq_len
        or len(erase_logits_seq) != seq_len
        or len(write_logits_seq) != seq_len
        or len(log_decay_seq) != seq_len
    ):
        raise ValueError(
            f"Sequence length mismatch: k={len(k_seq)}, v={len(v_seq)}, "
            f"erase={len(erase_logits_seq)}, write={len(write_logits_seq)}, "
            f"log_decay={len(log_decay_seq)}"
        )
    for t in range(seq_len):
        cur = stable_gdn2_step(
            cur,
            k_seq[t],
            v_seq[t],
            erase_logits_seq[t],
            write_logits_seq[t],
            log_decay_seq[t],
            eps=feps,
        )
    return cur


def stable_gdn2_chunk_wy(
    state: Sequence[Sequence[float]],
    k_seq: Sequence[Sequence[float]],
    v_seq: Sequence[Sequence[float]],
    erase_logits_seq: Sequence[float | Sequence[float]],
    write_logits_seq: Sequence[float | Sequence[float]],
    log_decay_seq: Sequence[float | Sequence[float]],
    wy_tile_tokens: int = DEFAULT_WY_TILE_TOKENS,
    eps: float = DEFAULT_EPS,
) -> list[list[float]]:
    """Exact vector-decay chunked WY Stable GDN-2 update (tiles of size <= wy_tile_tokens).

    Mathematically identical to token-by-token `stable_gdn2_sequence` with exclusively
    non-positive decay exponents g_t - g_j <= 0 (zero overflow even under extreme decays).
    """
    feps = _validate_eps(eps, "stable_gdn2_chunk_wy")
    if not _is_strict_int(wy_tile_tokens) or wy_tile_tokens < 1:
        raise ValueError(f"wy_tile_tokens must be an integer >= 1, got {wy_tile_tokens!r}")
    k_dim, v_dim, cur = _validate_state_2d(state)
    seq_len = len(k_seq)
    if (
        len(v_seq) != seq_len
        or len(erase_logits_seq) != seq_len
        or len(write_logits_seq) != seq_len
        or len(log_decay_seq) != seq_len
    ):
        raise ValueError(
            f"Sequence length mismatch: k={len(k_seq)}, v={len(v_seq)}, "
            f"erase={len(erase_logits_seq)}, write={len(write_logits_seq)}, "
            f"log_decay={len(log_decay_seq)}"
        )
    if seq_len == 0:
        return cur

    for start in range(0, seq_len, wy_tile_tokens):
        end = min(start + wy_tile_tokens, seq_len)
        tile_len = end - start

        u_tile: list[list[float]] = []
        v_tilde_tile: list[list[float]] = []
        reset_tile: list[list[int]] = []
        seg_tile: list[list[float]] = []
        running_resets = [0] * k_dim
        running_seg = [0.0] * k_dim

        for t in range(start, end):
            if len(k_seq[t]) != k_dim:
                raise ValueError(f"Key dimension mismatch at token {t}")
            if len(v_seq[t]) != v_dim:
                raise ValueError(f"Value dimension mismatch at token {t}")
            e_t = _broadcast_gate_1d(erase_logits_seq[t], k_dim, f"erase_logits_seq[{t}]")
            w_t = _broadcast_gate_1d(write_logits_seq[t], v_dim, f"write_logits_seq[{t}]")
            ld_t = _broadcast_gate_1d(log_decay_seq[t], k_dim, f"log_decay_seq[{t}]")
            k_norm = _l2norm_1d(k_seq[t], eps=feps)
            u_t = [
                math.exp(0.5 * logsigmoid(e_t[d])) * k_norm[d]
                for d in range(k_dim)
            ]
            v_tilde_t = [
                sigmoid(w_t[m]) * float(v_seq[t][m])
                for m in range(v_dim)
            ]
            next_resets = list(running_resets)
            next_seg = list(running_seg)
            for d in range(k_dim):
                ld_val = ld_t[d]
                if ld_val == float("-inf") or (ld_val < -745.0 and math.exp(ld_val) == 0.0):
                    next_resets[d] += 1
                    next_seg[d] = 0.0
                else:
                    next_seg[d] += ld_val
            running_resets = next_resets
            running_seg = next_seg
            u_tile.append(u_t)
            v_tilde_tile.append(v_tilde_t)
            reset_tile.append(running_resets)
            seg_tile.append(running_seg)

        # Strictly lower-triangular decayed Gram matrix A[t][j] for j < t.
        gram_a: list[list[float]] = [[0.0] * tile_len for _ in range(tile_len)]
        for t in range(1, tile_len):
            u_t = u_tile[t]
            r_t = reset_tile[t]
            s_t = seg_tile[t]
            row_a = gram_a[t]
            for j in range(t):
                u_j = u_tile[j]
                r_j = reset_tile[j]
                s_j = seg_tile[j]
                row_a[j] = math.fsum(
                    0.0
                    if r_t[d] != r_j[d]
                    else u_t[d] * math.exp(s_t[d] - s_j[d]) * u_j[d]
                    for d in range(k_dim)
                )

        # W_0[t][d] = u_t[d] * prod_{s=0..t} exp(log_decay[s][d])
        w0: list[list[float]] = [
            [
                0.0 if reset_tile[t][d] > 0 else u_tile[t][d] * math.exp(seg_tile[t][d])
                for d in range(k_dim)
            ]
            for t in range(tile_len)
        ]

        # Unit lower-triangular forward substitution: (I + A) W_wy = W_0, (I + A) U_wy = V_tilde
        w_wy: list[list[float]] = [[0.0] * k_dim for _ in range(tile_len)]
        u_wy: list[list[float]] = [[0.0] * v_dim for _ in range(tile_len)]
        for t in range(tile_len):
            row_a = gram_a[t]
            for d in range(k_dim):
                acc = math.fsum(row_a[j] * w_wy[j][d] for j in range(t))
                w_wy[t][d] = w0[t][d] - acc
            for m in range(v_dim):
                acc = math.fsum(row_a[j] * u_wy[j][m] for j in range(t))
                u_wy[t][m] = v_tilde_tile[t][m] - acc

        # Z = U_wy - W_wy @ cur
        z_mat: list[list[float]] = [
            [
                u_wy[t][m] - math.fsum(w_wy[t][d] * cur[d][m] for d in range(k_dim))
                for m in range(v_dim)
            ]
            for t in range(tile_len)
        ]

        # K_g[t][d] = u_t[d] * prod_{s=t+1..tile_len-1} exp(log_decay[s][d]),
        # cur = diag(decay_end) cur + K_g^T Z
        r_end = reset_tile[-1]
        s_end = seg_tile[-1]
        decay_end = [
            0.0 if r_end[d] > 0 else math.exp(s_end[d])
            for d in range(k_dim)
        ]
        k_g: list[list[float]] = [
            [
                0.0
                if r_end[d] != reset_tile[t][d]
                else u_tile[t][d] * math.exp(s_end[d] - seg_tile[t][d])
                for d in range(k_dim)
            ]
            for t in range(tile_len)
        ]

        next_state: list[list[float]] = []
        for d in range(k_dim):
            dec_d = decay_end[d]
            cur_row = cur[d]
            next_row = [
                dec_d * cur_row[m] + math.fsum(k_g[t][d] * z_mat[t][m] for t in range(tile_len))
                for m in range(v_dim)
            ]
            next_state.append(next_row)
        cur = next_state

    return cur


def _read_single_head_token(
    state: Sequence[Sequence[float]],
    q: Sequence[float],
    g: Sequence[float],
    o_norm_weight: Sequence[float],
    eps: float,
    tau: float,
) -> list[float]:
    k_dim = len(state)
    v_dim = len(state[0])
    if len(q) != k_dim:
        raise ValueError(f"Query dim {len(q)} != state K={k_dim}")
    if len(g) != v_dim:
        raise ValueError(f"Output gate dim {len(g)} != state V={v_dim}")
    q_norm = _l2norm_1d(q, eps=eps)
    inv_sqrt_k = 1.0 / math.sqrt(k_dim)
    readout = [
        math.fsum(q_norm[d] * float(state[d][m]) for d in range(k_dim)) * inv_sqrt_k
        for m in range(v_dim)
    ]
    return _rms_norm_gated_1d(readout, g, o_norm_weight, eps=eps, tau=tau)


def memory_read_snapshot(
    state: Sequence[Any],
    q: Sequence[Any],
    g: Sequence[Any],
    o_norm_weight: Sequence[float],
    eps: float = DEFAULT_EPS,
    tau: float = DEFAULT_SOFTCAP_TAU,
) -> list[Any]:
    """Snapshot readout: MemTRMSNormGated((L2Norm(Q) @ M) / sqrt(K), g; weight, eps, tau).

    Supports:
    - 1D single-token single-head: state [K, V], q [K], g [V] -> [V]
    - 2D sequence single-head: state [K, V], q [T, K], g [T, V] -> [T, V]
    - 3D sequence multi-head: state [H, K, V] (or [1, H, K, V]), q [T, H, K], g [T, H, V] -> [T, H, V]
    """
    feps = _validate_eps(eps, "memory_read_snapshot")
    ftau = _validate_tau(tau, "memory_read_snapshot")
    if (
        not _is_sequence_node(q)
        or not _is_sequence_node(g)
        or not _is_sequence_node(state)
        or not _is_sequence_node(o_norm_weight)
    ):
        raise ValueError(
            "memory_read_snapshot expects sequence inputs for state, q, g, and o_norm_weight"
        )
    if len(q) == 0 and len(g) == 0:
        return []
    if len(q) == 0 or len(g) == 0:
        raise ValueError(f"q and g outer lengths differ: {len(q)} != {len(g)}")

    q_nested_1 = _is_sequence_node(q[0])
    g_nested_1 = _is_sequence_node(g[0])
    if q_nested_1 != g_nested_1:
        raise ValueError("Rank mismatch between q and g in memory_read_snapshot")

    # 1D: [K] and [V] (K and V may differ!)
    if not q_nested_1:
        _validate_state_2d(state)
        return _read_single_head_token(state, q, g, o_norm_weight, eps=feps, tau=ftau)

    # Rank >= 2: outer dimension is sequence length T, so len(q) must equal len(g).
    if len(q) != len(g):
        raise ValueError(f"q and g outer lengths differ: {len(q)} != {len(g)}")

    q_nested_2 = len(q[0]) > 0 and _is_sequence_node(q[0][0])
    g_nested_2 = len(g[0]) > 0 and _is_sequence_node(g[0][0])
    if q_nested_2 != g_nested_2:
        raise ValueError("Rank mismatch between q and g in memory_read_snapshot")

    # 2D: [T, K] and [T, V]
    if not q_nested_2:
        _validate_state_2d(state)
        return [
            _read_single_head_token(state, q_t, g_t, o_norm_weight, eps=feps, tau=ftau)
            for q_t, g_t in zip(q, g, strict=True)
        ]

    # 3D: [T, H, K]
    # Accept either [H, K, V] or batched [1, H, K, V] state (reject B != 1 cleanly).
    state_3d: Sequence[Any] = state
    if (
        len(state) > 0
        and _is_sequence_node(state[0])
        and len(state[0]) > 0
        and _is_sequence_node(state[0][0])
        and len(state[0][0]) > 0
        and _is_sequence_node(state[0][0][0])
    ):
        if len(state) != 1:
            raise ValueError(
                f"4D batched state in memory_read_snapshot requires batch size 1, got {len(state)}"
            )
        state_3d = state[0]

    num_heads = len(state_3d)
    if num_heads == 0:
        raise ValueError("state must have at least 1 head")
    for h in range(num_heads):
        _validate_state_2d(state_3d[h])

    out_3d: list[list[list[float]]] = []
    for t_idx, (q_step, g_step) in enumerate(zip(q, g, strict=True)):
        if not _is_sequence_node(q_step) or not _is_sequence_node(g_step):
            raise ValueError(f"Expected sequence of heads at t={t_idx}")
        if len(q_step) != num_heads or len(g_step) != num_heads:
            raise ValueError(
                f"Head count mismatch at t={t_idx}: state has H={num_heads}, "
                f"q has {len(q_step)}, g has {len(g_step)}"
            )
        out_3d.append(
            [
                _read_single_head_token(
                    state_3d[h], q_step[h], g_step[h], o_norm_weight, eps=feps, tau=ftau
                )
                for h in range(num_heads)
            ]
        )
    return out_3d


_MIN_SUBNORMAL_F64: Final[float] = 5e-324
_SQRT_MIN_SUBNORMAL_F64: Final[float] = math.sqrt(_MIN_SUBNORMAL_F64)
_DEKKER_SPLIT: Final[float] = 134217729.0  # 2**27 + 1 (exact 26/27-bit binary64 split)
_SQRT2: Final[float] = math.sqrt(2.0)
_LN2: Final[float] = math.log(2.0)
# 3-part Cody-Waite split of ln(2) (>122 bits accurate; k*_LN2_HI and k*_LN2_MID are
# bit-exact in float64 for |k| <= 2**20 = 1,048,576).
_LN2_HI: Final[float] = 0.6931471806019545  # 0x1.62e42ff000000p-1
_LN2_MID: Final[float] = -4.200915072890502e-11  # -0x1.718432a200000p-35
_LN2_LO: Final[float] = 2.0941744292700725e-21  # 0x1.3c7673007e5edp-69


def _hybrid_bisect_mid(lo: float, hi: float) -> float | None:
    """Overflow/underflow-safe geometric+linear bisection midpoint on [lo, hi]."""
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or lo >= hi:
        return None
    if lo == 0.0:
        if hi <= _MIN_SUBNORMAL_F64:
            return None
        mid = math.sqrt(hi) * _SQRT_MIN_SUBNORMAL_F64
        if mid <= 0.0 or mid >= hi:
            mid = 0.5 * hi
    elif hi / lo > 4.0:
        mid = math.sqrt(lo) * math.sqrt(hi)
    else:
        mid = lo + 0.5 * (hi - lo)
    if mid <= lo or mid >= hi:
        return None
    return mid


def _safe_fsum_nonneg(vals: Iterable[float]) -> float:
    """Sum non-negative floats with Shewchuk rounding, mapping overflow to +inf."""
    try:
        return math.fsum(vals)
    except OverflowError:
        return float("inf")


def _safe_mul_div(a: float, b: float, d: float) -> float:
    """Compute (a * b) / d without spurious intermediate overflow or underflow."""
    if math.isnan(a) or math.isnan(b) or math.isnan(d):
        return float("nan")
    sign = math.copysign(1.0, a) * math.copysign(1.0, b) * math.copysign(1.0, d)
    num_zero = a == 0.0 or b == 0.0
    num_inf = math.isinf(a) or math.isinf(b)
    if num_zero and num_inf:
        return float("nan")
    if d == 0.0:
        return float("nan") if num_zero else math.copysign(float("inf"), sign)
    if math.isinf(d):
        return float("nan") if num_inf else math.copysign(0.0, sign)
    if num_zero:
        return math.copysign(0.0, sign)
    if num_inf:
        return math.copysign(float("inf"), sign)
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    md, ed = math.frexp(d)
    q = (ma * mb) / md
    try:
        return math.ldexp(q, ea + eb - ed)
    except OverflowError:
        return math.copysign(float("inf"), q)


def _safe_div_sq(num: float, r: float) -> float:
    """Compute num / (r * r) for finite num >= 0 and r >= 0 without r*r underflow/overflow."""
    if num == 0.0:
        return 0.0 if r > 0.0 else float("nan")
    if r == 0.0:
        return float("inf")
    mn, en = math.frexp(num)
    mr, er = math.frexp(r)
    try:
        return math.ldexp(mn / (mr * mr), en - 2 * er)
    except OverflowError:
        return float("inf")


def _safe_mul_sq(r: float, t: float) -> float:
    """Compute (r * r) * t for finite r >= 0 and t >= 0 without intermediate r*r underflow."""
    if r == 0.0 or t == 0.0:
        return 0.0
    mr, er = math.frexp(r)
    mt, et = math.frexp(t)
    try:
        return math.ldexp((mr * mr) * mt, 2 * er + et)
    except OverflowError:
        return float("inf")


def _safe_div_prod(num: float, a: float, b: float) -> float:
    """Compute num / (a * b) for finite num and positive finite a, b without underflow."""
    if num == 0.0:
        return 0.0
    mn, en = math.frexp(num)
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    q = mn / (ma * mb)
    try:
        return math.ldexp(q, en - ea - eb)
    except OverflowError:
        return math.copysign(float("inf"), q)


def _safe_div_prod_sq(num: float, a: float, r: float, b: float) -> float:
    """Compute num / (a * r * r * b) for finite num and positive finite a, r, b."""
    if num == 0.0:
        return 0.0
    mn, en = math.frexp(num)
    ma, ea = math.frexp(a)
    mr, er = math.frexp(r)
    mb, eb = math.frexp(b)
    q = mn / ((ma * mb) * (mr * mr))
    try:
        return math.ldexp(q, en - ea - eb - 2 * er)
    except OverflowError:
        return math.copysign(float("inf"), q)


def _safe_mul3_div_sq(a: float, b: float, c: float, denom: float) -> float:
    """Compute (a * b * c) / (denom * denom) for finite a, b, c >= 0 and denom > 0."""
    if a == 0.0 or b == 0.0 or c == 0.0:
        return 0.0
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    mc, ec = math.frexp(c)
    md, ed = math.frexp(denom)
    q = ((ma * mb) * mc) / (md * md)
    try:
        return math.ldexp(q, ea + eb + ec - 2 * ed)
    except OverflowError:
        return float("inf")


def _exp_frexp(ld: float) -> tuple[float, int]:
    """Represent exp(ld) as normalized (m, e) with m in [0.5, 1.0) without underflow."""
    if ld < -10000.0:
        return 0.0, 0
    if ld >= -708.0:
        return math.frexp(math.exp(ld))
    k = round(ld / _LN2)
    r = ((ld - k * _LN2_HI) - k * _LN2_MID) - k * _LN2_LO
    m, e = math.frexp(math.exp(r))
    return m, e + k


def _pair_mul(m1: float, e1: int, m2: float, e2: int) -> tuple[float, int]:
    """Multiply two normalized non-negative (m, e) pairs."""
    if m1 == 0.0 or m2 == 0.0:
        return 0.0, 0
    m, e_adj = math.frexp(m1 * m2)
    return m, e1 + e2 + e_adj


def _pair_mul3(
    m1: float, e1: int, m2: float, e2: int, m3: float, e3: int
) -> tuple[float, int]:
    """Multiply three normalized non-negative (m, e) pairs."""
    if m1 == 0.0 or m2 == 0.0 or m3 == 0.0:
        return 0.0, 0
    m, e_adj = math.frexp((m1 * m2) * m3)
    return m, e1 + e2 + e3 + e_adj


def _pair_mul_to_float(m1: float, e1: int, m2: float, e2: int) -> float:
    """Convert product of two normalized non-negative (m, e) pairs to float64."""
    if m1 == 0.0 or m2 == 0.0:
        return 0.0
    try:
        return math.ldexp(m1 * m2, e1 + e2)
    except OverflowError:
        return float("inf")


def _pair_mul3_to_float(
    m1: float, e1: int, m2: float, e2: int, m3: float, e3: int
) -> float:
    """Convert product of three normalized non-negative (m, e) pairs to float64."""
    if m1 == 0.0 or m2 == 0.0 or m3 == 0.0:
        return 0.0
    try:
        return math.ldexp((m1 * m2) * m3, e1 + e2 + e3)
    except OverflowError:
        return float("inf")


def _pair_div_to_float(m1: float, e1: int, m2: float, e2: int) -> float:
    """Convert ratio (m1 * 2^e1) / (m2 * 2^e2) for m2 > 0 to float64."""
    if m1 == 0.0:
        return 0.0
    try:
        return math.ldexp(m1 / m2, e1 - e2)
    except OverflowError:
        return float("inf")


def _pair_mul_float_to_float(m1: float, e1: int, x: float) -> float:
    """Convert (m1 * 2^e1) * x for finite x >= 0 to float64."""
    if m1 == 0.0 or x == 0.0:
        return 0.0
    mx, ex = math.frexp(x)
    try:
        return math.ldexp(m1 * mx, e1 + ex)
    except OverflowError:
        return float("inf")


def _pair_mul3_div_to_float(
    m1: float,
    e1: int,
    m2: float,
    e2: int,
    m3: float,
    e3: int,
    md: float,
    ed: int,
) -> float:
    """Convert ((m1 * 2^e1) * (m2 * 2^e2) * (m3 * 2^e3)) / (md * 2^ed) to float64."""
    if m1 == 0.0 or m2 == 0.0 or m3 == 0.0:
        return 0.0
    q = ((m1 * m2) * m3) / md
    try:
        return math.ldexp(q, e1 + e2 + e3 - ed)
    except OverflowError:
        return float("inf")


def _compute_u_norm_and_c(u: list[float]) -> tuple[float, float, float, float, int]:
    """Compute (u_norm, u_norm_sq, c = ||u||_2^2 - 2, m_sc, e_sc) for finite u.

    Uses Veltkamp-Dekker error-free squaring + Shewchuk math.fsum near ||u||_2 = sqrt(2)
    so c has zero sign flips and <= 0.5 ULP accuracy, and normalized (m_sc, e_sc) for
    sqrt(c) when u_norm >= 1e100 (even if math.hypot(*u) overflows to inf).
    """
    u_max = max(abs(x) for x in u)
    if u_max == 0.0:
        return 0.0, 0.0, -2.0, 0.0, 0

    u_norm = math.hypot(*u)
    if not math.isfinite(u_norm) or u_norm >= 1e100:
        s_u = math.hypot(*(x / u_max for x in u))
        m_um, e_um = math.frexp(u_max)
        m_su, e_su = math.frexp(s_u)
        m_sc, e_sc = _pair_mul(m_um, e_um, m_su, e_su)
        u_norm_sq = _pair_mul_to_float(m_sc, e_sc, m_sc, e_sc)
        return u_norm, u_norm_sq, u_norm_sq, m_sc, e_sc

    if u_norm < 0.5:
        u_norm_sq = u_norm * u_norm
        return u_norm, u_norm_sq, u_norm_sq - 2.0, 0.0, 0

    if u_norm <= 4.0:
        sq_terms: list[float] = []
        for x in u:
            p = x * x
            sq_terms.append(p)
            if abs(x) >= 1e-140:
                cx = _DEKKER_SPLIT * x
                x_hi = cx - (cx - x)
                x_lo = x - x_hi
                err = ((x_hi * x_hi - p) + 2.0 * x_hi * x_lo) + x_lo * x_lo
                if err != 0.0:
                    sq_terms.append(err)
        u_norm_sq = math.fsum(sq_terms)
        c_val = math.fsum([-2.0, *sq_terms])
        if c_val > 0.0:
            m_sc, e_sc = math.frexp(math.sqrt(c_val))
        else:
            m_sc, e_sc = 0.0, 0
        return u_norm, u_norm_sq, c_val, m_sc, e_sc

    u_norm_sq = u_norm * u_norm
    c_val = (u_norm - _SQRT2) * (u_norm + _SQRT2)
    m_sc, e_sc = math.frexp(math.sqrt(c_val))
    return u_norm, u_norm_sq, c_val, m_sc, e_sc


def _solve_c_pos_operator_norm(
    u: list[float],
    ld_vals: list[float],
    m_sc: float,
    e_sc: int,
    bisect_iters: int,
) -> float:
    """Compute exact ||(I - u u^T) D||_2 when c = ||u||_2^2 - 2 > 0 via column-norm scaling."""
    k_dim = len(u)
    d_pairs = [_exp_frexp(ld) for ld in ld_vals]
    u_pairs = [(0.0, 0) if x == 0.0 else math.frexp(abs(x)) for x in u]

    # Exact scaled column norms col_i = d_i * hypot(1, sqrt(c) * |u_i|) in (m, e) form.
    m_sa = 0.0
    e_sa = 0
    for i in range(k_dim):
        m_di, e_di = d_pairs[i]
        if m_di == 0.0:
            continue
        m_ui, e_ui = u_pairs[i]
        if m_ui == 0.0:
            m_ci, e_ci = m_di, e_di
        else:
            r_i = _pair_mul_to_float(m_sc, e_sc, m_ui, e_ui)
            if r_i <= 1e150:
                m_f, e_f = math.frexp(math.hypot(1.0, r_i))
                m_ci, e_ci = _pair_mul(m_di, e_di, m_f, e_f)
            else:
                m_ci, e_ci = _pair_mul3(m_sc, e_sc, m_di, e_di, m_ui, e_ui)
        if m_sa == 0.0 or e_ci > e_sa or (e_ci == e_sa and m_ci > m_sa):
            m_sa, e_sa = m_ci, e_ci

    if m_sa == 0.0:
        return 0.0
    if e_sa >= 1025:
        # scale_a >= 0.5 * 2^1025 = 2^1024 > sys.float_info.max, and ||A||_2 >= scale_a.
        return float("inf")

    deflated_max = 0.0
    basis_lb = 0.0
    groups: dict[float, list[float]] = {}
    for i in range(k_dim):
        m_di, e_di = d_pairs[i]
        if m_di == 0.0:
            continue
        d_hat = _pair_div_to_float(m_di, e_di, m_sa, e_sa)
        a_val = d_hat * d_hat
        m_ui, e_ui = u_pairs[i]
        w_hat = _pair_mul3_div_to_float(m_sc, e_sc, m_di, e_di, m_ui, e_ui, m_sa, e_sa)
        diag_entry = a_val + w_hat * w_hat
        if diag_entry > basis_lb:
            basis_lb = diag_entry
        if w_hat == 0.0:
            if a_val > deflated_max:
                deflated_max = a_val
        else:
            # Always keep a_val == 0.0 when w_hat > 0.0 so rank-1 coherence is preserved.
            groups.setdefault(a_val, []).append(w_hat)

    alphas: list[float] = []
    weights: list[float] = []
    for a_val in sorted(groups.keys()):
        vals = groups[a_val]
        if len(vals) >= 2 and a_val > deflated_max:
            deflated_max = a_val
        h_g = math.hypot(*vals)
        w_g = h_g * h_g
        if w_g == 0.0:
            if a_val > deflated_max:
                deflated_max = a_val
        else:
            alphas.append(a_val)
            weights.append(w_g)

    r = len(alphas)
    if r == 0:
        red_max = 0.0
    elif r == 1:
        red_max = alphas[0] + weights[0]
    else:
        a_last = alphas[-1]
        sum_w = _safe_fsum_nonneg(weights)
        lo = weights[-1]
        hi = sum_w
        for _ in range(bisect_iters):
            mid = _hybrid_bisect_mid(lo, hi)
            if mid is None:
                break
            lhs = _safe_fsum_nonneg(
                weights[j] / ((a_last - alphas[j]) + mid) for j in range(r)
            )
            if lhs > 1.0:
                lo = mid
            else:
                hi = mid
        red_max = a_last + (lo + 0.5 * (hi - lo))

    mu = max(deflated_max, red_max, basis_lb)
    return _pair_mul_float_to_float(m_sa, e_sa, math.sqrt(mu))


def _solve_c_neg_operator_norm(
    u: list[float],
    d: list[float],
    u_norm: float,
    gamma: float,
    d_max: float,
    bisect_iters: int,
) -> float:
    """Compute exact ||(I - u u^T) D||_2 when c = ||u||_2^2 - 2 < 0 via Form A* scaling."""
    top_idx = -1
    top_count = 0
    for i, di in enumerate(d):
        if di == d_max:
            top_idx = i
            top_count += 1
            if top_count >= 2:
                return d_max
    if u[top_idx] == 0.0:
        return d_max

    k_dim = len(u)
    col_norm: list[float] = [0.0] * k_dim
    for i in range(k_dim):
        di = d[i]
        if di == 0.0:
            continue
        ui = abs(u[i])
        if ui == 0.0:
            col_norm[i] = di
            continue
        diag_part = abs((1.0 - ui) * (1.0 + ui))
        if ui >= 0.5 * u_norm:
            ur_max = 0.0
            for j in range(k_dim):
                if j != i:
                    aj = abs(u[j])
                    if aj > ur_max:
                        ur_max = aj
            if ur_max == 0.0:
                col_norm[i] = min(di, di * min(1.0, diag_part))
                continue
            s_ur = math.hypot(*(u[j] / ur_max for j in range(k_dim) if j != i))
            if diag_part == 0.0:
                m_d, e_d = math.frexp(di)
                m_um, e_um = math.frexp(ur_max)
                m_su, e_su = math.frexp(s_ur)
                col_norm[i] = min(di, _pair_mul3_to_float(m_d, e_d, m_um, e_um, m_su, e_su))
                continue
            u_rest_i = ur_max * s_ur
        else:
            ratio = ui / u_norm
            u_rest_i = u_norm * math.sqrt(max(0.0, (1.0 - ratio) * (1.0 + ratio)))
        factor = min(1.0, math.hypot(diag_part, ui * u_rest_i))
        col_norm[i] = min(di, di * factor)

    scale_a = max(col_norm)
    if scale_a == 0.0:
        return 0.0

    rho = scale_a / d_max
    c_m_hat = col_norm[top_idx] / scale_a
    s_top_s = c_m_hat * c_m_hat

    deflated_max = 0.0
    groups: dict[float, list[float]] = {}
    group_max_d: dict[float, float] = {}
    for j in range(k_dim):
        if j == top_idx:
            continue
        dj = d[j]
        if dj == 0.0:
            continue
        d_hat = dj / scale_a
        a_j = d_hat * d_hat
        q_j = _safe_mul3_div_sq(dj, d_max, abs(u[j]), scale_a)
        if q_j == 0.0:
            if a_j > deflated_max:
                deflated_max = a_j
        else:
            groups.setdefault(a_j, []).append(q_j)
            prev_gd = group_max_d.get(a_j, 0.0)
            if dj > prev_gd:
                group_max_d[a_j] = dj

    alphas: list[float] = []
    weights: list[float] = []
    alpha_ds: list[float] = []
    for a_val in sorted(groups.keys()):
        vals = groups[a_val]
        if len(vals) >= 2 and a_val > deflated_max:
            deflated_max = a_val
        h_g = math.hypot(*vals)
        w_g = h_g * h_g
        if w_g == 0.0:
            if a_val > deflated_max:
                deflated_max = a_val
        else:
            alphas.append(a_val)
            weights.append(w_g)
            alpha_ds.append(group_max_d[a_val])

    r = len(alphas)
    if r == 0:
        mu = max(deflated_max, s_top_s, 1.0)
        return min(d_max, scale_a * math.sqrt(mu))

    a_prev = alphas[-1]
    d_prev = alpha_ds[-1]
    # Sterbenz-exact span_d = 1 - (d_prev / d_max)^2 in [2^-53, 1.0].
    span_d = ((d_max - d_prev) / d_max) * (1.0 + d_prev / d_max)
    t_pole = _safe_div_sq(span_d, rho)
    t_hi = min(t_pole, (float(k_dim) + 1.0) - a_prev)

    um = abs(u[top_idx])
    gamma_um2 = gamma * (um * um)
    use_direct_span = gamma_um2 <= 0.5
    if use_direct_span:
        span_minus_gum2 = span_d - gamma_um2
        s_top_minus_prev = 0.0
    else:
        span_minus_gum2 = 0.0
        d_prev_hat = d_prev / scale_a
        s_top_minus_prev = (c_m_hat - d_prev_hat) * (c_m_hat + d_prev_hat)

    lo = 0.0
    hi = t_hi
    for _ in range(bisect_iters):
        mid = _hybrid_bisect_mid(lo, hi)
        if mid is None:
            break
        rho_sq_mid = _safe_mul_sq(rho, mid)
        denom_inner = span_d - rho_sq_mid
        if denom_inner <= 0.0:
            hi = mid
            continue
        if use_direct_span:
            num = span_minus_gum2 - rho_sq_mid
            first_term = _safe_div_prod_sq(num, gamma, rho, denom_inner)
        else:
            num = s_top_minus_prev - mid
            first_term = _safe_div_prod(num, gamma, denom_inner)
        tail_sum = _safe_fsum_nonneg(
            weights[g] / ((a_prev - alphas[g]) + mid) for g in range(r)
        )
        if first_term + tail_sum > 0.0:
            lo = mid
        else:
            hi = mid

    red_max = a_prev + (lo + 0.5 * (hi - lo))
    mu = max(deflated_max, red_max, 1.0)
    return min(d_max, scale_a * math.sqrt(mu))


def spectral_norm_bound_check(
    u_vec: Sequence[float],
    log_decay: Sequence[float] | None = None,
    power_iters: int = 64,
) -> dict[str, Any]:
    """Verify exact spectral non-expansiveness of Stable GDN-2 transition (I - u^T u) D."""
    if not _is_sequence_node(u_vec) or len(u_vec) == 0:
        raise ValueError("u_vec must be a non-empty 1D sequence of floats")
    if not _is_strict_int(power_iters) or power_iters < 1:
        raise ValueError(f"power_iters must be an integer >= 1, got {power_iters!r}")

    u: list[float] = []
    for x in u_vec:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"u_vec elements must be real numbers (not bool), got {x!r}")
        try:
            fx = float(x)
        except OverflowError as exc:
            raise ValueError(f"u_vec element overflows float64: {x!r}") from exc
        if math.isnan(fx):
            raise ValueError("u_vec must not contain NaN")
        u.append(fx)
    k_dim = len(u)

    ld_vals: list[float]
    d: list[float]
    if log_decay is not None:
        if not _is_sequence_node(log_decay) or len(log_decay) != k_dim:
            raise ValueError(f"log_decay must be a sequence of length {k_dim}")
        ld_vals = []
        d = []
        for ld_raw in log_decay:
            if isinstance(ld_raw, bool) or not isinstance(ld_raw, (int, float)):
                raise ValueError(
                    f"log_decay elements must be real numbers (not bool), got {ld_raw!r}"
                )
            try:
                ld = float(ld_raw)
            except OverflowError:
                ld = float("inf") if ld_raw > 0 else float("-inf")
            if math.isnan(ld):
                raise ValueError("log_decay must not contain NaN")
            ld_vals.append(ld)
            try:
                d.append(math.exp(ld))
            except OverflowError:
                d.append(float("inf"))
    else:
        ld_vals = [0.0] * k_dim
        d = [1.0] * k_dim

    u_all_finite = all(math.isfinite(x) for x in u)
    if u_all_finite:
        u_norm, u_norm_sq, c_val, m_sc, e_sc = _compute_u_norm_and_c(u)
    else:
        u_norm = float("inf")
        u_norm_sq = float("inf")
        c_val = float("inf")
        m_sc, e_sc = 0.0, 0

    if not u_all_finite:
        erase_norm = float("inf")
    elif k_dim == 1:
        u0 = abs(u[0])
        erase_norm = abs((1.0 - u0) * (1.0 + u0)) if u0 < 1e100 else u_norm_sq
    elif c_val <= 0.0:
        erase_norm = 1.0
    elif math.isfinite(c_val):
        erase_norm = 1.0 + c_val
    else:
        erase_norm = float("inf")

    decay_norm = max(d)
    is_psd_erase = math.isfinite(u_norm_sq) and (u_norm_sq <= 1.0 + 1e-12)

    if not math.isfinite(decay_norm):
        return {
            "u_norm_sq": u_norm_sq,
            "erase_operator_norm": erase_norm,
            "decay_operator_norm": float("inf"),
            "contraction_upper_bound": float("inf"),
            "exact_step_operator_norm": float("inf"),
            "spectral_norm": float("inf"),
            "is_psd_erase": is_psd_erase,
            "is_non_expansive": False,
            "stable": False,
        }

    if not u_all_finite:
        if all(ld == float("-inf") for ld in ld_vals):
            return {
                "u_norm_sq": u_norm_sq,
                "erase_operator_norm": erase_norm,
                "decay_operator_norm": 0.0,
                "contraction_upper_bound": 0.0,
                "exact_step_operator_norm": 0.0,
                "spectral_norm": 0.0,
                "is_psd_erase": False,
                "is_non_expansive": True,
                "stable": True,
            }
        return {
            "u_norm_sq": u_norm_sq,
            "erase_operator_norm": erase_norm,
            "decay_operator_norm": decay_norm,
            "contraction_upper_bound": float("inf"),
            "exact_step_operator_norm": float("inf"),
            "spectral_norm": float("inf"),
            "is_psd_erase": False,
            "is_non_expansive": False,
            "stable": False,
        }

    max_ld = max(ld_vals)
    m_dmax, e_dmax = _exp_frexp(max_ld)
    if m_dmax == 0.0:
        return {
            "u_norm_sq": u_norm_sq,
            "erase_operator_norm": erase_norm,
            "decay_operator_norm": 0.0,
            "contraction_upper_bound": 0.0,
            "exact_step_operator_norm": 0.0,
            "spectral_norm": 0.0,
            "is_psd_erase": is_psd_erase,
            "is_non_expansive": True,
            "stable": True,
        }

    if math.isfinite(erase_norm):
        m_er, e_er = math.frexp(erase_norm)
        upper_bound = _pair_mul_to_float(m_er, e_er, m_dmax, e_dmax)
    else:
        m_er, e_er = _pair_mul(m_sc, e_sc, m_sc, e_sc)
        upper_bound = _pair_mul_to_float(m_er, e_er, m_dmax, e_dmax)

    if k_dim == 1:
        u0 = abs(u[0])
        if u0 < 1e100:
            erase_0 = abs((1.0 - u0) * (1.0 + u0))
            if erase_0 == 0.0:
                exact_norm = 0.0
            else:
                m_e0, e_e0 = math.frexp(erase_0)
                exact_norm = _pair_mul_to_float(m_e0, e_e0, m_dmax, e_dmax)
        else:
            m_u0, e_u0 = math.frexp(u0)
            exact_norm = _pair_mul3_to_float(m_u0, e_u0, m_u0, e_u0, m_dmax, e_dmax)
    elif log_decay is None:
        exact_norm = erase_norm
    elif c_val == 0.0:
        exact_norm = decay_norm
    elif c_val > 0.0:
        exact_norm = _solve_c_pos_operator_norm(
            u, ld_vals, m_sc, e_sc, bisect_iters=max(power_iters, 160)
        )
    elif decay_norm == 0.0:
        exact_norm = 0.0
    else:
        exact_norm = _solve_c_neg_operator_norm(
            u,
            d,
            u_norm=u_norm,
            gamma=-c_val,
            d_max=decay_norm,
            bisect_iters=max(power_iters, 160),
        )

    if exact_norm > upper_bound:
        upper_bound = exact_norm

    is_non_exp = math.isfinite(exact_norm) and (exact_norm <= 1.0 + 1e-9)
    return {
        "u_norm_sq": u_norm_sq,
        "erase_operator_norm": erase_norm,
        "decay_operator_norm": decay_norm,
        "contraction_upper_bound": upper_bound,
        "exact_step_operator_norm": exact_norm,
        "spectral_norm": exact_norm,
        "is_psd_erase": is_psd_erase,
        "is_non_expansive": is_non_exp,
        "stable": is_non_exp,
    }


def compute_decay_bias_init(
    num_heads: int,
    head_dim: int,
    half_life_min: float = 2048.0,
    half_life_max: float = 32768.0,
    seed: int = 42,
) -> list[float]:
    """Appendix B.2 log-uniform half-life decay bias initialization.

    Samples tau_{1/2} ~ LogUniform([half_life_min, half_life_max]) independently for each
    of `num_heads * head_dim` key channels and returns b_lambda = inv_softplus(ln(2) / tau).
    """
    if not _is_strict_int(num_heads) or num_heads < 1:
        raise ValueError(f"num_heads must be an integer >= 1, got {num_heads!r}")
    if not _is_strict_int(head_dim) or head_dim < 1:
        raise ValueError(f"head_dim must be an integer >= 1, got {head_dim!r}")
    if (
        isinstance(half_life_min, bool)
        or isinstance(half_life_max, bool)
        or not isinstance(half_life_min, (int, float))
        or not isinstance(half_life_max, (int, float))
    ):
        raise ValueError("half_life_min and half_life_max must be finite positive numbers")
    try:
        hl_min = float(half_life_min)
        hl_max = float(half_life_max)
    except OverflowError as exc:
        raise ValueError(
            f"half_life_min and half_life_max must be finite and > 0, got ({half_life_min!r}, {half_life_max!r})"
        ) from exc
    if not math.isfinite(hl_min) or not math.isfinite(hl_max) or hl_min <= 0.0 or hl_max <= 0.0:
        raise ValueError(
            f"half_life_min and half_life_max must be finite and > 0, got ({hl_min}, {hl_max})"
        )
    if hl_min > hl_max:
        raise ValueError(f"half_life_min ({hl_min}) cannot exceed half_life_max ({hl_max})")

    rng = random.Random(seed)
    log_min = math.log(hl_min)
    log_max = math.log(hl_max)
    ln2 = math.log(2.0)

    total = num_heads * head_dim
    biases: list[float] = []
    for _ in range(total):
        tau_half = hl_min if log_min == log_max else math.exp(rng.uniform(log_min, log_max))
        biases.append(inv_softplus(ln2 / tau_half))
    return biases


def stable_gdn2_step_backward(
    state: Sequence[Sequence[float]],
    k: Sequence[float],
    v: Sequence[float],
    erase_logits: Sequence[float],
    write_logits: Sequence[float],
    log_decay: Sequence[float],
    grad_next_state: Sequence[Sequence[float]],
    eps: float = DEFAULT_EPS,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Exact analytical reverse-mode oracle for `stable_gdn2_step`."""
    feps = _validate_eps(eps, "stable_gdn2_step_backward")
    k_dim, v_dim, mat = _validate_state_2d(state)
    gk_dim, gv_dim, g_next = _validate_state_2d(grad_next_state)
    if gk_dim != k_dim or gv_dim != v_dim:
        raise ValueError("grad_next_state shape must match state shape")
    if len(k) != k_dim or len(erase_logits) != k_dim or len(log_decay) != k_dim:
        raise ValueError(
            f"Key-dimension mismatch: state has K={k_dim}, got len(k)={len(k)}, "
            f"len(erase_logits)={len(erase_logits)}, len(log_decay)={len(log_decay)}"
        )
    if len(v) != v_dim or len(write_logits) != v_dim:
        raise ValueError(
            f"Value-dimension mismatch: state has V={v_dim}, got len(v)={len(v)}, "
            f"len(write_logits)={len(write_logits)}"
        )

    kf = [float(x) for x in k]
    vf = [float(x) for x in v]
    ef = [float(x) for x in erase_logits]
    wf = [float(x) for x in write_logits]
    ldf = [float(x) for x in log_decay]

    k_sq = math.fsum(x * x for x in kf) + feps
    inv_k = 0.0 if k_sq == 0.0 else 1.0 / math.sqrt(k_sq)
    k_norm = [x * inv_k for x in kf]
    sqrt_beta = [math.exp(0.5 * logsigmoid(e)) for e in ef]
    u = [sqrt_beta[d] * k_norm[d] for d in range(k_dim)]
    w_sig = [sigmoid(w) for w in wf]
    v_tilde = [w_sig[m] * vf[m] for m in range(v_dim)]
    decays = [math.exp(ld) for ld in ldf]

    dm = [[decays[d] * mat[d][m] for m in range(v_dim)] for d in range(k_dim)]
    u_dm = [math.fsum(u[d] * dm[d][m] for d in range(k_dim)) for m in range(v_dim)]
    z = [v_tilde[m] - u_dm[m] for m in range(v_dim)]
    next_state = [[dm[d][m] + u[d] * z[m] for m in range(v_dim)] for d in range(k_dim)]

    grad_z = [math.fsum(g_next[d][m] * u[d] for d in range(k_dim)) for m in range(v_dim)]
    grad_dm = [
        [g_next[d][m] - u[d] * grad_z[m] for m in range(v_dim)]
        for d in range(k_dim)
    ]
    grad_u = [
        math.fsum(g_next[d][m] * z[m] - grad_z[m] * dm[d][m] for m in range(v_dim))
        for d in range(k_dim)
    ]
    grad_state = [
        [decays[d] * grad_dm[d][m] for m in range(v_dim)]
        for d in range(k_dim)
    ]
    grad_log_decay = [
        math.fsum(dm[d][m] * grad_dm[d][m] for m in range(v_dim))
        for d in range(k_dim)
    ]
    grad_v = [w_sig[m] * grad_z[m] for m in range(v_dim)]
    grad_write_logits = [
        grad_z[m] * vf[m] * w_sig[m] * sigmoid(-wf[m]) for m in range(v_dim)
    ]
    grad_erase_logits = [
        grad_u[d] * k_norm[d] * 0.5 * sqrt_beta[d] * sigmoid(-ef[d])
        for d in range(k_dim)
    ]
    grad_k_norm = [grad_u[d] * sqrt_beta[d] for d in range(k_dim)]
    dot_kn = math.fsum(grad_k_norm[d] * k_norm[d] for d in range(k_dim))
    grad_k = [inv_k * (grad_k_norm[d] - k_norm[d] * dot_kn) for d in range(k_dim)]

    grads = {
        "state": grad_state,
        "k": grad_k,
        "v": grad_v,
        "erase_logits": grad_erase_logits,
        "write_logits": grad_write_logits,
        "log_decay": grad_log_decay,
    }
    return next_state, grads


def memory_read_snapshot_backward(
    state: Sequence[Sequence[float]],
    q: Sequence[float],
    g: Sequence[float],
    o_norm_weight: Sequence[float],
    grad_out: Sequence[float],
    eps: float = DEFAULT_EPS,
    tau: float = DEFAULT_SOFTCAP_TAU,
) -> tuple[list[float], dict[str, Any]]:
    """Exact analytical reverse-mode oracle for single-head 1D `memory_read_snapshot`."""
    feps = _validate_eps(eps, "memory_read_snapshot_backward")
    ftau = _validate_tau(tau, "memory_read_snapshot_backward")
    k_dim, v_dim, mat = _validate_state_2d(state)
    if len(q) != k_dim or len(g) != v_dim or len(o_norm_weight) != v_dim or len(grad_out) != v_dim:
        raise ValueError("Shape mismatch in memory_read_snapshot_backward")

    qf = [float(x) for x in q]
    gf = [float(x) for x in g]
    wf = [float(x) for x in o_norm_weight]
    go = [float(x) for x in grad_out]

    q_sq = math.fsum(x * x for x in qf) + feps
    inv_q = 0.0 if q_sq == 0.0 else 1.0 / math.sqrt(q_sq)
    q_norm = [x * inv_q for x in qf]
    scale = 1.0 / math.sqrt(k_dim)
    r = [
        scale * math.fsum(q_norm[d] * mat[d][m] for d in range(k_dim))
        for m in range(v_dim)
    ]
    r_ms = math.fsum(x * x for x in r) / v_dim + feps
    inv_rms = 0.0 if r_ms == 0.0 else 1.0 / math.sqrt(r_ms)
    r_norm = [x * inv_rms for x in r]
    silu_g = [silu(x) for x in gf]
    tanh_s = [math.tanh(s / ftau) for s in silu_g]
    gate = [ftau * t for t in tanh_s]
    out = [r_norm[m] * wf[m] * gate[m] for m in range(v_dim)]

    grad_weight = [go[m] * r_norm[m] * gate[m] for m in range(v_dim)]
    grad_r_norm = [go[m] * wf[m] * gate[m] for m in range(v_dim)]
    grad_gate = [go[m] * r_norm[m] * wf[m] for m in range(v_dim)]
    grad_g = [
        grad_gate[m] * (1.0 - tanh_s[m] * tanh_s[m]) * _silu_grad(gf[m])
        for m in range(v_dim)
    ]
    dot_r = math.fsum(grad_r_norm[m] * r_norm[m] for m in range(v_dim))
    grad_r = [inv_rms * (grad_r_norm[m] - (r_norm[m] / v_dim) * dot_r) for m in range(v_dim)]
    grad_state = [
        [scale * q_norm[d] * grad_r[m] for m in range(v_dim)]
        for d in range(k_dim)
    ]
    grad_q_norm = [
        scale * math.fsum(mat[d][m] * grad_r[m] for m in range(v_dim))
        for d in range(k_dim)
    ]
    dot_q = math.fsum(grad_q_norm[d] * q_norm[d] for d in range(k_dim))
    grad_q = [inv_q * (grad_q_norm[d] - q_norm[d] * dot_q) for d in range(k_dim)]

    grads = {
        "state": grad_state,
        "q": grad_q,
        "g": grad_g,
        "o_norm_weight": grad_weight,
    }
    return out, grads


def _deep_copy_nested(obj: Any, label: str = "inputs") -> Any:
    if _is_sequence_node(obj):
        return [_deep_copy_nested(item, f"{label}[{idx}]") for idx, item in enumerate(obj)]
    return _validate_real_scalar(obj, label)


def _validate_nested_grad_structure(ref_node: Any, grad_node: Any, label: str) -> Any:
    ref_is_seq = _is_sequence_node(ref_node)
    grad_is_seq = _is_sequence_node(grad_node)
    if ref_is_seq != grad_is_seq:
        raise ValueError(
            f"Structure mismatch at {label}: input is "
            f"{'sequence' if ref_is_seq else 'scalar'}, "
            f"analytical_grads is {'sequence' if grad_is_seq else 'scalar'}"
        )
    if ref_is_seq:
        if len(grad_node) != len(ref_node):
            raise ValueError(
                f"Length mismatch at {label}: expected {len(ref_node)}, got {len(grad_node)}"
            )
        return [
            _validate_nested_grad_structure(ref_item, grad_item, f"{label}[{idx}]")
            for idx, (ref_item, grad_item) in enumerate(zip(ref_node, grad_node, strict=True))
        ]
    return _validate_real_scalar(grad_node, label)


def _iter_leaf_paths(obj: Any, prefix: tuple[int, ...] = ()) -> list[tuple[int, ...]]:
    if _is_sequence_node(obj):
        paths: list[tuple[int, ...]] = []
        for idx, item in enumerate(obj):
            paths.extend(_iter_leaf_paths(item, (*prefix, idx)))
        return paths
    return [prefix]


def _get_at_path(obj: Any, path: tuple[int, ...]) -> float:
    cur = obj
    for idx in path:
        cur = cur[idx]
    return float(cur)


def _set_at_path(obj: Any, path: tuple[int, ...], value: float) -> Any:
    if len(path) == 0:
        return value
    cur = obj
    for idx in path[:-1]:
        cur = cur[idx]
    cur[path[-1]] = value
    return obj


def _validate_gradcheck_param(value: float, name: str, *, strictly_positive: bool) -> float:
    cond = "> 0" if strictly_positive else ">= 0"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite and {cond}, got {value!r}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite and {cond}, got {value!r}") from exc
    if not math.isfinite(fval) or (fval <= 0.0 if strictly_positive else fval < 0.0):
        raise ValueError(f"{name} must be finite and {cond}, got {value!r}")
    return fval


def finite_difference_gradcheck(
    fn: Callable[..., float],
    inputs: Sequence[Any],
    analytical_grads: Sequence[Any] | None = None,
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Central finite-difference gradient checker over arbitrary nested float lists/scalars."""
    feps = _validate_gradcheck_param(eps, "eps", strictly_positive=True)
    two_eps = 2.0 * feps
    if not math.isfinite(two_eps):
        raise ValueError(
            f"eps is too large for central difference (2 * eps overflows float64): {eps!r}"
        )
    fatol = _validate_gradcheck_param(atol, "atol", strictly_positive=False)
    frtol = _validate_gradcheck_param(rtol, "rtol", strictly_positive=False)
    if not _is_sequence_node(inputs):
        raise ValueError(f"inputs must be a sequence, got {type(inputs).__name__}")
    base_inputs = [_deep_copy_nested(inp, f"inputs[{idx}]") for idx, inp in enumerate(inputs)]
    numerical_grads: list[Any] = []
    checked = 0
    max_abs_err = 0.0
    max_rel_err = 0.0
    all_passed = True

    norm_analytical_grads: list[Any] | None = None
    if analytical_grads is not None:
        if not _is_sequence_node(analytical_grads):
            raise ValueError(
                f"analytical_grads must be a sequence or None, got {type(analytical_grads).__name__}"
            )
        if len(analytical_grads) != len(base_inputs):
            raise ValueError(
                f"analytical_grads length ({len(analytical_grads)}) != inputs length ({len(base_inputs)})"
            )
        norm_analytical_grads = [
            _validate_nested_grad_structure(
                base_inputs[idx], analytical_grads[idx], f"analytical_grads[{idx}]"
            )
            for idx in range(len(base_inputs))
        ]

    for arg_idx, arg_val in enumerate(base_inputs):
        paths = _iter_leaf_paths(arg_val)
        num_grad = _deep_copy_nested(arg_val)
        for path in paths:
            orig = _get_at_path(arg_val, path)
            x_plus = orig + feps
            x_minus = orig - feps
            plus_args = list(base_inputs)
            minus_args = list(base_inputs)
            plus_copy = _deep_copy_nested(arg_val)
            minus_copy = _deep_copy_nested(arg_val)
            plus_args[arg_idx] = _set_at_path(plus_copy, path, x_plus)
            minus_args[arg_idx] = _set_at_path(minus_copy, path, x_minus)
            f_plus = _validate_real_scalar(fn(*plus_args), "fn(*plus_args)")
            f_minus = _validate_real_scalar(fn(*minus_args), "fn(*minus_args)")
            fd = (f_plus - f_minus) / two_eps
            num_grad = _set_at_path(num_grad, path, fd)
            checked += 1

            fd_finite = (
                math.isfinite(orig)
                and math.isfinite(x_plus)
                and math.isfinite(x_minus)
                and math.isfinite(f_plus)
                and math.isfinite(f_minus)
                and math.isfinite(fd)
            )
            if not fd_finite:
                all_passed = False

            if norm_analytical_grads is not None:
                ana = _get_at_path(norm_analytical_grads[arg_idx], path)
                if not (fd_finite and math.isfinite(ana)):
                    all_passed = False
                    max_abs_err = float("inf")
                    max_rel_err = float("inf")
                else:
                    abs_err = abs(ana - fd)
                    denom = max(abs(ana), abs(fd), 1e-12)
                    rel_err = abs_err / denom
                    if not (math.isfinite(abs_err) and math.isfinite(rel_err)):
                        all_passed = False
                        max_abs_err = float("inf")
                        max_rel_err = float("inf")
                    else:
                        if abs_err > max_abs_err:
                            max_abs_err = abs_err
                        if rel_err > max_rel_err:
                            max_rel_err = rel_err
                        if not (abs_err <= fatol + frtol * max(abs(ana), abs(fd))):
                            all_passed = False

        numerical_grads.append(num_grad)

    return {
        "passed": all_passed,
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "checked_elements": checked,
        "numerical_grads": numerical_grads,
    }


def gradcheck_stable_gdn2_write_read(
    k_dim: int = 4,
    v_dim: int = 4,
    seq_len: int = 3,
    seed: int = 42,
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """End-to-end pure-Python analytical vs central finite-difference gradcheck.

    Verifies full multi-step Stable GDN-2 write -> snapshot read -> linear scalar loss.
    """
    rng = random.Random(seed)
    m0 = [[rng.uniform(-0.5, 0.5) for _ in range(v_dim)] for _ in range(k_dim)]
    k_seq = [[rng.uniform(-1.0, 1.0) for _ in range(k_dim)] for _ in range(seq_len)]
    v_seq = [[rng.uniform(-1.0, 1.0) for _ in range(v_dim)] for _ in range(seq_len)]
    e_seq = [[rng.uniform(-1.5, 1.5) for _ in range(k_dim)] for _ in range(seq_len)]
    w_seq = [[rng.uniform(-1.5, 1.5) for _ in range(v_dim)] for _ in range(seq_len)]
    ld_seq = [[rng.uniform(-0.8, -0.05) for _ in range(k_dim)] for _ in range(seq_len)]
    q = [rng.uniform(-1.0, 1.0) for _ in range(k_dim)]
    g = [rng.uniform(-1.5, 1.5) for _ in range(v_dim)]
    o_norm_weight = [rng.uniform(0.5, 1.5) for _ in range(v_dim)]
    loss_weights = [rng.uniform(-1.0, 1.0) for _ in range(v_dim)]

    # Forward trajectory saving intermediate states
    states: list[list[list[float]]] = [m0]
    for t in range(seq_len):
        states.append(
            stable_gdn2_step(
                states[-1], k_seq[t], v_seq[t], e_seq[t], w_seq[t], ld_seq[t]
            )
        )
    # Analytical backward through read -> write sequence
    _, read_grads = memory_read_snapshot_backward(
        states[-1], q, g, o_norm_weight, loss_weights
    )
    grad_m = read_grads["state"]
    grad_k_seq: list[list[float]] = [[] for _ in range(seq_len)]
    grad_v_seq: list[list[float]] = [[] for _ in range(seq_len)]
    grad_e_seq: list[list[float]] = [[] for _ in range(seq_len)]
    grad_w_seq: list[list[float]] = [[] for _ in range(seq_len)]
    grad_ld_seq: list[list[float]] = [[] for _ in range(seq_len)]

    for t in range(seq_len - 1, -1, -1):
        _, step_grads = stable_gdn2_step_backward(
            states[t], k_seq[t], v_seq[t], e_seq[t], w_seq[t], ld_seq[t], grad_m
        )
        grad_m = step_grads["state"]
        grad_k_seq[t] = step_grads["k"]
        grad_v_seq[t] = step_grads["v"]
        grad_e_seq[t] = step_grads["erase_logits"]
        grad_w_seq[t] = step_grads["write_logits"]
        grad_ld_seq[t] = step_grads["log_decay"]

    def _loss_fn(
        m0_in: Any,
        k_in: Any,
        v_in: Any,
        e_in: Any,
        w_in: Any,
        ld_in: Any,
        q_in: Any,
        g_in: Any,
        weight_in: Any,
    ) -> float:
        final_state = stable_gdn2_chunk_wy(
            m0_in, k_in, v_in, e_in, w_in, ld_in, wy_tile_tokens=max(1, seq_len - 1)
        )
        out = memory_read_snapshot(final_state, q_in, g_in, weight_in)
        return math.fsum(float(out[m]) * loss_weights[m] for m in range(v_dim))

    return finite_difference_gradcheck(
        _loss_fn,
        inputs=[m0, k_seq, v_seq, e_seq, w_seq, ld_seq, q, g, o_norm_weight],
        analytical_grads=[
            grad_m,
            grad_k_seq,
            grad_v_seq,
            grad_e_seq,
            grad_w_seq,
            grad_ld_seq,
            read_grads["q"],
            read_grads["g"],
            read_grads["o_norm_weight"],
        ],
        eps=eps,
        atol=atol,
        rtol=rtol,
    )
