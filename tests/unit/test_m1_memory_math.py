"""Unit tests for M1 Features F3 & F4: Pure-Python Stable GDN-2 Math & Lazy-Import Surface."""

from __future__ import annotations

import decimal
import math
import random
import sys

import pytest

import strataq.memory as memory_pkg
from strataq.memory import block, gdn2
from strataq.memory.reference_math import (
    _hybrid_bisect_mid,
    _safe_mul_div,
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


def _max_abs_diff_2d(a: list[list[float]], b: list[list[float]]) -> float:
    assert len(a) == len(b)
    max_err = 0.0
    for r_a, r_b in zip(a, b, strict=True):
        assert len(r_a) == len(r_b)
        for va, vb in zip(r_a, r_b, strict=True):
            err = abs(va - vb)
            if err > max_err:
                max_err = err
    return max_err


# ---------------------------------------------------------------------------
# 1. Primitives & Extreme Numerical Stability
# ---------------------------------------------------------------------------


def test_l2norm_1d_2d_3d_zero_and_extreme_magnitudes() -> None:
    v1 = l2norm([3.0, 4.0], eps=0.0)
    assert v1[0] == pytest.approx(0.6)
    assert v1[1] == pytest.approx(0.8)

    v_eps = l2norm([3.0, 4.0], eps=1e-6)
    norm_sq = sum(x * x for x in v_eps)
    assert norm_sq < 1.0

    # Zero vector stays exact zeros
    assert l2norm([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]
    assert l2norm([]) == []

    # Extreme magnitudes (1e-200 and 1e200) must not overflow or produce NaN
    v_huge = l2norm([3e200, 4e200])
    assert all(math.isfinite(x) for x in v_huge)
    assert v_huge[0] == pytest.approx(0.6, rel=1e-12)
    assert v_huge[1] == pytest.approx(0.8, rel=1e-12)

    v_tiny = l2norm([3e-200, 4e-200], eps=1e-6)
    assert all(math.isfinite(x) for x in v_tiny)

    # 2D and 3D nested inputs
    v2 = l2norm([[3.0, 4.0], [0.0, 5.0]], eps=0.0)
    assert v2 == [[pytest.approx(0.6), pytest.approx(0.8)], [pytest.approx(0.0), pytest.approx(1.0)]]

    v3 = l2norm([[[1.0, 0.0], [0.0, 2.0]]], eps=0.0)
    assert v3 == [[[pytest.approx(1.0), pytest.approx(0.0)], [pytest.approx(0.0), pytest.approx(1.0)]]]

    with pytest.raises(ValueError):
        l2norm([1.0, 2.0], eps=-1e-6)


def test_softcap_silu_bounds_saturation_and_nested() -> None:
    assert softcap_silu(0.0, tau=2.0) == pytest.approx(0.0)
    assert softcap_silu(-1000.0, tau=2.0) == pytest.approx(0.0, abs=1e-12)
    assert softcap_silu(1000.0, tau=2.0) == pytest.approx(2.0, abs=1e-12)

    # Bound check across wide range: silu minimum is ~ -0.2784645, upper bound is +tau
    for x in (-500.0, -10.0, -1.2785, -0.5, 0.0, 0.5, 2.0, 10.0, 500.0):
        y = softcap_silu(x, tau=2.0)
        assert -0.28 <= y <= 2.0

    nested = softcap_silu([[-1000.0, 0.0], [1000.0, 1.0]], tau=2.0)
    assert nested[0][0] == pytest.approx(0.0, abs=1e-12)
    assert nested[1][0] == pytest.approx(2.0, abs=1e-12)
    assert nested[1][1] == pytest.approx(2.0 * math.tanh(silu(1.0) / 2.0))

    with pytest.raises(ValueError):
        softcap_silu(1.0, tau=0.0)
    with pytest.raises(ValueError):
        softcap_silu(1.0, tau=-1.0)


def test_logsigmoid_softplus_inv_softplus_extreme_stability() -> None:
    for x in (-1000.0, -50.0, -1.0, 0.0, 1.0, 50.0, 1000.0):
        s = sigmoid(x)
        ls = logsigmoid(x)
        sp = softplus(x)
        assert 0.0 <= s <= 1.0
        assert ls <= 0.0 and math.isfinite(ls)
        assert sp >= 0.0 and math.isfinite(sp)
        if abs(x) <= 20.0:
            assert ls == pytest.approx(math.log(s), rel=1e-12, abs=1e-12)
            assert inv_softplus(sp) == pytest.approx(x, rel=1e-12, abs=1e-12)

    # Exact inv_softplus round-trip across [0.001, 32768.0] half-lives
    for hl in (0.001, 0.1, 1.0, 2048.0, 32768.0):
        y = math.log(2.0) / hl
        b = inv_softplus(y)
        assert softplus(b) == pytest.approx(y, rel=1e-12)

    with pytest.raises(ValueError):
        inv_softplus(0.0)
    with pytest.raises(ValueError):
        inv_softplus(-1.0)


def test_rms_norm_gated_scales_by_weight_directly_not_one_plus_weight() -> None:
    r = [1.0, -2.0, 3.0, -4.0]
    g = [0.5, 1.5, -0.5, 2.0]

    # Zero weight MUST produce exact zeros (proving direct `weight`, NOT `1 + weight`)
    out_zero = rms_norm_gated(r, g, [0.0, 0.0, 0.0, 0.0], eps=1e-6, tau=2.0)
    assert out_zero == [0.0, 0.0, 0.0, 0.0]

    weight = [0.5, 1.0, 1.5, 2.0]
    out = rms_norm_gated(r, g, weight, eps=1e-6, tau=2.0)
    inv_rms = 1.0 / math.sqrt(sum(v * v for v in r) / 4.0 + 1e-6)
    expected = [r[i] * inv_rms * weight[i] * softcap_silu(g[i], tau=2.0) for i in range(4)]
    assert out == pytest.approx(expected, abs=1e-12)

    # 2D and 3D support
    out_2d = rms_norm_gated([r, r], [g, g], weight)
    assert out_2d[0] == pytest.approx(expected, abs=1e-12)
    assert out_2d[1] == pytest.approx(expected, abs=1e-12)

    out_3d = rms_norm_gated([[r]], [[g]], weight)
    assert out_3d[0][0] == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Gate Computation & Non-Positive Decay Invariant
# ---------------------------------------------------------------------------


def test_compute_gates_bounds_and_non_positive_decay_across_shapes() -> None:
    # 1D single-head with extreme values
    e = [-1000.0, -5.0, 0.0, 5.0, 1000.0]
    w = [-1000.0, -5.0, 0.0, 5.0, 1000.0]
    f = [-1000.0, -10.0, 0.0, 10.0, 1000.0]
    b = [-2.0, -1.0, 0.0, 1.0, 2.0]
    for s_log in (-5.0, 0.0, 5.0):
        es, wr, ld = compute_gates(e, w, f, s_log, b)
        assert all(0.0 <= val <= 1.0 and math.isfinite(val) for val in es)
        assert all(0.0 <= val <= 1.0 and math.isfinite(val) for val in wr)
        assert all(val <= 0.0 and math.isfinite(val) for val in ld)

    # 2D [H=2, K=3] with flat bias
    es2, wr2, ld2 = compute_gates(
        [[0.0, 1.0, -1.0], [2.0, -2.0, 0.5]],
        [[0.0, 0.0, 0.0], [1.0, -1.0, 0.0]],
        [[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6]],
        [0.0, 0.5],
        [-3.0, -2.0, -1.0, -4.0, -5.0, -6.0],
    )
    assert len(es2) == 2 and len(ld2[0]) == 3
    assert all(val <= 0.0 for row in ld2 for val in row)

    # 3D [T=2, H=2, K=3]
    _, _, ld3 = compute_gates(
        [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]] * 2,
        [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]] * 2,
        [[[1.0, -1.0, 0.0], [0.5, 0.5, 0.5]]] * 2,
        [0.0, -0.5],
        [[-2.0, -2.0, -2.0], [-3.0, -3.0, -3.0]],
    )
    assert len(ld3) == 2 and len(ld3[0]) == 2 and len(ld3[0][0]) == 3
    assert all(val <= 0.0 for step in ld3 for head in step for val in head)


# ---------------------------------------------------------------------------
# 3. Chunked WY vs Token-by-Token Exact Equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len", [0, 1, 2, 17, 63, 64, 65, 128, 130])
@pytest.mark.parametrize("decay_regime", ["gentle", "medium", "extreme"])
def test_chunk_wy_exact_equivalence_to_sequence(seq_len: int, decay_regime: str) -> None:
    rng = random.Random(100 + seq_len)
    k_dim, v_dim = 6, 5
    m0 = [[rng.uniform(-1.0, 1.0) for _ in range(v_dim)] for _ in range(k_dim)]
    k_seq = [[rng.uniform(-1.5, 1.5) for _ in range(k_dim)] for _ in range(seq_len)]
    v_seq = [[rng.uniform(-1.5, 1.5) for _ in range(v_dim)] for _ in range(seq_len)]
    e_seq = [[rng.uniform(-2.0, 2.0) for _ in range(k_dim)] for _ in range(seq_len)]
    w_seq = [[rng.uniform(-2.0, 2.0) for _ in range(v_dim)] for _ in range(seq_len)]

    if decay_regime == "gentle":
        ld_range = (-1e-3, -1e-5)
    elif decay_regime == "medium":
        ld_range = (-0.5, -0.02)
    else:
        ld_range = (-50.0, -0.1)
    ld_seq = [[rng.uniform(*ld_range) for _ in range(k_dim)] for _ in range(seq_len)]

    ref = stable_gdn2_sequence(m0, k_seq, v_seq, e_seq, w_seq, ld_seq)
    wy = stable_gdn2_chunk_wy(m0, k_seq, v_seq, e_seq, w_seq, ld_seq, wy_tile_tokens=64)
    assert _max_abs_diff_2d(ref, wy) < 1e-12


def test_chunk_wy_tile_size_invariance() -> None:
    rng = random.Random(77)
    k_dim, v_dim, seq_len = 5, 4, 25
    m0 = [[rng.uniform(-0.5, 0.5) for _ in range(v_dim)] for _ in range(k_dim)]
    k_seq = [[rng.uniform(-1.0, 1.0) for _ in range(k_dim)] for _ in range(seq_len)]
    v_seq = [[rng.uniform(-1.0, 1.0) for _ in range(v_dim)] for _ in range(seq_len)]
    e_seq = [[rng.uniform(-1.5, 1.5) for _ in range(k_dim)] for _ in range(seq_len)]
    w_seq = [[rng.uniform(-1.5, 1.5) for _ in range(v_dim)] for _ in range(seq_len)]
    ld_seq = [[rng.uniform(-1.0, -0.01) for _ in range(k_dim)] for _ in range(seq_len)]

    ref = stable_gdn2_sequence(m0, k_seq, v_seq, e_seq, w_seq, ld_seq)
    for tile in (1, 4, 16, 64):
        out = stable_gdn2_chunk_wy(m0, k_seq, v_seq, e_seq, w_seq, ld_seq, wy_tile_tokens=tile)
        assert _max_abs_diff_2d(ref, out) < 1e-12


# ---------------------------------------------------------------------------
# 4. Snapshot Read Semantics & Orthogonal Retrieval
# ---------------------------------------------------------------------------


def test_snapshot_read_zero_state_and_orthogonal_key_retrieval() -> None:
    k_dim, v_dim = 4, 4
    zero_state = [[0.0] * v_dim for _ in range(k_dim)]
    q = [1.0, 2.0, -1.0, 0.5]
    g = [2.0, 2.0, 2.0, 2.0]
    weight = [1.0] * v_dim

    # Zero state MUST yield exact zero readout
    assert memory_read_snapshot(zero_state, q, g, weight) == [0.0, 0.0, 0.0, 0.0]

    # Orthogonal keys write-then-read retrieval
    k_a = [1.0, 0.0, 0.0, 0.0]
    v_a = [2.0, 0.0, 0.0, 0.0]
    k_b = [0.0, 1.0, 0.0, 0.0]
    v_b = [0.0, 0.0, -3.0, 0.0]
    strong_gate = [12.0] * k_dim
    no_decay = [0.0] * k_dim

    state = stable_gdn2_step(zero_state, k_a, v_a, strong_gate, strong_gate, no_decay)
    state = stable_gdn2_step(state, k_b, v_b, strong_gate, strong_gate, no_decay)

    out_a = memory_read_snapshot(state, k_a, g, weight)
    out_b = memory_read_snapshot(state, k_b, g, weight)
    # Cosine alignment with target value directions
    assert out_a[0] > 0.5 and abs(out_a[2]) < 1e-9
    assert out_b[2] < -0.5 and abs(out_b[0]) < 1e-9

    # 2D [T, K] and 3D [T, H, K] multi-head readouts
    out_2d = memory_read_snapshot(state, [k_a, k_b], [g, g], weight)
    assert out_2d[0] == pytest.approx(out_a, abs=1e-12)
    assert out_2d[1] == pytest.approx(out_b, abs=1e-12)

    out_3d = memory_read_snapshot([state, zero_state], [[k_a, k_a]], [[g, g]], weight)
    assert out_3d[0][0] == pytest.approx(out_a, abs=1e-12)
    assert out_3d[0][1] == [0.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# 5. Spectral Norm Non-Expansiveness Proof
# ---------------------------------------------------------------------------


def test_spectral_norm_non_expansiveness_across_random_steps_and_counterexample() -> None:
    rng = random.Random(2026)
    for _ in range(50):
        k = [rng.uniform(-3.0, 3.0) for _ in range(8)]
        e = [rng.uniform(-6.0, 6.0) for _ in range(8)]
        ld = [rng.uniform(-4.0, 0.0) for _ in range(8)]
        k_norm = l2norm(k)
        u = [math.exp(0.5 * logsigmoid(ei)) * kn for ei, kn in zip(e, k_norm, strict=True)]

        report = spectral_norm_bound_check(u, log_decay=ld)
        assert report["is_psd_erase"] is True
        assert report["is_non_expansive"] is True
        assert report["contraction_upper_bound"] <= 1.0 + 1e-12
        assert report["exact_step_operator_norm"] <= report["contraction_upper_bound"] + 1e-9

    # Counterexample: ||u||^2 = 3.0 -> ||I - u^T u||_2 = |1 - 3| = 2.0 > 1.0
    bad_u = [math.sqrt(3.0), 0.0, 0.0, 0.0]
    bad_report = spectral_norm_bound_check(bad_u)
    assert bad_report["erase_operator_norm"] == pytest.approx(2.0, rel=1e-12)
    assert bad_report["is_psd_erase"] is False
    assert bad_report["is_non_expansive"] is False


# ---------------------------------------------------------------------------
# 6. Appendix B.2 compute_decay_bias_init
# ---------------------------------------------------------------------------


def test_compute_decay_bias_init_determinism_bounds_and_log_uniform_distribution() -> None:
    b1 = compute_decay_bias_init(16, 256, 2048.0, 32768.0, seed=42)
    b2 = compute_decay_bias_init(16, 256, 2048.0, 32768.0, seed=42)
    b3 = compute_decay_bias_init(16, 256, 2048.0, 32768.0, seed=99)

    assert len(b1) == 16 * 256
    assert b1 == b2
    assert b1 != b3

    ln2 = math.log(2.0)
    half_lives = [ln2 / softplus(b) for b in b1]
    assert all(2048.0 - 1e-6 <= hl <= 32768.0 + 1e-6 for hl in half_lives)
    geom_mean = math.exp(math.fsum(math.log(hl) for hl in half_lives) / len(half_lives))
    expected_gm = math.sqrt(2048.0 * 32768.0)  # 8192.0
    assert abs(geom_mean - expected_gm) / expected_gm < 0.05

    # Equal bounds produce exact constant bias
    const_b = compute_decay_bias_init(2, 4, 4096.0, 4096.0, seed=1)
    assert len(const_b) == 8
    assert all(b == pytest.approx(inv_softplus(ln2 / 4096.0), rel=1e-12) for b in const_b)

    with pytest.raises(ValueError):
        compute_decay_bias_init(2, 4, 32768.0, 2048.0)
    with pytest.raises(ValueError):
        compute_decay_bias_init(2, 4, 0.0, 2048.0)


# ---------------------------------------------------------------------------
# 7. Pure-Python Finite-Difference Gradcheck
# ---------------------------------------------------------------------------


def test_pure_python_gradcheck_write_read_and_backward_oracles() -> None:
    result = gradcheck_stable_gdn2_write_read(k_dim=4, v_dim=4, seq_len=3, seed=42)
    assert result["passed"] is True
    assert result["max_abs_err"] < 1e-8
    assert result["checked_elements"] > 0

    # Verify individual step & read backward helpers return matching shapes
    m0 = [[0.1, -0.2], [0.3, 0.4]]
    next_s, s_grads = stable_gdn2_step_backward(
        m0, [0.5, -0.3], [0.2, 0.7], [0.1, -0.1], [0.2, 0.3], [-0.1, -0.2], [[1.0, 0.5], [-0.5, 1.0]]
    )
    assert len(next_s) == 2 and len(s_grads["k"]) == 2 and len(s_grads["log_decay"]) == 2
    out, r_grads = memory_read_snapshot_backward(
        next_s, [0.4, -0.6], [0.2, -0.3], [1.0, 1.2], [0.5, -0.5]
    )
    assert len(out) == 2 and len(r_grads["q"]) == 2

    # Direct finite_difference_gradcheck on scalar quadratic
    quad = finite_difference_gradcheck(
        lambda x: x[0] * x[0] + 3.0 * x[1],
        inputs=[[2.0, -1.0]],
        analytical_grads=[[4.0, 3.0]],
    )
    assert quad["passed"] is True and quad["max_abs_err"] < 1e-9


# ---------------------------------------------------------------------------
# 8. Lazy-Import & Pure-Python Surface of gdn2.py & block.py
# ---------------------------------------------------------------------------


def test_lazy_import_and_pure_python_surface_of_gdn2_and_block() -> None:
    assert memory_pkg.WY_TILE_TOKENS == 64
    assert memory_pkg.DEFAULT_CHUNK_TOKENS == 2048
    assert gdn2.WY_TILE_TOKENS == 64
    assert gdn2.DEFAULT_CHUNK_TOKENS == 2048
    assert block.ADAPTER_FORMAT == "strataq-adapter-v1"

    per_layer = block.expected_memory_block_param_count(2048, 16, 256, 256, 1)
    assert per_layer == 45_093_136
    assert per_layer * 10 == 450_931_360
    assert block.expected_memory_block_param_count(2048, 16, 256, 256, 2) == 90_190_368

    key = block.format_adapter_key(3, "in_proj.weight")
    assert key == "model.language_model.layers.3.self_attn.strataq.in_proj.weight"
    assert block.parse_adapter_key(key) == (3, "in_proj.weight")
    assert block.parse_adapter_key("model.language_model.layers.3.self_attn.memt.in_proj.weight") == (
        3,
        "in_proj.weight",
    )

    with pytest.raises(ValueError):
        block.parse_adapter_key("layers.3.strataq.in_proj.weight")
    with pytest.raises(ValueError):
        block.parse_adapter_key("model.language_model.layers.03.self_attn.strataq.in_proj.weight")

    if not gdn2.has_torch():
        assert "torch" not in sys.modules
        assert gdn2.has_fla_triton() is False
        with pytest.raises(ImportError, match="PyTorch"):
            gdn2.require_torch()
        with pytest.raises(ImportError, match="PyTorch"):
            gdn2.StrataQRMSNormGated(8)
        with pytest.raises(ImportError, match="PyTorch"):
            block.Qwen4MemoryBlock(hidden_size=16, num_heads=2, head_dim=4, gate_rank=4)
        with pytest.raises(ImportError, match="PyTorch"):
            gdn2.stable_gdn2_chunk_wy_torch(None, None, None, None, None, None)


# ---------------------------------------------------------------------------
# 9. Iteration 2 Hardening Regression Tests
# ---------------------------------------------------------------------------


def _dense_symmetric_max_eig_jacobi(mat: list[list[float]], max_rotations: int = 5000) -> float:
    """Independent pure-Python Jacobi symmetric eigensolver oracle for testing."""
    n = len(mat)
    a = [list(row) for row in mat]
    max_off = 0.0
    for _ in range(max_rotations):
        max_off = 0.0
        p, q = 0, 1
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_off:
                    max_off = val
                    p, q = i, j
        if max_off < 1e-15:
            break
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        if apq == 0.0:
            break
        tau = (aqq - app) / (2.0 * apq)
        t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
        c = 1.0 / math.hypot(1.0, t)
        s = t * c
        for k in range(n):
            if k != p and k != q:
                akp = a[k][p]
                akq = a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = a[q][p] = 0.0
    assert max_off < 1e-14, f"Jacobi oracle did not converge: max_off={max_off}"
    return max(a[i][i] for i in range(n))


def test_memory_read_snapshot_1d_nonsquare_and_4d_state_rejection() -> None:
    # 1D rectangular K=7 != V=11
    state_rect = [[0.1 * ((i + 1) * (j + 1)) for j in range(11)] for i in range(7)]
    q_rect = [0.5 - 0.1 * i for i in range(7)]
    g_rect = [0.3 + 0.05 * j for j in range(11)]
    w_rect = [1.0] * 11

    out_1d = memory_read_snapshot(state_rect, q_rect, g_rect, w_rect)
    assert len(out_1d) == 11
    assert all(math.isfinite(x) for x in out_1d)

    # Exact match against 2D single-token slice
    out_2d = memory_read_snapshot(state_rect, [q_rect], [g_rect], w_rect)
    assert out_1d == pytest.approx(out_2d[0], abs=1e-12)

    # End-to-end pure-Python gradcheck on non-square K=5 != V=7
    gc = gradcheck_stable_gdn2_write_read(k_dim=5, v_dim=7, seq_len=3, seed=42)
    assert gc["passed"] is True
    assert gc["max_abs_err"] < 1e-8

    # Rank mismatch between q and g must raise ValueError
    with pytest.raises(ValueError, match="Rank mismatch"):
        memory_read_snapshot(state_rect, [q_rect], g_rect, w_rect)
    with pytest.raises(ValueError, match="Rank mismatch"):
        memory_read_snapshot(state_rect, q_rect, [g_rect], w_rect)

    # 4D batched state with B=2 (> 1) must raise ValueError (NOT TypeError)
    h_state = [[[0.1, 0.2], [0.3, 0.4]]]
    state_4d_b2 = [h_state, h_state]
    with pytest.raises(ValueError, match="batch size 1"):
        memory_read_snapshot(state_4d_b2, [[[1.0, 0.0]]], [[[1.0, 1.0]]], [1.0, 1.0])


def test_spectral_norm_bound_check_exact_golub_secular_and_overflow_guard() -> None:
    # Exact Challenger 2 H3 counterexample: u aligned with e_max, true norm = exp(1e-4) > 1.0
    rep = spectral_norm_bound_check([1.0, 0.0, 0.0, 0.0], [0.5, 1e-4, -0.001, -0.001])
    assert rep["exact_step_operator_norm"] == pytest.approx(math.exp(1e-4), rel=1e-12, abs=1e-12)
    assert rep["is_non_expansive"] is False

    # Overflow guard for ld > 709.78 (must return inf norms and is_non_expansive=False, no OverflowError)
    rep_ovf = spectral_norm_bound_check([0.5, 0.5], [1000.0, 0.0])
    assert math.isinf(rep_ovf["decay_operator_norm"])
    assert math.isinf(rep_ovf["contraction_upper_bound"])
    assert math.isinf(rep_ovf["exact_step_operator_norm"])
    assert rep_ovf["is_non_expansive"] is False

    # All-underflow decay returns exact 0.0 and is_non_expansive=True
    rep_zero = spectral_norm_bound_check([0.5, 0.5], [-1000.0, -1000.0])
    assert rep_zero["exact_step_operator_norm"] == 0.0
    assert rep_zero["is_non_expansive"] is True

    # Cross-check against independent dense Jacobi eigensolver across tricky regimes:
    # c < 0, c == 0 (||u||^2 == 2), c > 0, repeated d_i, zero u_i, tiny gaps, aligned u=e_max
    rng = random.Random(202612)
    test_cases: list[tuple[list[float], list[float]]] = [
        ([1.0, 0.0, 0.0, 0.0], [0.5, 1e-4, -0.001, -0.001]),
        ([1.0 - 1e-10, 1e-5, 0.0, 0.0], [0.5, 1e-4, -0.001, -0.001]),
        ([1.0, 1.0, 0.0, 0.0], [0.1, -0.2, 0.3, -0.4]),  # c == 0 (||u||^2 == 2)
        ([1.2, 1.1, 0.5, 0.0], [0.2, 0.2, -0.1, -0.5]),  # c > 0 + repeated d_i + zero u_i
        ([0.4, 0.4, 0.4, 0.4], [-0.1, -0.1, -0.1, -0.1]),  # all equal d_i
        ([0.0, 0.0, 0.0, 0.0], [0.2, -0.3, 0.1, -0.5]),  # u == 0
        ([0.7, 0.3, 0.2, 0.1], [-1e-6, -2e-6, -3e-6, -4e-6]),  # tiny gaps
    ]
    for _ in range(30):
        k = rng.choice([2, 4, 8, 12])
        scale = rng.choice([0.3, 0.99, math.sqrt(2.0), 1.8])
        raw_u = [rng.uniform(-1.0, 1.0) for _ in range(k)]
        nrm = math.sqrt(sum(x * x for x in raw_u))
        u_v = [scale * x / nrm for x in raw_u]
        ld_v = [rng.uniform(-2.0, 0.5) for _ in range(k)]
        test_cases.append((u_v, ld_v))

    for u_v, ld_v in test_cases:
        k = len(u_v)
        d_v = [math.exp(x) for x in ld_v]
        c = sum(x * x for x in u_v) - 2.0
        v_v = [d_v[i] * u_v[i] for i in range(k)]
        s_mat = [
            [(d_v[i] * d_v[i] if i == j else 0.0) + c * v_v[i] * v_v[j] for j in range(k)]
            for i in range(k)
        ]
        true_norm = math.sqrt(max(0.0, _dense_symmetric_max_eig_jacobi(s_mat)))
        got = spectral_norm_bound_check(u_v, ld_v)
        assert got["exact_step_operator_norm"] == pytest.approx(true_norm, rel=1e-12, abs=1e-12)
        assert got["is_non_expansive"] is (true_norm <= 1.0 + 1e-9)


def test_underflow_eps_zero_and_validation_hardening() -> None:
    # Underflow-safe l2norm with eps=0.0 and eps=1e-6 and overflow-safe at 1e308
    v_sub = l2norm([1e-300, 1e-300], eps=0.0)
    assert v_sub == pytest.approx([math.sqrt(0.5), math.sqrt(0.5)], rel=1e-12)
    v_sub2 = l2norm([3e-200, 4e-200], eps=0.0)
    assert v_sub2 == pytest.approx([0.6, 0.8], rel=1e-12)
    v_sub_eps = l2norm([1e-300, 1e-300], eps=1e-6)
    assert all(math.isfinite(x) for x in v_sub_eps)
    v_max = l2norm([1e308, 1e308], eps=1e-6)
    assert v_max == pytest.approx([math.sqrt(0.5), math.sqrt(0.5)], rel=1e-12)

    # Underflow-safe and zero-safe rms_norm_gated with eps=0.0
    assert rms_norm_gated([0.0, 0.0], [1.0, 1.0], [1.0, 1.0], eps=0.0) == [0.0, 0.0]
    r_tiny = rms_norm_gated([1e-300, 1e-300], [1.0, 1.0], [1.0, 1.0], eps=0.0)
    expected_gate = softcap_silu(1.0, tau=2.0)
    assert r_tiny == pytest.approx([expected_gate, expected_gate], rel=1e-12)

    # eps < 0 rejected across all 6 functions
    st = [[0.1, 0.2], [0.3, 0.4]]
    vec2 = [0.5, -0.5]
    with pytest.raises(ValueError, match="eps"):
        stable_gdn2_step(st, vec2, vec2, vec2, vec2, [-0.1, -0.1], eps=-1e-6)
    with pytest.raises(ValueError, match="eps"):
        stable_gdn2_sequence(st, [vec2], [vec2], [vec2], [vec2], [[-0.1, -0.1]], eps=-1e-6)
    with pytest.raises(ValueError, match="eps"):
        stable_gdn2_chunk_wy(st, [vec2], [vec2], [vec2], [vec2], [[-0.1, -0.1]], eps=-1e-6)
    with pytest.raises(ValueError, match="eps"):
        memory_read_snapshot(st, vec2, vec2, [1.0, 1.0], eps=-1e-6)
    with pytest.raises(ValueError, match="eps"):
        stable_gdn2_step_backward(st, vec2, vec2, vec2, vec2, [-0.1, -0.1], st, eps=-1e-6)
    with pytest.raises(ValueError, match="eps"):
        memory_read_snapshot_backward(st, vec2, vec2, [1.0, 1.0], vec2, eps=-1e-6)

    # tau <= 0 rejected in memory_read_snapshot and memory_read_snapshot_backward
    for bad_tau in (0.0, -2.0, float("nan")):
        with pytest.raises(ValueError, match="tau"):
            memory_read_snapshot(st, vec2, vec2, [1.0, 1.0], tau=bad_tau)
        with pytest.raises(ValueError, match="tau"):
            memory_read_snapshot_backward(st, vec2, vec2, [1.0, 1.0], vec2, tau=bad_tau)

    # Exact vector length validation in stable_gdn2_step_backward
    with pytest.raises(ValueError, match="Key-dimension mismatch"):
        stable_gdn2_step_backward(st, [1.0, 2.0, 3.0], vec2, vec2, vec2, [-0.1, -0.1], st)
    with pytest.raises(ValueError, match="Value-dimension mismatch"):
        stable_gdn2_step_backward(st, vec2, [1.0], vec2, vec2, [-0.1, -0.1], st)

    # compute_gates validates decay_preact is sequence & shape matches erase_logits
    with pytest.raises(ValueError, match="sequence"):
        compute_gates([0.0, 0.0], [0.0, 0.0], 5, 0.0, [0.0, 0.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        compute_gates([0.0, 0.0], [0.0, 0.0], [0.0, 0.0, 0.0], 0.0, [0.0, 0.0, 0.0])


def test_adapter_key_format_and_parse_rejects_whitespace_control_and_bool() -> None:
    for bad_param in (
        "",
        " ",
        "in_proj.weight\n",
        "in_proj.weight\r",
        "in_proj\tweight",
        "in_proj weight",
        "in_proj\x00weight",
    ):
        with pytest.raises(ValueError):
            block.format_adapter_key(3, bad_param)
        with pytest.raises(ValueError):
            block.parse_adapter_key(f"model.language_model.layers.3.self_attn.strataq.{bad_param}")

    with pytest.raises(ValueError):
        block.format_adapter_key(True, "in_proj.weight")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 10. Iteration 3 Surgical Remediation Regression Tests (D1, D2)
# ---------------------------------------------------------------------------


def _decimal_exact_2x2_operator_norm(u: list[float], ld: list[float]) -> float:
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        dec = decimal.Decimal
        u0, u1 = dec(u[0]), dec(u[1])
        d0, d1 = dec(ld[0]).exp(), dec(ld[1]).exp()
        a00 = (dec(1) - u0 * u0) * d0
        a01 = (-u0 * u1) * d1
        a10 = (-u1 * u0) * d0
        a11 = (dec(1) - u1 * u1) * d1
        s00 = a00 * a00 + a10 * a10
        s01 = a00 * a01 + a10 * a11
        s11 = a01 * a01 + a11 * a11
        tr = s00 + s11
        diff = s00 - s11
        disc = (diff * diff + dec(4) * s01 * s01).sqrt()
        return float(((tr + disc) / dec(2)).sqrt())


def test_spectral_norm_cancellation_free_secular_solver_and_hybrid_bisection() -> None:
    # 1 & 2: Near-unit l2norm([1e-4, 1e4], eps=1e-6) false-positive reproducers (r >= 2 and r == 1)
    u_outlier = l2norm([1e-4, 1e4], eps=1e-6)
    for ld in ([-20.0, 20.0], [-1000.0, 20.0]):
        res = spectral_norm_bound_check(u_outlier, ld)
        exact_ref = _decimal_exact_2x2_operator_norm(u_outlier, ld)
        assert res["is_psd_erase"] is True
        assert res["is_non_expansive"] is False
        assert res["exact_step_operator_norm"] == pytest.approx(exact_ref, rel=1e-12)

    # 3a: K=2 near-unit false-negative reproducer
    u_near = [1e-9, 1.0 - 1e-9]
    res_near = spectral_norm_bound_check(u_near, [-20.0, 19.0])
    ref_near = _decimal_exact_2x2_operator_norm(u_near, [-20.0, 19.0])
    assert res_near["is_non_expansive"] is True
    assert res_near["exact_step_operator_norm"] == pytest.approx(ref_near, rel=1e-12)

    # 3b: Canonical Qwen4 K=256 outlier key false-negative reproducer
    u256 = l2norm([1e4] + [1e-6] * 255, eps=1e-6)
    ld256 = [20.0] + [-20.0] * 255
    res256 = spectral_norm_bound_check(u256, ld256)
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        u_rest_eff = float((decimal.Decimal(255) * decimal.Decimal(u256[1]) ** 2).sqrt())
    ref256 = _decimal_exact_2x2_operator_norm([u256[0], u_rest_eff], [20.0, -20.0])
    assert res256["is_non_expansive"] is True
    assert res256["exact_step_operator_norm"] == pytest.approx(ref256, rel=1e-12)

    # 4: Sub-2^-110 roots (hybrid geometric+linear bisection eliminates truncation floor)
    for ld_small in ([-200.0, 40.0], [-200.0, 0.0]):
        res_s = spectral_norm_bound_check([1e-20, 1.0], ld_small)
        ref_s = _decimal_exact_2x2_operator_norm([1e-20, 1.0], ld_small)
        assert res_s["is_non_expansive"] is True
        assert res_s["exact_step_operator_norm"] == pytest.approx(ref_s, rel=1e-12)

    # 4b: Factored weight evaluation avoids premature product underflow when a_j * u_j^2 < 5e-324
    u_under = [1.1069249111949794e-90, 1.0]
    ld_under = [-173.5233112576238, 26.913945350463166]
    res_under = spectral_norm_bound_check(u_under, ld_under)
    ref_under = _decimal_exact_2x2_operator_norm(u_under, ld_under)
    assert res_under["exact_step_operator_norm"] == pytest.approx(ref_under, rel=1e-12)

    # 5: Valid finite log_decay = 709.782 must stay finite (not prematurely mapped to inf)
    res_709 = spectral_norm_bound_check([0.5, 0.5], [709.782, 0.0])
    ref_709 = _decimal_exact_2x2_operator_norm([0.5, 0.5], [709.782, 0.0])
    assert math.isfinite(res_709["exact_step_operator_norm"])
    assert res_709["exact_step_operator_norm"] == pytest.approx(ref_709, rel=1e-12)

    # K == 1 cancellation-free check + bool/NaN rejection
    u1_val = 1.0 - 1e-15
    res_k1 = spectral_norm_bound_check([u1_val], [0.0])
    assert res_k1["exact_step_operator_norm"] == pytest.approx(
        abs((1.0 - u1_val) * (1.0 + u1_val)), rel=1e-14
    )
    with pytest.raises(ValueError):
        spectral_norm_bound_check([True, 0.0], [0.0, 0.0])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        spectral_norm_bound_check([0.5, 0.5], [True, 0.0])  # type: ignore[list-item]


def test_compute_gates_and_decay_init_residual_validation() -> None:
    # 4D input raises ValueError (not TypeError)
    with pytest.raises(ValueError, match="rank"):
        compute_gates([[[[0.0]]]], [[[[0.0]]]], [[[[0.0]]]], [0.0], [0.0])  # type: ignore[arg-type]

    # String decay_scale_log rejected across 1D, 2D, and 3D (not accepted as Sequence)
    with pytest.raises(ValueError, match="decay_scale_log"):
        compute_gates([0.0], [0.0], [0.0], "1", [0.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="decay_scale_log"):
        compute_gates([[0.0]], [[0.0]], [[0.0]], "1", [[0.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="decay_scale_log"):
        compute_gates([[[0.0]]], [[[0.0]]], [[[0.0]]], "1", [[0.0]])  # type: ignore[arg-type]

    # Non-sequence / string decay_bias raises ValueError (not TypeError)
    with pytest.raises(ValueError, match="decay_bias"):
        compute_gates([0.0], [0.0], [0.0], 0.0, 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="decay_bias"):
        compute_gates([0.0], [0.0], [0.0], 0.0, "1")  # type: ignore[arg-type]

    # Huge int overflow in compute_decay_bias_init raises ValueError (not OverflowError)
    with pytest.raises(ValueError):
        compute_decay_bias_init(2, 4, half_life_min=1.0, half_life_max=10**400)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 11. Iteration 4 Linear Column-Norm Scaled Solver & IEEE-754 Hardening Tests
# ---------------------------------------------------------------------------


def _decimal_exact_2x2_operator_norm_hp(u: list[float], ld: list[float]) -> float:
    """500-digit Decimal exact 2x2 operator norm (handles |u_i| down to 1e-220)."""
    with decimal.localcontext() as ctx:
        ctx.prec = 500
        dec = decimal.Decimal
        u0, u1 = dec(u[0]), dec(u[1])
        d0 = dec(0) if ld[0] == float("-inf") else dec(ld[0]).exp()
        d1 = dec(0) if ld[1] == float("-inf") else dec(ld[1]).exp()
        a00 = (dec(1) - u0 * u0) * d0
        a01 = (-u0 * u1) * d1
        a10 = (-u1 * u0) * d0
        a11 = (dec(1) - u1 * u1) * d1
        s00 = a00 * a00 + a10 * a10
        s01 = a00 * a01 + a10 * a11
        s11 = a01 * a01 + a11 * a11
        tr = s00 + s11
        diff = s00 - s11
        disc = (diff * diff + dec(4) * s01 * s01).sqrt()
        return float(((tr + disc) / dec(2)).sqrt())


def test_safe_mul_div_frexp_ldexp_extreme_and_ieee754_specials() -> None:
    # Iteration 3 R3 / Challenger R2 finite-overflow reproducers
    assert _safe_mul_div(1e-10, 1e-10, 5e-324) == pytest.approx(2.0240225330731064e303, rel=1e-14)
    assert _safe_mul_div(1e-10, 1e-10, 1e-323) == pytest.approx(1.0120112665365532e303, rel=1e-14)
    assert _safe_mul_div(5e-324, 1e300, 1e-10) == pytest.approx(4.9406564584124655e-14, rel=1e-14)
    assert _safe_mul_div(1e-320, 1e300, 1e-10) == pytest.approx(9.99988867182683e-11, rel=1e-14)

    # Subnormal boundary: exp_sum == -1075 can still round up to 5e-324 (must not flush to 0)
    sub_edge = math.ldexp(0.9999999999999999, -537)
    assert _safe_mul_div(sub_edge, sub_edge, 1.0) == 5e-324

    # Full IEEE-754 special-value and signed overflow semantics
    assert math.isnan(_safe_mul_div(float("nan"), 1.0, 1.0))
    assert math.isnan(_safe_mul_div(1.0, float("nan"), 1.0))
    assert math.isnan(_safe_mul_div(1.0, 1.0, float("nan")))
    assert math.isnan(_safe_mul_div(0.0, float("inf"), 1.0))
    assert math.isnan(_safe_mul_div(0.0, 1.0, 0.0))
    assert math.isnan(_safe_mul_div(float("inf"), 1.0, float("inf")))
    assert _safe_mul_div(-1e300, 1e300, 1.0) == float("-inf")
    assert _safe_mul_div(1e300, 1e300, 1.0) == float("inf")
    assert _safe_mul_div(-1.0, 1.0, 0.0) == float("-inf")
    neg_zero = _safe_mul_div(-1.0, 1.0, float("inf"))
    assert neg_zero == 0.0 and math.copysign(1.0, neg_zero) == -1.0

    # _hybrid_bisect_mid guards against NaN, inf, negative, and inverted/degenerate intervals
    for lo, hi in (
        (0.0, float("nan")),
        (float("nan"), 1.0),
        (0.0, float("inf")),
        (1.0, float("inf")),
        (-1.0, -5.0),
        (-1.0, 1.0),
        (2.0, 1.0),
        (1.0, 1.0),
        (0.0, 5e-324),
    ):
        assert _hybrid_bisect_mid(lo, hi) is None
    assert _hybrid_bisect_mid(0.0, 1e-323) == 5e-324


def test_spectral_norm_iter3_r1_r2_column_norm_scaling_regressions() -> None:
    # R1: Premature squaring underflow reproducers (previously returned 0.0 / False Positive!)
    r1_cases: list[tuple[list[float], list[float], bool]] = [
        ([0.0, 1.0], [1.0, 380.0], False),
        ([1.0, 0.0], [400.0, 10.0], False),
        (l2norm([1e10, 0.0], eps=1e-6), [400.0, 10.0], False),
        ([1.0, 0.0], [709.782, 1.0], False),
        ([1.0, 0.0], [690.0, 230.0], False),
        ([1.0, 0.0], [0.0, -400.0], True),
        (l2norm([1e200, 1.0], eps=1e-6), [500.0, -500.0], False),
        (l2norm([1e200, 1.0], eps=1e-6), [461.0, 0.0], False),
        ([1e-170, 1.0], [-10.0, 400.0], False),
        ([1e-170, 1.0], [math.log(0.8), math.log(0.8) + 170.0 * math.log(10.0)], False),
        ([1.0, 1e-200], [0.0, -500.0], True),
    ]
    for u, ld, exp_ne in r1_cases:
        rep = spectral_norm_bound_check(u, ld)
        ref = _decimal_exact_2x2_operator_norm_hp(u, ld)
        assert rep["exact_step_operator_norm"] == pytest.approx(ref, rel=1e-13)
        assert rep["is_non_expansive"] is exp_ne
        assert rep["exact_step_operator_norm"] <= rep["contraction_upper_bound"]

    # R1 K=256 outlier underflow reproducer
    u256 = [1.0] + [1e-180] * 255
    ld256 = [500.0] + [-10.0] * 255
    rep256 = spectral_norm_bound_check(u256, ld256)
    with decimal.localcontext() as ctx:
        ctx.prec = 200
        u_rest_eff = float((decimal.Decimal(255) * decimal.Decimal("1e-180") ** 2).sqrt())
    ref256 = _decimal_exact_2x2_operator_norm_hp([1.0, u_rest_eff], [500.0, -10.0])
    assert rep256["exact_step_operator_norm"] == pytest.approx(ref256, rel=1e-13)
    assert rep256["is_non_expansive"] is False

    # R2: c > 0 dropped a_val == 0.0 rank-1 coherence reproducers (K=3 and K=256)
    r2_k3 = spectral_norm_bound_check([3e108, 3e108, 0.0], [-500.0, -500.0, -100.0])
    with decimal.localcontext() as ctx:
        ctx.prec = 160
        d_m500 = decimal.Decimal(-500).exp()
        ref_r2_k3 = float((decimal.Decimal(2) * decimal.Decimal("3e108") ** 2 - 1) * d_m500)
        d_m402 = decimal.Decimal(-402).exp()
        ref_r2_k3b = float((decimal.Decimal(2) * decimal.Decimal("1.5e87") ** 2 - 1) * d_m402)
        ref_r2_256 = float((decimal.Decimal(255) * decimal.Decimal("4e86") ** 2 - 1) * d_m402)
    assert r2_k3["exact_step_operator_norm"] == pytest.approx(ref_r2_k3, rel=1e-13)
    assert r2_k3["is_non_expansive"] is False

    r2_k3b = spectral_norm_bound_check([1.5e87, 1.5e87, 0.0], [-402.0, -402.0, -1.0])
    assert r2_k3b["exact_step_operator_norm"] == pytest.approx(ref_r2_k3b, rel=1e-13)
    assert r2_k3b["is_non_expansive"] is False

    r2_256 = spectral_norm_bound_check([4e86] * 255 + [0.0], [-402.0] * 255 + [-1.0])
    assert r2_256["exact_step_operator_norm"] == pytest.approx(ref_r2_256, rel=1e-13)
    assert r2_256["is_non_expansive"] is False


def test_spectral_norm_iter4_extreme_u_near_sqrt2_and_form_a_star_hardening() -> None:
    # E1: math.fsum OverflowError fixes on [1e154, 1e154] and [1e153] * 256
    rep_e1_ovf = spectral_norm_bound_check([1e154, 1e154], [0.0, 0.0])
    assert math.isinf(rep_e1_ovf["exact_step_operator_norm"])
    assert rep_e1_ovf["is_non_expansive"] is False

    rep_e1_256 = spectral_norm_bound_check([1e153] * 256, [0.0] * 256)
    assert math.isinf(rep_e1_256["exact_step_operator_norm"])
    assert rep_e1_256["is_non_expansive"] is False

    rep_e1_fin = spectral_norm_bound_check([1e154, 1e154], [-709.0, -709.0])
    ref_e1_fin = _decimal_exact_2x2_operator_norm_hp([1e154, 1e154], [-709.0, -709.0])
    assert rep_e1_fin["exact_step_operator_norm"] == pytest.approx(ref_e1_fin, rel=1e-13)
    assert rep_e1_fin["is_non_expansive"] is False

    # E2: Huge finite u (including math.hypot(*u) == inf) with compensating/underflowed log_decay
    e2_cases: list[tuple[list[float], list[float], bool]] = [
        ([1e155, 1e155], [-715.0, -715.0], True),
        ([1e200, 1e200], [-700.0, -700.0], False),
        ([1.5e308, 1.5e308], [-744.44, -744.44], False),
        ([1e300, 0.0], [-1000.0, 0.0], False),
        ([1e300, 0.0], [-1000.0, -1000.0], False),
        ([3e161, 3e161], [-744.2, -744.2], False),
        ([3.5e161, 3.5e161], [-745.0, -745.0], True),
    ]
    for u, ld, exp_ne in e2_cases:
        rep = spectral_norm_bound_check(u, ld)
        ref = _decimal_exact_2x2_operator_norm_hp(u, ld)
        assert math.isfinite(rep["exact_step_operator_norm"])
        assert rep["exact_step_operator_norm"] == pytest.approx(ref, rel=1e-13)
        assert rep["is_non_expansive"] is exp_ne
        assert rep["exact_step_operator_norm"] <= rep["contraction_upper_bound"]

    # K=1 huge finite u with compensating decay
    rep_k1_e2 = spectral_norm_bound_check([1e155], [-715.0])
    with decimal.localcontext() as ctx:
        ctx.prec = 160
        ref_k1_e2 = float((decimal.Decimal("1e155") ** 2 - 1) * decimal.Decimal(-715).exp())
    assert rep_k1_e2["exact_step_operator_norm"] == pytest.approx(ref_k1_e2, rel=1e-13)
    assert rep_k1_e2["is_non_expansive"] is True
    assert rep_k1_e2["exact_step_operator_norm"] <= rep_k1_e2["contraction_upper_bound"]

    # Exact -inf log_decay annihilates huge/infinite u cleanly; finite log_decay with inf u -> inf
    rep_neginf = spectral_norm_bound_check([1e300, 0.0], [float("-inf"), float("-inf")])
    assert rep_neginf["exact_step_operator_norm"] == 0.0 and rep_neginf["is_non_expansive"] is True
    rep_inf_u_fin = spectral_norm_bound_check([float("inf"), 0.0], [-1000.0, -1000.0])
    assert math.isinf(rep_inf_u_fin["exact_step_operator_norm"])
    assert rep_inf_u_fin["is_non_expansive"] is False
    rep_inf_u_zero = spectral_norm_bound_check([float("inf"), 0.0], [float("-inf"), float("-inf")])
    assert rep_inf_u_zero["exact_step_operator_norm"] == 0.0
    assert rep_inf_u_zero["is_non_expansive"] is True

    # E3: Tiny u_norm < 1e-162 (u_rest_i underflow fix)
    for u_tiny in ([1e-200, 1e-300], [5e-324, 5e-324]):
        rep_tiny = spectral_norm_bound_check(u_tiny, [10.0, 0.0])
        assert rep_tiny["exact_step_operator_norm"] == pytest.approx(math.exp(10.0), rel=1e-14)
        assert rep_tiny["is_non_expansive"] is False

    # E4: Near ||u||_2 == sqrt(2) Dekker exactness & rho <= 1 clamp
    for u_s2 in (
        [1.0, 1.0],
        [math.sqrt(2.0), 0.0],
        [math.nextafter(math.sqrt(2.0), 0.0), 0.0],
        [math.nextafter(math.sqrt(2.0), 2.0), 0.0],
    ):
        rep_s2 = spectral_norm_bound_check(u_s2, [5.0, 1.0])
        ref_s2 = _decimal_exact_2x2_operator_norm_hp(u_s2, [5.0, 1.0])
        assert rep_s2["exact_step_operator_norm"] == pytest.approx(ref_s2, rel=1e-13)
        assert rep_s2["exact_step_operator_norm"] <= rep_s2["contraction_upper_bound"]

    rep_k256_prev = spectral_norm_bound_check(
        [math.nextafter(math.sqrt(2.0) / 16.0, 0.0)] * 256, [1.0] + [0.5] * 255
    )
    assert rep_k256_prev["exact_step_operator_norm"] <= rep_k256_prev["decay_operator_norm"]

    # Ultra-tiny negative gamma (-3 * 2^-106) via Dekker TwoSqr
    u_gamma_106 = [1.0, math.nextafter(1.0, 0.0), math.nextafter(2.0**-26, 0.0)]
    rep_g106 = spectral_norm_bound_check(u_gamma_106, [10.0, 10.0 - 1e-15, 0.0])
    assert math.isfinite(rep_g106["exact_step_operator_norm"])
    assert rep_g106["exact_step_operator_norm"] <= rep_g106["decay_operator_norm"]

    # E5: Subnormal c > 0 precision (0-ULP rounding via normalized (m_sa, e_sa))
    rep_sub = spectral_norm_bound_check([1.62, 0.0], [-744.0, -1000.0])
    ref_sub = _decimal_exact_2x2_operator_norm_hp([1.62, 0.0], [-744.0, -1000.0])
    assert rep_sub["exact_step_operator_norm"] == ref_sub
    assert rep_sub["is_non_expansive"] is True

    # Form A* edge cases: 1-ULP d_prev/d_max gap, deflated_max > s_top_s, scale_a == 0, rho == 0
    for u_1ulp in ([0.6, 0.7], [1e-5, 1e-10]):
        ld_1ulp = [math.log(math.sqrt(3.0)), math.log(math.nextafter(math.sqrt(3.0), 0.0))]
        rep_1ulp = spectral_norm_bound_check(u_1ulp, ld_1ulp)
        ref_1ulp = _decimal_exact_2x2_operator_norm_hp(u_1ulp, ld_1ulp)
        assert rep_1ulp["exact_step_operator_norm"] == pytest.approx(ref_1ulp, rel=1e-13)
        assert rep_1ulp["exact_step_operator_norm"] <= rep_1ulp["decay_operator_norm"]

    # deflated_max > s_top_s non-short-circuit counterexample (true norm ~ 1.41416 > 1.01)
    rep_defl = spectral_norm_bound_check(
        [1.0, 0.0, 0.01], [math.log(100.0), math.log(1.01), 0.0]
    )
    assert rep_defl["exact_step_operator_norm"] == pytest.approx(1.414160530579847, rel=1e-12)
    assert rep_defl["is_non_expansive"] is False

    # scale_a == 0.0 guard (decay_norm > 0 but only nonzero decay is annihilated)
    for ld_z in ([0.0, -1000.0], [709.782, -1000.0]):
        rep_sa0 = spectral_norm_bound_check([1.0, 0.0], ld_z)
        assert rep_sa0["exact_step_operator_norm"] == 0.0
        assert rep_sa0["is_non_expansive"] is True

    # rho underflow to 0.0 (scale_a / d_max < 2.5e-324)
    rep_rho0 = spectral_norm_bound_check([1.0, 0.0], [709.782, -700.0])
    assert rep_rho0["exact_step_operator_norm"] == pytest.approx(math.exp(-700.0), rel=1e-13)
    assert rep_rho0["is_non_expansive"] is True

    # c < 0 with a_prev == 0.0 and q_j > 0
    u_ap0 = [1e-200, math.sqrt(2.0 - 1e-12)]
    ld_ap0 = [0.0, math.log(1.57e-162)]
    rep_ap0 = spectral_norm_bound_check(u_ap0, ld_ap0)
    ref_ap0 = _decimal_exact_2x2_operator_norm_hp(u_ap0, ld_ap0)
    assert rep_ap0["exact_step_operator_norm"] == pytest.approx(ref_ap0, rel=1e-13)

    # Sign-flip & coordinate-permutation invariance across c < 0 and c > 0 regimes
    rng = random.Random(20261211)
    for u_inv, ld_inv in (
        ([1.0, 0.0, 0.01], [math.log(100.0), math.log(1.01), 0.0]),
        ([3e108, 3e108, 0.0], [-500.0, -500.0, -100.0]),
        ([1.5e308, 1.5e308], [-744.44, -744.44]),
    ):
        base_norm = spectral_norm_bound_check(u_inv, ld_inv)["exact_step_operator_norm"]
        for _ in range(5):
            perm = list(range(len(u_inv)))
            rng.shuffle(perm)
            u_perm = [rng.choice((-1.0, 1.0)) * u_inv[idx] for idx in perm]
            ld_perm = [ld_inv[idx] for idx in perm]
            perm_norm = spectral_norm_bound_check(u_perm, ld_perm)["exact_step_operator_norm"]
            assert perm_norm == pytest.approx(base_norm, rel=1e-14)


# ---------------------------------------------------------------------------
# 12. Iteration 5 Remediation Regression Tests (U1, Bug 1, Bug 2, Bug 3)
# ---------------------------------------------------------------------------


def _decimal_exact_c_neg_operator_norm_1500(u: list[float], ld: list[float]) -> float:
    """Independent 1500-digit Decimal secular oracle for c = ||u||_2^2 - 2 < 0."""
    with decimal.localcontext() as ctx:
        ctx.prec = 1500
        exp_cache: dict[float, decimal.Decimal] = {}
        du = [decimal.Decimal(x) for x in u]
        dd: list[decimal.Decimal] = []
        for x in ld:
            if x not in exp_cache:
                exp_cache[x] = decimal.Decimal(0) if x == float("-inf") else decimal.Decimal(x).exp()
            dd.append(exp_cache[x])
        c = sum(x * x for x in du) - decimal.Decimal(2)
        assert c < 0
        a = [d_i * d_i for d_i in dd]
        groups: dict[decimal.Decimal, decimal.Decimal] = {}
        for ai, d_i, u_i in zip(a, dd, du, strict=True):
            vi = d_i * u_i
            groups[ai] = groups.get(ai, decimal.Decimal(0)) + vi * vi
        keys = sorted(groups.keys())
        a_max = keys[-1]
        if sum(1 for x in a if x == a_max) >= 2 or groups[a_max] == 0:
            return float(a_max.sqrt())
        if len(keys) == 1:
            return float((a_max + c * groups[a_max]).sqrt())
        lo = keys[-2]
        hi = a_max
        nonzero_groups = [(ak, w) for ak, w in groups.items() if w != 0]
        for _ in range(300):
            mid = (lo * hi).sqrt() if (lo > 0 and hi > lo * 4) else (lo + hi) / 2
            f_mid = decimal.Decimal(1) + c * sum(w / (ak - mid) for ak, w in nonzero_groups)
            if f_mid > 0:
                lo = mid
            else:
                hi = mid
        return float(((lo + hi) / 2).sqrt())


def test_spectral_norm_iter5_u1_subnormal_u_rest_accuracy() -> None:
    u1_cases: list[tuple[str, list[float], list[float]]] = [
        ("l2norm_repro", l2norm([1e308, 5e-16, 5e-16]), [709.782, -700.0, -700.0]),
        ("k4_over", [1.0, 5e-324, 5e-324, 5e-324], [709.782, -700.0, -700.0, -700.0]),
        ("coupled_form_a_star", [1.0, 5e-324, 5e-324], [709.782, -34.47597975254123, -700.0]),
        ("subnorm_1e-320", [1.0, 1e-320, 1e-320], [709.782, -700.0, -700.0]),
        ("subnorm_1e-315", [1.0, 1e-315, 1e-315], [709.782, -700.0, -700.0]),
        ("k256_subnorm", [1.0] + [5e-324] * 255, [709.782] + [-700.0] * 255),
    ]
    for name, u, ld in u1_cases:
        rep = spectral_norm_bound_check(u, ld)
        got = rep["exact_step_operator_norm"]
        ref = _decimal_exact_c_neg_operator_norm_1500(u, ld)
        rel = abs(got - ref) / ref
        assert rel <= 1e-15, f"{name}: got={got}, ref={ref}, rel={rel}"
        assert got <= rep["contraction_upper_bound"]


def test_finite_difference_gradcheck_iter5_bug1_nonfinite_and_param_validation() -> None:
    # NaN analytical gradient must fail and report infinite error (never 0.0 / passed=True)
    r_nan_ana = finite_difference_gradcheck(lambda x: x[0] * x[0], [[2.0]], [[float("nan")]])
    assert r_nan_ana["passed"] is False
    assert math.isinf(r_nan_ana["max_abs_err"])
    assert math.isinf(r_nan_ana["max_rel_err"])

    # NaN loss output must fail with and without analytical_grads
    r_nan_fn = finite_difference_gradcheck(lambda x: float("nan"), [[2.0]], [[4.0]])
    assert r_nan_fn["passed"] is False
    assert math.isinf(r_nan_fn["max_abs_err"])
    assert math.isinf(r_nan_fn["max_rel_err"])

    r_nan_no_ana = finite_difference_gradcheck(lambda x: float("nan"), [[2.0]], None)
    assert r_nan_no_ana["passed"] is False

    r_inf_no_ana = finite_difference_gradcheck(lambda x: float("inf"), [[2.0]], None)
    assert r_inf_no_ana["passed"] is False

    # Inf - Inf cancellation -> NaN abs_err must fail
    r_inf_cancel = finite_difference_gradcheck(
        lambda x: x[0] * float("inf"), [[2.0]], [[float("inf")]]
    )
    assert r_inf_cancel["passed"] is False
    assert math.isinf(r_inf_cancel["max_abs_err"])
    assert math.isinf(r_inf_cancel["max_rel_err"])

    # Invalid eps / atol / rtol (bool, NaN, Inf, negative, overflow) must raise ValueError
    bad_params: list[dict[str, object]] = [
        {"eps": True},
        {"eps": False},
        {"eps": 0.0},
        {"eps": -1e-6},
        {"eps": float("nan")},
        {"eps": float("inf")},
        {"eps": 10**400},
        {"atol": True},
        {"atol": False},
        {"atol": -1e-5},
        {"atol": float("nan")},
        {"atol": float("inf")},
        {"atol": 10**400},
        {"rtol": True},
        {"rtol": False},
        {"rtol": -1.0},
        {"rtol": float("nan")},
        {"rtol": float("inf")},
        {"rtol": 10**400},
    ]
    for kwargs in bad_params:
        with pytest.raises(ValueError):
            finite_difference_gradcheck(lambda x: x[0] * x[0], [[2.0]], [[4.0]], **kwargs)  # type: ignore[arg-type]


def test_silu_softcap_silu_and_read_backward_iter5_bug2_inf_limits() -> None:
    assert silu(float("-inf")) == 0.0
    assert silu(-1000.0) == 0.0
    assert math.isinf(silu(float("inf"))) and silu(float("inf")) > 0.0
    assert math.isnan(silu(float("nan")))

    assert softcap_silu(float("-inf"), tau=2.0) == 0.0
    assert softcap_silu(float("inf"), tau=2.0) == 2.0
    assert math.isnan(softcap_silu(float("nan"), tau=2.0))

    # memory_read_snapshot_backward must avoid (+-inf) * 0 = NaN in grad_g
    out_inf, grads_inf = memory_read_snapshot_backward(
        [[1.0, 2.0], [0.5, -1.0]],
        [1.0, 0.5],
        [float("-inf"), float("inf")],
        [1.0, 1.0],
        [1.0, 1.0],
    )
    assert all(math.isfinite(val) for val in out_inf)
    assert grads_inf["g"] == [0.0, 0.0]

    _, grads_nan = memory_read_snapshot_backward(
        [[1.0, 2.0], [0.5, -1.0]],
        [1.0, 0.5],
        [float("nan"), 0.5],
        [1.0, 1.0],
        [1.0, 1.0],
    )
    assert math.isnan(grads_nan["g"][0])
    assert math.isfinite(grads_nan["g"][1])


def test_chunk_wy_iter5_bug3_neg_inf_hard_reset_parity() -> None:
    # Exact Challenger 1 reproducer + multi-tile / rectangular / consecutive -inf / -1e308 patterns
    m0_2x2 = [[1.0, 2.0], [3.0, 4.0]]
    k_2 = [[1.0, 0.5], [0.2, 0.9]]
    v_2 = [[0.5, -0.5], [1.0, 2.0]]
    e_2 = [[0.0, 0.0], [0.0, 0.0]]
    w_2 = [[0.0, 0.0], [0.0, 0.0]]
    ld_2 = [[float("-inf"), -0.5], [-0.5, float("-inf")]]
    ref_2 = stable_gdn2_sequence(m0_2x2, k_2, v_2, e_2, w_2, ld_2)
    wy_2 = stable_gdn2_chunk_wy(m0_2x2, k_2, v_2, e_2, w_2, ld_2, wy_tile_tokens=2)
    assert _max_abs_diff_2d(ref_2, wy_2) <= 1e-12

    m0 = [[1.0, -0.5], [3.0, 1.5], [-1.2, 2.1]]
    k_s = [
        [1.0, 0.5, -0.2],
        [0.2, 0.9, 0.4],
        [-0.4, 0.7, -0.8],
        [0.8, -0.3, 0.6],
        [0.5, 0.5, 0.5],
        [-0.9, 0.1, 0.3],
    ]
    v_s = [
        [0.5, 1.0],
        [1.0, -1.0],
        [-0.3, 0.2],
        [0.9, 0.1],
        [0.2, 0.4],
        [-0.6, -0.2],
    ]
    e_s = [
        [0.0, 0.5, -0.1],
        [-0.3, 0.2, 0.7],
        [1.0, -1.0, 0.0],
        [0.4, 0.4, -0.4],
        [-0.2, 0.8, 0.1],
        [0.3, -0.6, 0.5],
    ]
    w_s = [
        [0.0, -0.2],
        [0.5, 0.3],
        [-0.1, 0.7],
        [0.3, -0.4],
        [0.1, 0.2],
        [-0.4, 0.0],
    ]

    ld_patterns = [
        # -inf at start, middle, end across different channels
        [
            [float("-inf"), -0.5, -0.1],
            [-0.2, float("-inf"), -0.3],
            [-0.4, -0.2, float("-inf")],
            [-0.1, -0.3, -0.2],
            [float("-inf"), -0.1, -0.4],
            [-0.3, -0.2, float("-inf")],
        ],
        # Consecutive -inf resets on same channel
        [
            [float("-inf"), float("-inf"), -0.2],
            [float("-inf"), -0.3, float("-inf")],
            [float("-inf"), float("-inf"), float("-inf")],
            [-0.1, -0.2, -0.3],
            [-0.2, float("-inf"), -0.1],
            [-0.1, float("-inf"), -0.2],
        ],
        # Extreme finite underflowed log_decay (-1e308, -800) mixed with subnormal (-745) and normal
        [
            [-1e308, -0.5, -745.0],
            [-1e308, -1e308, -745.0],
            [-0.2, -800.0, -0.1],
            [-800.0, -0.3, -1e308],
            [-0.1, -0.2, -0.3],
            [-0.4, -1e308, -0.1],
        ],
    ]
    for ld_s in ld_patterns:
        ref = stable_gdn2_sequence(m0, k_s, v_s, e_s, w_s, ld_s)
        for tile in (1, 2, 4, 64):
            wy = stable_gdn2_chunk_wy(m0, k_s, v_s, e_s, w_s, ld_s, wy_tile_tokens=tile)
            for row in wy:
                assert all(math.isfinite(val) for val in row)
            assert _max_abs_diff_2d(ref, wy) <= 1e-12


def test_finite_difference_gradcheck_iter6_structure_mismatch_and_eps_overflow() -> None:
    # 1) Exact Challenger 1 Bug 3a structure-mismatch cases must raise ValueError
    with pytest.raises(ValueError, match="Length mismatch"):
        finite_difference_gradcheck(lambda x: x[0] * x[0], [[1.0]], [[2.0, float("nan")]])

    with pytest.raises(ValueError, match="Length mismatch"):
        finite_difference_gradcheck(lambda x: 0.0, [[]], [[float("nan")]])

    with pytest.raises(ValueError, match="Length mismatch"):
        finite_difference_gradcheck(lambda x: x[0] * x[0], [[1.0, 2.0]], [[2.0]])

    with pytest.raises(ValueError, match="Structure mismatch"):
        finite_difference_gradcheck(lambda x: x * x, [1.0], [[2.0]])

    with pytest.raises(ValueError, match="Structure mismatch"):
        finite_difference_gradcheck(lambda x: x[0] * x[0], [[1.0]], [2.0])

    # Deeply nested 2D/3D structure & leaf-type mismatches must raise ValueError
    with pytest.raises(ValueError, match="Length mismatch"):
        finite_difference_gradcheck(
            lambda x: x[0][0][0],
            [[[[1.0, 2.0], [3.0]]]],
            [[[[1.0, 2.0], [3.0, 4.0]]]],
        )
    with pytest.raises(ValueError, match="Structure mismatch"):
        finite_difference_gradcheck(
            lambda x: x[0][0],
            [[[1.0, 2.0]]],
            [[[1.0, [2.0]]]],
        )
    for bad_grad in ([[True]], [[False]], [[10**400]], [["2.0"]]):
        with pytest.raises(ValueError):
            finite_difference_gradcheck(lambda x: x[0] * x[0], [[1.0]], bad_grad)  # type: ignore[arg-type]
    for bad_input in ([[True]], [[10**400]], [["1.0"]]):
        with pytest.raises(ValueError):
            finite_difference_gradcheck(lambda x: 0.0, bad_input, [[0.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        finite_difference_gradcheck(lambda x: 0.0, "abc", [[0.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        finite_difference_gradcheck(lambda x: x[0], [[1.0]], "abc")  # type: ignore[arg-type]

    # 2) Challenger 1 Bug 3b: eps=1e308 overflows 2.0 * eps -> ValueError (never silent passed=True)
    with pytest.raises(ValueError, match="2 \\* eps overflows"):
        finite_difference_gradcheck(lambda x: 0.5 * x[0], [[0.0]], [[0.0]], eps=1e308)

    # 3) Perturbation overflow (orig + eps == +inf while 2*eps is finite) must fail gradcheck
    r_perturb = finite_difference_gradcheck(
        lambda x: 0.0, [[1e308]], [[0.0]], eps=8e307
    )
    assert r_perturb["passed"] is False
    assert math.isinf(r_perturb["max_abs_err"])
    assert math.isinf(r_perturb["max_rel_err"])

    # 4) Non-finite input leaf must also fail cleanly even if fn ignores it
    r_nan_in = finite_difference_gradcheck(lambda x: 0.0, [[float("nan")]], [[0.0]])
    assert r_nan_in["passed"] is False
    assert math.isinf(r_nan_in["max_abs_err"])

    # 5) Matching empty & scalar inputs continue to work cleanly
    r_empty = finite_difference_gradcheck(lambda x: 0.0, [[]], [[]])
    assert r_empty["passed"] is True
    assert r_empty["checked_elements"] == 0

    r_scalar = finite_difference_gradcheck(lambda x: x * x, [3.0], [6.0])
    assert r_scalar["passed"] is True
    assert r_scalar["checked_elements"] == 1

