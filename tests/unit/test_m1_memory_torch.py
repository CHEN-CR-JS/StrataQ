"""PyTorch unit tests for M1 Features F3 & F4: Stable GDN-2 Autograd & Qwen4MemoryBlock.

Skips cleanly on CPU-only DevBox without PyTorch via pytest.importorskip("torch");
executes in full on Google Colab (01_verify_and_smoke_test.ipynb).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from strataq.config import StrataQConfig  # noqa: E402
from strataq.memory.block import (  # noqa: E402
    ADAPTER_KEY_REGEX,
    Qwen4MemoryBlock,
    collect_memory_parameter_groups,
    expected_memory_block_param_count,
    load_strataq_adapter,
    save_strataq_adapter,
)
from strataq.memory.gdn2 import (  # noqa: E402
    StrataQRMSNormGated,
    _DecayedStrictLowerGram,
    compute_gates_torch,
    l2norm_torch,
    memory_read_snapshot_torch,
    softcap_silu_torch,
    stable_gdn2_chunk_wy_torch,
    stable_gdn2_sequence_torch,
    stable_gdn2_step_torch,
    stable_gdn2_windowed_commit,
)
from strataq.memory.reference_math import (  # noqa: E402
    compute_gates,
    l2norm,
    memory_read_snapshot,
    rms_norm_gated,
    softcap_silu,
    softplus,
    stable_gdn2_chunk_wy,
    stable_gdn2_step,
)

pytestmark = pytest.mark.torch


# ---------------------------------------------------------------------------
# 1. PyTorch vs Pure-Python Reference Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float64, 1e-12)])
def test_torch_vs_reference_math_parity(dtype: torch.dtype, tol: float) -> None:
    torch.manual_seed(42)
    k_dim, v_dim, seq_len = 6, 5, 11

    x = torch.randn((seq_len, k_dim), dtype=dtype)
    assert torch.allclose(
        l2norm_torch(x),
        torch.tensor(l2norm(x.tolist()), dtype=dtype),
        atol=tol,
        rtol=tol,
    )

    g = torch.randn((seq_len, v_dim), dtype=dtype) * 3.0
    assert torch.allclose(
        softcap_silu_torch(g, tau=2.0),
        torch.tensor(softcap_silu(g.tolist(), tau=2.0), dtype=dtype),
        atol=tol,
        rtol=tol,
    )

    r = torch.randn((seq_len, v_dim), dtype=dtype)
    norm = StrataQRMSNormGated(v_dim, eps=1e-6, output_gate_softcap_limit=2.0).to(dtype=dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 1.5, v_dim, dtype=dtype))
    assert torch.allclose(
        norm(r, g),
        torch.tensor(rms_norm_gated(r.tolist(), g.tolist(), norm.weight.tolist()), dtype=dtype),
        atol=tol,
        rtol=tol,
    )

    # Gates parity
    e_log = torch.randn((seq_len, 2, k_dim), dtype=dtype)
    w_log = torch.randn((seq_len, 2, v_dim), dtype=dtype)
    f_pre = torch.randn((seq_len, 2, k_dim), dtype=dtype)
    s_log = torch.tensor([-0.2, 0.3], dtype=dtype)
    bias = torch.randn((2 * k_dim,), dtype=dtype)
    es_t, wr_t, ld_t = compute_gates_torch(e_log, w_log, f_pre, s_log, bias)
    es_r, wr_r, ld_r = compute_gates(
        e_log.tolist(), w_log.tolist(), f_pre.tolist(), s_log.tolist(), bias.tolist()
    )
    assert torch.allclose(es_t, torch.tensor(es_r, dtype=es_t.dtype), atol=tol, rtol=tol)
    assert torch.allclose(wr_t, torch.tensor(wr_r, dtype=wr_t.dtype), atol=tol, rtol=tol)
    assert torch.allclose(ld_t, torch.tensor(ld_r, dtype=ld_t.dtype), atol=tol, rtol=tol)

    # Single step, chunked WY, and snapshot read parity
    m0 = torch.randn((k_dim, v_dim), dtype=dtype)
    k_seq = torch.randn((seq_len, k_dim), dtype=dtype)
    v_seq = torch.randn((seq_len, v_dim), dtype=dtype)
    e_seq = torch.randn((seq_len, k_dim), dtype=dtype)
    w_seq = torch.randn((seq_len, v_dim), dtype=dtype)
    ld_seq = -F.softplus(torch.randn((seq_len, k_dim), dtype=dtype))

    step_t = stable_gdn2_step_torch(m0, k_seq[0], v_seq[0], e_seq[0], w_seq[0], ld_seq[0])
    step_r = torch.tensor(
        stable_gdn2_step(
            m0.tolist(),
            k_seq[0].tolist(),
            v_seq[0].tolist(),
            e_seq[0].tolist(),
            w_seq[0].tolist(),
            ld_seq[0].tolist(),
        ),
        dtype=step_t.dtype,
    )
    assert torch.allclose(step_t, step_r, atol=tol, rtol=tol)

    wy_t = stable_gdn2_chunk_wy_torch(m0, k_seq, v_seq, e_seq, w_seq, ld_seq, wy_tile_tokens=4)
    wy_r = torch.tensor(
        stable_gdn2_chunk_wy(
            m0.tolist(),
            k_seq.tolist(),
            v_seq.tolist(),
            e_seq.tolist(),
            w_seq.tolist(),
            ld_seq.tolist(),
            wy_tile_tokens=4,
        ),
        dtype=wy_t.dtype,
    )
    assert torch.allclose(wy_t, wy_r, atol=tol, rtol=tol)

    q_seq = torch.randn((seq_len, k_dim), dtype=dtype)
    read_t = memory_read_snapshot_torch(wy_t, q_seq, g, norm)
    read_r = torch.tensor(
        memory_read_snapshot(wy_r.tolist(), q_seq.tolist(), g.tolist(), norm.weight.tolist()),
        dtype=read_t.dtype,
    )
    assert torch.allclose(read_t, read_r, atol=tol, rtol=tol)


# ---------------------------------------------------------------------------
# 2. Chunked WY vs Sequence Equivalence (Gentle & Extreme Decays, Forward & Backward)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len", [0, 1, 17, 64, 65, 130])
@pytest.mark.parametrize("extreme_decay", [False, True])
def test_chunk_wy_vs_sequence_forward_and_backward_fp32(
    seq_len: int, extreme_decay: bool
) -> None:
    torch.manual_seed(123 + seq_len)
    bsz, heads, k_dim, v_dim = 2, 3, 8, 8

    m0_a = torch.randn((bsz, heads, k_dim, v_dim), requires_grad=True)
    k_a = torch.randn((bsz, heads, seq_len, k_dim), requires_grad=True)
    v_a = torch.randn((bsz, heads, seq_len, v_dim), requires_grad=True)
    e_a = torch.randn((bsz, heads, seq_len, k_dim), requires_grad=True)
    w_a = torch.randn((bsz, heads, seq_len, v_dim), requires_grad=True)
    if extreme_decay:
        ld_base = -5.0 * torch.rand((bsz, heads, seq_len, k_dim))
    else:
        ld_base = -0.01 * torch.rand((bsz, heads, seq_len, k_dim))
    ld_a = ld_base.clone().detach().requires_grad_(True)

    m0_b = m0_a.detach().clone().requires_grad_(True)
    k_b = k_a.detach().clone().requires_grad_(True)
    v_b = v_a.detach().clone().requires_grad_(True)
    e_b = e_a.detach().clone().requires_grad_(True)
    w_b = w_a.detach().clone().requires_grad_(True)
    ld_b = ld_a.detach().clone().requires_grad_(True)

    out_seq = stable_gdn2_sequence_torch(m0_a, k_a, v_a, e_a, w_a, ld_a)
    out_wy = stable_gdn2_chunk_wy_torch(m0_b, k_b, v_b, e_b, w_b, ld_b, wy_tile_tokens=64)

    assert torch.isfinite(out_wy).all()
    assert torch.allclose(out_seq, out_wy, atol=1e-5, rtol=1e-5)

    grad_out = torch.randn_like(out_seq)
    (out_seq * grad_out).sum().backward()
    (out_wy * grad_out).sum().backward()

    assert m0_a.grad is not None and m0_b.grad is not None
    assert torch.isfinite(m0_b.grad).all()
    assert torch.allclose(m0_a.grad, m0_b.grad, atol=1e-4, rtol=1e-4)

    seq_grads = (
        (k_a.grad, k_b.grad),
        (v_a.grad, v_b.grad),
        (e_a.grad, e_b.grad),
        (w_a.grad, w_b.grad),
        (ld_a.grad, ld_b.grad),
    )
    if seq_len == 0:
        for ga, gb in seq_grads:
            assert ga is None and gb is None
    else:
        for ga, gb in seq_grads:
            assert ga is not None and gb is not None
            assert torch.isfinite(gb).all()
            assert torch.allclose(ga, gb, atol=1e-4, rtol=1e-4)


def test_chunk_wy_polymorphic_shapes_including_mos() -> None:
    torch.manual_seed(7)
    for lead_shape in ((3,), (2, 3), (2, 2, 3)):
        k_dim, v_dim, seq_len = 4, 4, 9
        m0 = torch.randn((*lead_shape, k_dim, v_dim))
        k = torch.randn((*lead_shape, seq_len, k_dim))
        v = torch.randn((*lead_shape, seq_len, v_dim))
        e = torch.randn((*lead_shape, seq_len, k_dim))
        w = torch.randn((*lead_shape, seq_len, v_dim))
        ld = -0.1 * torch.rand((*lead_shape, seq_len, k_dim))
        out_seq = stable_gdn2_sequence_torch(m0, k, v, e, w, ld)
        out_wy = stable_gdn2_chunk_wy_torch(m0, k, v, e, w, ld, wy_tile_tokens=4)
        assert out_wy.shape == m0.shape
        assert torch.allclose(out_seq, out_wy, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Exact torch.autograd.gradcheck (FP64)
# ---------------------------------------------------------------------------


def test_autograd_gradcheck_fp64_gram_wy_read_and_block() -> None:
    torch.manual_seed(42)

    # _DecayedStrictLowerGram: gentle, steep, and zero-decay boundary
    for ld_scale in (0.0, 0.05, 3.0):
        u = torch.randn((2, 4, 4), dtype=torch.float64, requires_grad=True)
        ld = -ld_scale * torch.rand((2, 4, 4), dtype=torch.float64)
        g = torch.cumsum(ld, dim=-2).detach().requires_grad_(True)
        assert torch.autograd.gradcheck(_DecayedStrictLowerGram.apply, (u, g), eps=1e-6, atol=1e-5)

    # stable_gdn2_chunk_wy_torch across tile boundaries (T=5, tile=2)
    m0 = torch.randn((2, 3, 3), dtype=torch.float64, requires_grad=True)
    k = torch.randn((2, 5, 3), dtype=torch.float64, requires_grad=True)
    v = torch.randn((2, 5, 3), dtype=torch.float64, requires_grad=True)
    e = torch.randn((2, 5, 3), dtype=torch.float64, requires_grad=True)
    w = torch.randn((2, 5, 3), dtype=torch.float64, requires_grad=True)
    ld = (-0.2 * torch.rand((2, 5, 3), dtype=torch.float64)).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda s, kk, vv, ee, ww, ll: stable_gdn2_chunk_wy_torch(
            s, kk, vv, ee, ww, ll, wy_tile_tokens=2
        ),
        (m0, k, v, e, w, ld),
        eps=1e-6,
        atol=1e-5,
    )

    # memory_read_snapshot_torch
    q = torch.randn((1, 3, 2, 3), dtype=torch.float64, requires_grad=True)
    g_in = torch.randn((1, 3, 2, 3), dtype=torch.float64, requires_grad=True)
    o_w = torch.randn((3,), dtype=torch.float64, requires_grad=True)
    st = torch.randn((1, 2, 3, 3), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda s, qq, gg, ow: memory_read_snapshot_torch(s, qq, gg, ow),
        (st, q, g_in, o_w),
        eps=1e-6,
        atol=1e-5,
    )

    # End-to-end Qwen4MemoryBlock write -> read
    blk = Qwen4MemoryBlock(
        hidden_size=8, num_heads=2, head_dim=4, gate_rank=4, wy_tile_tokens=2, chunk_tokens=4
    ).to(dtype=torch.float64)
    x_commit = torch.randn((1, 4, 8), dtype=torch.float64, requires_grad=True)
    x_query = torch.randn((1, 2, 8), dtype=torch.float64, requires_grad=True)
    s0 = torch.randn((1, 2, 4, 4), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda xc, xq, s: blk.forward_read(
            xq, blk.forward_commit(xc, s, use_checkpoint=False)
        ),
        (x_commit, x_query, s0),
        eps=1e-6,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# 4. Windowed Gradient Checkpointing Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window_steps", [1, 2])
def test_windowed_checkpointing_matches_uncheckpointed(window_steps: int) -> None:
    torch.manual_seed(99)
    bsz, heads, seq_len, k_dim, v_dim = 1, 2, 40, 6, 6

    m0_a = torch.randn((bsz, heads, k_dim, v_dim), requires_grad=True)
    k_a = torch.randn((bsz, heads, seq_len, k_dim), requires_grad=True)
    v_a = torch.randn((bsz, heads, seq_len, v_dim), requires_grad=True)
    e_a = torch.randn((bsz, heads, seq_len, k_dim), requires_grad=True)
    w_a = torch.randn((bsz, heads, seq_len, v_dim), requires_grad=True)
    ld_a = (-0.05 * torch.rand((bsz, heads, seq_len, k_dim))).requires_grad_(True)

    m0_b = m0_a.detach().clone().requires_grad_(True)
    k_b = k_a.detach().clone().requires_grad_(True)
    v_b = v_a.detach().clone().requires_grad_(True)
    e_b = e_a.detach().clone().requires_grad_(True)
    w_b = w_a.detach().clone().requires_grad_(True)
    ld_b = ld_a.detach().clone().requires_grad_(True)

    out_plain = stable_gdn2_windowed_commit(
        m0_a, k_a, v_a, e_a, w_a, ld_a, chunk_tokens=16, wy_tile_tokens=8, window_steps=window_steps, use_checkpoint=False
    )
    out_ckpt = stable_gdn2_windowed_commit(
        m0_b, k_b, v_b, e_b, w_b, ld_b, chunk_tokens=16, wy_tile_tokens=8, window_steps=window_steps, use_checkpoint=True
    )
    assert torch.allclose(out_plain, out_ckpt, atol=1e-5, rtol=1e-5)

    grad_out = torch.randn_like(out_plain)
    (out_plain * grad_out).sum().backward()
    (out_ckpt * grad_out).sum().backward()
    for ga, gb in ((m0_a.grad, m0_b.grad), (k_a.grad, k_b.grad), (ld_a.grad, ld_b.grad)):
        assert ga is not None and gb is not None
        assert torch.allclose(ga, gb, atol=1e-5, rtol=1e-5)

    # Also verify Qwen4MemoryBlock.forward_commit checkpoint parity
    blk = Qwen4MemoryBlock(
        hidden_size=16, num_heads=2, head_dim=8, gate_rank=8, chunk_tokens=16, wy_tile_tokens=8
    )
    x_a = torch.randn((1, 36, 16), requires_grad=True)
    x_b = x_a.detach().clone().requires_grad_(True)
    s_plain = blk.forward_commit(x_a, None, window_steps=window_steps, use_checkpoint=False)
    s_ckpt = blk.forward_commit(x_b, None, window_steps=window_steps, use_checkpoint=True)
    assert torch.allclose(s_plain, s_ckpt, atol=1e-5, rtol=1e-5)

    g_s = torch.randn_like(s_plain)
    blk.zero_grad()
    (s_plain * g_s).sum().backward()
    grads_plain = {n: p.grad.clone() for n, p in blk.named_parameters() if p.grad is not None}

    blk.zero_grad()
    (s_ckpt * g_s).sum().backward()
    for n, p in blk.named_parameters():
        if n in grads_plain:
            assert p.grad is not None
            assert torch.allclose(grads_plain[n], p.grad, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 5. Qwen4MemoryBlock Architecture, Exact Param Count, QKV Bit-Parity & MoS
# ---------------------------------------------------------------------------


def test_qwen4_memory_block_canonical_param_count_on_meta_device() -> None:
    cfg = StrataQConfig()
    with torch.device("meta"):
        blk = Qwen4MemoryBlock.from_config(cfg)
    assert blk.param_count() == 45_093_136
    assert blk.param_count() * 10 == 450_931_360
    assert blk.param_count() == expected_memory_block_param_count(2048, 16, 256, 256, 1)
    assert blk.route_u is None and blk.experts is None
    assert set(dict(blk.named_parameters()).keys()) == {
        "in_proj.weight",
        "f_down.weight",
        "g_down.weight",
        "decay_scale_log",
        "decay_bias",
        "o_norm.weight",
    }


def test_qwen4_memory_block_qkv_bf16_bit_parity_and_mos() -> None:
    torch.manual_seed(55)
    blk = Qwen4MemoryBlock(hidden_size=32, num_heads=4, head_dim=8, gate_rank=8)
    x = torch.randn((2, 6, 32), dtype=torch.bfloat16)
    blk_bf16 = blk.to(dtype=torch.bfloat16)

    # Zero state yields exact zero readout for both 3D and 2D inputs
    zero_state = blk_bf16.allocate_empty_state(batch_size=2)
    out_zero = blk_bf16.forward_read(x, zero_state)
    assert out_zero.shape == (2, 6, 32)
    assert out_zero.dtype == torch.bfloat16
    assert torch.count_nonzero(out_zero) == 0

    out_2d = blk_bf16.forward_read(x[0], zero_state[0])
    assert out_2d.shape == (6, 32)
    assert torch.count_nonzero(out_2d) == 0

    # Verify full fused QKV GEMM bit-parity in BF16
    state_non_zero = torch.randn((2, 4, 8, 8), dtype=torch.float32)
    w = blk_bf16.width
    r = blk_bf16.gate_rank
    qkv = F.linear(x, blk_bf16.in_proj.weight[: 3 * w])
    q_expected = qkv[..., :w].reshape(2, 6, 4, 8)
    g_expected = blk_bf16.g_down(F.linear(x, blk_bf16.in_proj.weight[5 * w + r :])).reshape(
        2, 6, 4, 8
    )
    expected_read = memory_read_snapshot_torch(
        state_non_zero, q_expected, g_expected, blk_bf16.o_norm
    ).reshape(2, 6, w)
    actual_read = blk_bf16.forward_read(x, state_non_zero)
    assert torch.equal(actual_read, expected_read)

    # Mixed-dtype: BF16 backbone hidden_states + FP32 trainable adapter weights
    blk_fp32 = Qwen4MemoryBlock(hidden_size=32, num_heads=4, head_dim=8, gate_rank=8)
    s_mixed = blk_fp32.forward_commit(x, None, use_checkpoint=False)
    assert s_mixed.dtype == torch.float32
    out_mixed = blk_fp32.forward_read(x, s_mixed)
    assert out_mixed.dtype == torch.bfloat16
    assert out_mixed.shape == (2, 6, 32)
    out_mixed.float().pow(2).sum().backward()
    assert blk_fp32.in_proj.weight.grad is not None

    # MoS E=2 dense write + dense softmax read + router receives gradients
    mos = Qwen4MemoryBlock(
        hidden_size=16, num_heads=2, head_dim=4, gate_rank=4, num_memory_experts=2
    )
    assert mos.param_count() == expected_memory_block_param_count(16, 2, 4, 4, 2)
    xm = torch.randn((1, 5, 16))
    st_mos = mos.forward_commit(xm, None, use_checkpoint=False)
    assert st_mos.shape == (1, 2, 2, 4, 4)
    out_mos = mos.forward_read(xm, st_mos)
    assert out_mos.shape == (1, 5, 8)
    out_mos.pow(2).sum().backward()
    assert mos.route_u.weight.grad is not None


# ---------------------------------------------------------------------------
# 6. Appendix B.1-B.2 init_from_qwen4_attention Exact Interleaved & GQA Layout
# ---------------------------------------------------------------------------


def test_init_from_qwen4_attention_exact_interleaved_q_and_repeat_kv() -> None:
    hidden, num_heads, kv_heads, head_dim, gate_rank = 16, 8, 2, 4, 4
    w = num_heads * head_dim

    # Uniquely tag every head's query rows (+100*(h+1)) vs gate rows (-999*(h+1))
    q_proj = torch.zeros((num_heads, 2, head_dim, hidden))
    for h in range(num_heads):
        q_proj[h, 0] = float(100 * (h + 1)) + torch.arange(head_dim * hidden).reshape(
            head_dim, hidden
        ) * 1e-3
        q_proj[h, 1] = float(-999 * (h + 1))
    q_proj_weight = q_proj.reshape(num_heads * 2 * head_dim, hidden)

    # Uniquely tag KV head 0 (+10) vs KV head 1 (+20)
    k_proj_weight = torch.zeros((kv_heads, head_dim, hidden))
    v_proj_weight = torch.zeros((kv_heads, head_dim, hidden))
    k_proj_weight[0] = 10.0
    k_proj_weight[1] = 20.0
    v_proj_weight[0] = 30.0
    v_proj_weight[1] = 40.0
    k_flat = k_proj_weight.reshape(kv_heads * head_dim, hidden)
    v_flat = v_proj_weight.reshape(kv_heads * head_dim, hidden)

    blk = Qwen4MemoryBlock(
        hidden_size=hidden, num_heads=num_heads, head_dim=head_dim, gate_rank=gate_rank
    )
    blk.init_from_qwen4_attention(q_proj_weight, k_flat, v_flat, seed=42)

    # Verify Q extracted ONLY query halves (ZERO gate rows!)
    q_loaded = blk.in_proj.weight[:w].reshape(num_heads, head_dim, hidden)
    for h in range(num_heads):
        assert torch.allclose(q_loaded[h], q_proj[h, 0])
        assert (q_loaded[h] > 0.0).all()

    # Verify K & V tiled by contiguous head groups (0..3 -> kv0, 4..7 -> kv1)
    k_loaded = blk.in_proj.weight[w : 2 * w].reshape(num_heads, head_dim, hidden)
    v_loaded = blk.in_proj.weight[2 * w : 3 * w].reshape(num_heads, head_dim, hidden)
    for h in range(4):
        assert torch.all(k_loaded[h] == 10.0)
        assert torch.all(v_loaded[h] == 30.0)
    for h in range(4, 8):
        assert torch.all(k_loaded[h] == 20.0)
        assert torch.all(v_loaded[h] == 40.0)

    # Verify Appendix B.1-B.2 gate & decay initialization invariants
    erase_w = blk.in_proj.weight[3 * w : 4 * w]
    write_w = blk.in_proj.weight[4 * w : 5 * w]
    assert torch.equal(erase_w, write_w)
    assert torch.count_nonzero(blk.f_down.weight) == 0
    assert torch.count_nonzero(blk.decay_scale_log) == 0
    assert torch.all(blk.o_norm.weight == 1.0)
    assert blk.g_down.weight.std().item() < 0.01

    ln2 = math.log(2.0)
    for b_val in blk.decay_bias.tolist():
        hl = ln2 / softplus(b_val)
        assert 2048.0 - 1e-4 <= hl <= 32768.0 + 1e-4


# ---------------------------------------------------------------------------
# 7. parameter_groups & Adapter Save/Load Round-Trip (Safetensors & Pure Python)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_pure_python", [True, False])
def test_parameter_groups_and_adapter_save_load_roundtrip(
    tmp_path: Path, use_pure_python: bool
) -> None:
    cfg = StrataQConfig.from_json_file(
        Path(__file__).resolve().parents[2] / "configs" / "qwen4_tiny_synthetic_strataq.json"
    )
    b3 = Qwen4MemoryBlock.from_config(cfg, init_seed=11)
    b7 = Qwen4MemoryBlock.from_config(cfg, init_seed=22)

    groups = collect_memory_parameter_groups({3: b3, 7: b7}, weight_decay=0.01)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.01
    assert groups[1]["weight_decay"] == 0.0
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    decay_ids = {id(p) for p in groups[0]["params"]}
    assert no_decay_ids.isdisjoint(decay_ids)
    expected_no_decay = {
        id(b3.decay_bias),
        id(b3.decay_scale_log),
        id(b7.decay_bias),
        id(b7.decay_scale_log),
    }
    assert no_decay_ids == expected_no_decay
    assert len(no_decay_ids | decay_ids) == len(list(b3.parameters())) + len(list(b7.parameters()))

    # Save FP32 and BF16 adapters and verify bit-exact reload + canonical keys
    ckpt_path = tmp_path / f"adapter_pp_{use_pure_python}.safetensors"
    summary = save_strataq_adapter(
        {3: b3, 7: b7}, cfg, ckpt_path, use_pure_python=use_pure_python
    )
    assert summary["num_params"] == b3.param_count() + b7.param_count()

    b3_copy = Qwen4MemoryBlock.from_config(cfg, init_seed=999)
    b7_copy = Qwen4MemoryBlock.from_config(cfg, init_seed=888)
    load_info = load_strataq_adapter(
        {3: b3_copy, 7: b7_copy}, ckpt_path, strict=True, use_pure_python=use_pure_python
    )
    assert load_info["loaded_layers"] == [3, 7]
    assert load_info["missing_keys"] == []
    assert load_info["unexpected_keys"] == []

    for (n1, p1), (n2, p2) in zip(b3.named_parameters(), b3_copy.named_parameters(), strict=True):
        assert n1 == n2
        assert ADAPTER_KEY_REGEX.fullmatch(f"model.language_model.layers.3.self_attn.strataq.{n1}")
        assert ADAPTER_KEY_REGEX.fullmatch(f"model.language_model.layers.3.self_attn.memt.{n1}")
        assert torch.equal(p1, p2)

    # Strict load rejects missing/unexpected layer mismatch without partial mutation
    with pytest.raises(ValueError, match="mismatch"):
        load_strataq_adapter({3: b3_copy}, ckpt_path, strict=True, use_pure_python=use_pure_python)

    # BF16 cast save/load
    bf16_path = tmp_path / f"adapter_bf16_{use_pure_python}.safetensors"
    save_strataq_adapter(
        {3: b3}, cfg, bf16_path, dtype=torch.bfloat16, use_pure_python=use_pure_python
    )
    b3_bf16 = Qwen4MemoryBlock.from_config(cfg, init_seed=777).to(dtype=torch.bfloat16)
    load_strataq_adapter({3: b3_bf16}, bf16_path, strict=True, use_pure_python=use_pure_python)
    assert torch.equal(b3_bf16.in_proj.weight, b3.in_proj.weight.to(torch.bfloat16))


# ---------------------------------------------------------------------------
# 8. Iteration 2 Hardening Regression Tests (PyTorch)
# ---------------------------------------------------------------------------


def test_l2norm_eps_zero_and_compute_gates_head_axis_disambiguation() -> None:
    # l2norm_torch with eps=0.0 on zero rows must yield finite zeros (forward & backward)
    x_zero = torch.zeros((2, 4), dtype=torch.float32, requires_grad=True)
    y_zero = l2norm_torch(x_zero, eps=0.0)
    assert torch.isfinite(y_zero).all()
    assert torch.count_nonzero(y_zero) == 0
    y_zero.sum().backward()
    assert x_zero.grad is not None and torch.isfinite(x_zero.grad).all()

    # compute_gates_torch must reject ambiguous T == H when head_axis=None
    bsz, heads, seq_len, k_dim = 1, 4, 4, 3
    preact = torch.zeros((bsz, heads, seq_len, k_dim), dtype=torch.float64)
    scale_log = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    bias = torch.tensor([float(h) for h in range(heads) for _ in range(k_dim)], dtype=torch.float64)
    with pytest.raises(ValueError, match="Ambiguous head axis"):
        compute_gates_torch(preact, preact, preact, scale_log, bias)

    # Explicit head_axis=-3 resolves [B, H, T, K] cleanly
    _, _, ld_htk = compute_gates_torch(preact, preact, preact, scale_log, bias, head_axis=-3)
    expected_h0 = -math.exp(0.0) * math.log1p(1.0)
    expected_h3 = -math.exp(3.0) * (3.0 + math.log1p(math.exp(-3.0)))
    assert ld_htk[0, 0, 3, 0].item() == pytest.approx(expected_h0, rel=1e-12)
    assert ld_htk[0, 3, 0, 0].item() == pytest.approx(expected_h3, rel=1e-12)

    # Explicit head_axis=-2 resolves [B, T, H, K] cleanly
    _, _, ld_thk = compute_gates_torch(preact, preact, preact, scale_log, bias, head_axis=-2)
    assert ld_thk[0, 3, 0, 0].item() == pytest.approx(expected_h0, rel=1e-12)
    assert ld_thk[0, 0, 3, 0].item() == pytest.approx(expected_h3, rel=1e-12)


def test_step_autocast_guard_meta_gram_and_read_validation() -> None:
    torch.manual_seed(17)
    s0 = torch.randn((2, 8, 8), dtype=torch.float32)
    k = torch.randn((2, 8), dtype=torch.float32)
    v = torch.randn((2, 8), dtype=torch.float32)
    e = torch.randn((2, 8), dtype=torch.float32)
    w = torch.randn((2, 8), dtype=torch.float32)
    ld = -0.1 * torch.rand((2, 8), dtype=torch.float32)

    ref = stable_gdn2_step_torch(s0, k, v, e, w, ld)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        under_ac = stable_gdn2_step_torch(s0, k, v, e, w, ld)
    assert torch.allclose(ref, under_ac, atol=1e-6, rtol=1e-6)

    # _DecayedStrictLowerGram on meta tensors must not crash via .item()
    u_meta = torch.empty((1, 2, 4, 8), dtype=torch.float32, device="meta")
    g_meta = torch.empty((1, 2, 4, 8), dtype=torch.float32, device="meta")
    a_meta = _DecayedStrictLowerGram.apply(u_meta, g_meta)
    assert a_meta.device.type == "meta"
    assert tuple(a_meta.shape) == (1, 2, 4, 4)

    # memory_read_snapshot_torch raw Tensor o_norm validates eps >= 0 and tau > 0
    q = torch.randn((2, 4), dtype=torch.float32)
    g_in = torch.randn((2, 4), dtype=torch.float32)
    st = torch.randn((4, 4), dtype=torch.float32)
    ow = torch.ones((4,), dtype=torch.float32)
    with pytest.raises(ValueError, match="eps"):
        memory_read_snapshot_torch(st, q, g_in, ow, eps=-1e-6)
    with pytest.raises(ValueError, match="tau"):
        memory_read_snapshot_torch(st, q, g_in, ow, tau=0.0)
    with pytest.raises(ValueError, match="tau"):
        memory_read_snapshot_torch(st, q, g_in, ow, tau=-2.0)


def test_adapter_meta_device_rejection_bool_layer_keys_and_mos_meta(tmp_path: Path) -> None:
    cfg = StrataQConfig.from_json_file(
        Path(__file__).resolve().parents[2] / "configs" / "qwen4_tiny_synthetic_strataq.json"
    )
    # MoS block instantiation on meta device succeeds cleanly (route_u guarded)
    with torch.device("meta"):
        mos_meta = Qwen4MemoryBlock(
            hidden_size=16, num_heads=2, head_dim=4, gate_rank=4, num_memory_experts=2
        )
    assert mos_meta.route_u.weight.device.type == "meta"

    b3 = Qwen4MemoryBlock.from_config(cfg, init_seed=5)
    ckpt = tmp_path / "meta_guard.safetensors"
    save_strataq_adapter({3: b3}, cfg, ckpt, use_pure_python=True)

    # Bool layer keys rejected in save and load
    with pytest.raises(ValueError, match="not bool"):
        save_strataq_adapter({True: b3}, cfg, ckpt, use_pure_python=True)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="not bool"):
        load_strataq_adapter({True: b3}, ckpt, use_pure_python=True)  # type: ignore[dict-item]

    # Meta-device target block rejected BEFORE any weight copy
    with torch.device("meta"):
        b3_meta = Qwen4MemoryBlock.from_config(cfg)
    with pytest.raises(ValueError, match="meta-device"):
        load_strataq_adapter({3: b3_meta}, ckpt, strict=True, use_pure_python=True)

    # CUDA default device init test (executes on Colab GPU, skipped if no CUDA)
    if torch.cuda.is_available():
        with torch.device("cuda"):
            blk_cuda = Qwen4MemoryBlock(hidden_size=16, num_heads=2, head_dim=4, gate_rank=4)
        assert blk_cuda.in_proj.weight.is_cuda


def test_iter3_d2_bool_eps_tau_half_life_and_map_location_validation(tmp_path: Path) -> None:
    # StrataQRMSNormGated rejects bool, negative, NaN, Inf, and overflow for eps / tau
    for bad_eps in (True, False, -1e-6, float("nan"), float("inf"), 10**400):
        with pytest.raises(ValueError):
            StrataQRMSNormGated(4, eps=bad_eps)  # type: ignore[arg-type]
    for bad_tau in (True, False, 0.0, -2.0, float("nan"), float("inf"), 10**400):
        with pytest.raises(ValueError):
            StrataQRMSNormGated(4, output_gate_softcap_limit=bad_tau)  # type: ignore[arg-type]

    # Qwen4MemoryBlock rejects bool / non-finite / overflow for float hyperparameters
    for bad_kw in (
        {"rms_norm_eps": True},
        {"rms_norm_eps": False},
        {"rms_norm_eps": float("nan")},
        {"output_gate_softcap_limit": True},
        {"output_gate_softcap_limit": float("inf")},
        {"half_life_min": True},
        {"half_life_max": True},
        {"half_life_min": float("nan")},
        {"half_life_max": 10**400},
    ):
        with pytest.raises(ValueError):
            Qwen4MemoryBlock(hidden_size=16, num_heads=2, head_dim=4, gate_rank=4, **bad_kw)

    # load_strataq_adapter rejects bool & meta map_location uniformly across both loaders
    cfg = StrataQConfig.from_json_file(
        Path(__file__).resolve().parents[2] / "configs" / "qwen4_tiny_synthetic_strataq.json"
    )
    b3 = Qwen4MemoryBlock.from_config(cfg, init_seed=9)
    ckpt = tmp_path / "map_loc_guard.safetensors"
    save_strataq_adapter({3: b3}, cfg, ckpt, use_pure_python=True)

    for use_py in (True, False):
        for bad_loc in (True, False, "meta", "meta:0", torch.device("meta")):
            with pytest.raises(ValueError):
                load_strataq_adapter({3: b3}, ckpt, map_location=bad_loc, use_pure_python=use_py)


def test_iter5_windowed_commit_and_sequence_validate_shapes_at_zero_seq_len() -> None:
    state = torch.zeros((2, 4, 5), dtype=torch.float32)
    k0 = torch.zeros((2, 0, 4), dtype=torch.float32)
    v0 = torch.zeros((2, 0, 5), dtype=torch.float32)
    e0 = torch.zeros((2, 0, 4), dtype=torch.float32)
    w0 = torch.zeros((2, 0, 5), dtype=torch.float32)
    ld0 = torch.zeros((2, 0, 4), dtype=torch.float32)

    for fn in (stable_gdn2_sequence_torch, stable_gdn2_chunk_wy_torch, stable_gdn2_windowed_commit):
        out = fn(state, k0, v0, e0, w0, ld0)
        assert out.shape == (2, 4, 5)

        # Mismatched seq_len on v/e/w/ld must raise ValueError even when k has seq_len == 0
        with pytest.raises(ValueError):
            fn(state, k0, torch.zeros((2, 2, 5)), e0, w0, ld0)
        with pytest.raises(ValueError):
            fn(state, k0, v0, torch.zeros((2, 1, 4)), w0, ld0)
        # Mismatched channel dim or leading dim must raise ValueError at seq_len == 0
        with pytest.raises(ValueError):
            fn(state, k0, torch.zeros((2, 0, 6)), e0, w0, ld0)
        with pytest.raises(ValueError):
            fn(state, k0, v0, e0, w0, torch.zeros((3, 0, 4)))
        # 1D tensor rejected cleanly with ValueError
        with pytest.raises(ValueError):
            fn(
                torch.zeros((4, 5)),
                torch.zeros((0, 4)),
                torch.zeros((0, 5)),
                torch.zeros((4,)),
                torch.zeros((0, 5)),
                torch.zeros((0, 4)),
            )


def test_iter6_chunk_wy_torch_neg_inf_hard_reset_fwd_and_bwd_parity() -> None:
    # 1) Exact T=1 and T=2 Challenger 1 reproducers in both float32 and float64 (fwd + bwd)
    for dtype in (torch.float32, torch.float64):
        atol = 1e-5 if dtype == torch.float32 else 1e-11
        st = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
        k1 = torch.tensor([[1.0, 0.5]], dtype=dtype)
        v1 = torch.tensor([[0.5, -0.5]], dtype=dtype)
        e1 = torch.zeros_like(k1)
        w1 = torch.zeros_like(v1)
        ld1 = torch.tensor([[float("-inf"), -0.5]], dtype=dtype)

        seq1 = stable_gdn2_sequence_torch(st, k1, v1, e1, w1, ld1)
        wy1 = stable_gdn2_chunk_wy_torch(st, k1, v1, e1, w1, ld1, wy_tile_tokens=2)
        assert torch.isfinite(wy1).all()
        assert torch.allclose(wy1, seq1, atol=atol, rtol=atol)

        # T=2 with alternating -inf resets and finite autograd parity
        k2 = torch.tensor([[1.0, 0.5], [0.2, 0.9]], dtype=dtype)
        v2 = torch.tensor([[0.5, -0.5], [1.0, 2.0]], dtype=dtype)
        e2 = torch.tensor([[0.1, -0.2], [0.3, 0.4]], dtype=dtype)
        w2 = torch.tensor([[-0.1, 0.2], [0.5, -0.3]], dtype=dtype)
        ld2 = torch.tensor([[float("-inf"), -0.5], [-0.5, float("-inf")]], dtype=dtype)
        grad_out = torch.tensor([[0.7, -0.3], [0.4, 1.1]], dtype=dtype)

        seq_args = [t.clone().detach().requires_grad_(True) for t in (st, k2, v2, e2, w2, ld2)]
        wy_args = [t.clone().detach().requires_grad_(True) for t in (st, k2, v2, e2, w2, ld2)]

        seq_out = stable_gdn2_sequence_torch(*seq_args)
        wy_out = stable_gdn2_chunk_wy_torch(*wy_args, wy_tile_tokens=2)
        assert torch.isfinite(wy_out).all()
        assert torch.allclose(wy_out, seq_out, atol=atol, rtol=atol)

        (seq_out * grad_out).sum().backward()
        (wy_out * grad_out).sum().backward()
        for s_arg, w_arg in zip(seq_args, wy_args, strict=True):
            assert s_arg.grad is not None and w_arg.grad is not None
            assert torch.isfinite(w_arg.grad).all()
            assert torch.allclose(w_arg.grad, s_arg.grad, atol=atol, rtol=atol)

    # 2) Multi-tile, rectangular K != V, 4D batched, -inf / -1000 / -1e38 / -800 hard resets
    gen = torch.Generator().manual_seed(2026)
    for dtype, extreme_val in ((torch.float32, -1e38), (torch.float64, -800.0)):
        atol = 1e-4 if dtype == torch.float32 else 1e-10
        st_b = torch.randn((2, 2, 3, 4), generator=gen, dtype=dtype)
        k_b = torch.randn((2, 2, 6, 3), generator=gen, dtype=dtype)
        v_b = torch.randn((2, 2, 6, 4), generator=gen, dtype=dtype)
        e_b = torch.randn((2, 2, 6, 3), generator=gen, dtype=dtype)
        w_b = torch.randn((2, 2, 6, 4), generator=gen, dtype=dtype)
        ld_b = -torch.rand((2, 2, 6, 3), generator=gen, dtype=dtype) - 0.05
        ld_b[0, 0, 0, 0] = float("-inf")
        ld_b[0, 0, 2, 1] = float("-inf")
        ld_b[0, 1, 1, 2] = -1000.0
        ld_b[1, 0, 3, 0] = extreme_val
        ld_b[1, 1, 4, 1] = float("-inf")
        ld_b[1, 1, 5, 1] = float("-inf")
        grad_w = torch.randn((2, 2, 3, 4), generator=gen, dtype=dtype)

        seq_ref_args = [
            t.clone().detach().requires_grad_(True) for t in (st_b, k_b, v_b, e_b, w_b, ld_b)
        ]
        seq_ref = stable_gdn2_sequence_torch(*seq_ref_args)
        (seq_ref * grad_w).sum().backward()

        for tile in (1, 2, 4, 64):
            wy_run_args = [
                t.clone().detach().requires_grad_(True) for t in (st_b, k_b, v_b, e_b, w_b, ld_b)
            ]
            wy_out = stable_gdn2_chunk_wy_torch(*wy_run_args, wy_tile_tokens=tile)
            assert torch.isfinite(wy_out).all()
            assert torch.allclose(wy_out, seq_ref, atol=atol, rtol=atol)

            (wy_out * grad_w).sum().backward()
            for s_arg, w_arg in zip(seq_ref_args, wy_run_args, strict=True):
                assert s_arg.grad is not None and w_arg.grad is not None
                assert torch.isfinite(w_arg.grad).all()
                assert torch.allclose(w_arg.grad, s_arg.grad, atol=atol, rtol=atol)

    # 3) _DecayedStrictLowerGram exact autograd.gradcheck with segment breaks (3-arg) & 2-arg compat
    u_g = torch.randn((2, 5, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    g_g = -torch.cumsum(torch.rand((2, 5, 4), generator=gen, dtype=torch.float64), dim=-2)
    g_g = g_g.detach().requires_grad_(True)
    seg_g = torch.tensor(
        [
            [[0, 0, 1, 0], [0, 1, 1, 0], [1, 1, 1, 0], [1, 2, 1, 1], [1, 2, 2, 1]],
            [[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 1, 0], [2, 1, 1, 0], [2, 1, 1, 1]],
        ],
        dtype=torch.int64,
    )
    assert torch.autograd.gradcheck(
        lambda u_in, g_in: _DecayedStrictLowerGram.apply(u_in, g_in, seg_g),
        (u_g, g_g),
        eps=1e-6,
        atol=1e-6,
    )
    assert torch.autograd.gradcheck(
        _DecayedStrictLowerGram.apply, (u_g, g_g), eps=1e-6, atol=1e-6
    )

    # 4) NaN propagation parity: NaN log_decay must never be silently masked as a reset
    st_n = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    k_n = torch.tensor([[1.0, 0.5], [0.2, 0.9]], dtype=torch.float32)
    v_n = torch.tensor([[0.5, -0.5], [1.0, 2.0]], dtype=torch.float32)
    e_n = torch.zeros_like(k_n)
    w_n = torch.zeros_like(v_n)
    ld_n = torch.tensor([[float("nan"), -0.5], [-0.2, -0.3]], dtype=torch.float32)
    seq_nan = stable_gdn2_sequence_torch(st_n, k_n, v_n, e_n, w_n, ld_n)
    wy_nan = stable_gdn2_chunk_wy_torch(st_n, k_n, v_n, e_n, w_n, ld_n, wy_tile_tokens=2)
    assert torch.isnan(seq_nan).any()
    assert torch.isnan(wy_nan).any()
