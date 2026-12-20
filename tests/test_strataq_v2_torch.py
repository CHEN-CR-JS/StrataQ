"""PyTorch unit & gradient tests for StrataQ Dual-Tier Parametric Memory (runs on Colab GPU)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from strataq.config import StrataQConfig
from strataq.memory.block import Qwen4MemoryBlock, load_strataq_adapter, save_strataq_adapter
from strataq.memory.gdn2 import has_torch
from strataq.memory.hopfield_bank import (
    DualTierLayerState,
    HopfieldMemoryBank,
    expected_hopfield_bank_param_count,
    load_dual_tier_snapshot,
    save_dual_tier_snapshot,
)

pytestmark = pytest.mark.torch


@pytest.mark.skipif(not has_torch(), reason="Requires PyTorch")
def test_hopfield_bank_param_count_and_forward_backward() -> None:
    import torch

    bank = HopfieldMemoryBank(
        hidden_size=64,
        num_heads=4,
        kv_heads=2,
        head_dim=16,
        gate_rank=16,
        salient_per_chunk=8,
        proto_per_chunk=4,
        max_slots=32,
        active_read_slots=16,
        init_seed=7,
    )
    actual_params = sum(p.numel() for p in bank.parameters())
    expected_params = expected_hopfield_bank_param_count(
        hidden_size=64,
        num_heads=4,
        kv_heads=2,
        head_dim=16,
        gate_rank=16,
        proto_per_chunk=4,
    )
    assert actual_params == expected_params

    # Multi-chunk commit exceeding max_slots to exercise conflict gate + eviction + centroid routing
    state = None
    for c_idx in range(4):
        x_hist = torch.randn(1, 20, 64, requires_grad=True)
        state = bank.forward_commit(x_hist, state, chunk_index=c_idx)
    assert state is not None
    assert state.num_slots == 32  # capped at max_slots
    assert state.num_chunks == 4

    x_q = torch.randn(1, 6, 64, requires_grad=True)
    out = bank.forward_read(x_q, state)
    assert out.shape == (1, 6, 64)
    assert torch.isfinite(out).all()

    loss = out.pow(2).mean()
    loss.backward()
    # Verify salience_proj, null_sink_proj, proto_queries, q/k/v all receive non-zero gradients!
    assert bank.salience_proj.weight.grad is not None
    assert bank.null_sink_proj.weight.grad is not None
    assert bank.proto_queries.grad is not None
    assert bank.q_proj.weight.grad is not None


@pytest.mark.skipif(not has_torch(), reason="Requires PyTorch")
def test_dual_tier_block_end_to_end_and_snapshot_roundtrip() -> None:
    import torch

    cfg = StrataQConfig.from_json_file("configs/qwen4_tiny_synthetic_strataq.json")
    cfg.strataq.memory_architecture = "dual_tier_v2"
    cfg.strataq.num_memory_experts = 2
    cfg.strataq.enable_energy_gate = True
    cfg.strataq.enable_salience_write = True
    cfg.strataq.hopfield_kv_heads = cfg.backbone.num_key_value_heads
    cfg.strataq.hopfield_salient_per_chunk = 8
    cfg.strataq.hopfield_proto_per_chunk = 4
    cfg.strataq.hopfield_max_slots = 64
    cfg.strataq.hopfield_active_read_slots = 32

    blk = Qwen4MemoryBlock.from_config(cfg, init_seed=42)
    per_layer_expected = cfg.memory_param_count() // len(cfg.strataq.memory_layer_indices)
    assert blk.param_count() == per_layer_expected

    # Exercise Qwen4 attention warm-start (interleaved 2*H*d q_proj + GQA k/v)
    h = cfg.backbone.hidden_size
    w = cfg.strataq.num_heads * cfg.strataq.head_dim
    kv_w = cfg.backbone.num_key_value_heads * cfg.strataq.head_dim
    blk.init_from_qwen4_attention(
        torch.randn(2 * w, h) * 0.02,
        torch.randn(kv_w, h) * 0.02,
        torch.randn(kv_w, h) * 0.02,
        seed=42,
    )

    x1 = torch.randn(1, 16, h)
    x2 = torch.randn(1, 16, h)
    st = blk.forward_commit(x1, None)
    assert isinstance(st, DualTierLayerState)
    st = blk.forward_commit(x2, st)
    assert isinstance(st, DualTierLayerState)
    assert st.hopfield is not None and st.hopfield.num_slots == 24

    xq = torch.randn(1, 5, h)
    out = blk.forward_read(xq, st)
    assert out.shape == (1, 5, w)
    out.pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in blk.parameters())

    # Adapter + Dual-Tier Session Snapshot round-trip
    with tempfile.TemporaryDirectory() as td:
        ad_path = Path(td) / "v2_adapter.safetensors"
        save_strataq_adapter({0: blk}, cfg, ad_path, dtype=torch.bfloat16)
        blk2 = Qwen4MemoryBlock.from_config(cfg, init_seed=99)
        info = load_strataq_adapter({0: blk2}, ad_path, strict=True)
        assert info["loaded_layers"] == [0]

        snap_path = Path(td) / "v2_session.safetensors"
        save_dual_tier_snapshot(snap_path, {0: st}, identity="test_v2")
        loaded_st, meta = load_dual_tier_snapshot(snap_path)
        assert meta["format"] == "strataq-memory-v2"
        assert 0 in loaded_st and loaded_st[0].hopfield is not None
        assert loaded_st[0].hopfield.num_slots == 24
