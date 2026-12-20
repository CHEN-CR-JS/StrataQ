"""Deterministic Zero-Bloat & FakeTorchNPU Contract Tests for Huawei Ascend DaVinci NPU Backend.

Verifies:
1. DaVinci Cube (16x16 BF16, 16x32 INT8) & 32-byte UB DMA zero-padding alignment + 64 KiB UB GDN fit.
2. Deployment planning across Ascend 910B (64GB), 910B4 (32GB), 910C (128GB), 950 (144GB), and 310P.
3. OCP float8_e4m3fn bit-level decoding, 128x128 block dequantization, SmoothQuant migration scales,
   and DaVinci ACL_FORMAT_FRACTAL_NZ ([K1, N1, N0=16, K0=32]) exact pack/unpack round-trips.
4. DeepSeek-style EPLB (Expert Parallelism Load Balancer) hot-expert replication & Zipfian balance.
5. TileLang-Ascend (@tilelang.jit is_npu=True) UB-resident GDN & Chunk-64 WY Stable-GDN-2 AST validity.
6. CLI `python -m strataq plan-ascend` JSON & human-readable execution + Ascend config strict check.
7. Optional PyTorch + `FakeTorchNPU` contract tests (auto-skipped only when `torch` is absent locally).
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    import pytest
except ImportError:  # Zero-bloat local stdlib fallback when pytest is not installed

    class _DummyMark:
        def __getattr__(self, _name: str) -> Any:
            return lambda fn: fn

    class _DummyPytest:
        mark = _DummyMark()

        @staticmethod
        @contextlib.contextmanager
        def raises(exc_type: Any) -> Any:
            try:
                yield
            except exc_type:
                return
            raise AssertionError(f"Expected {exc_type} to be raised")

        @staticmethod
        def importorskip(mod_name: str) -> Any:
            import importlib

            return importlib.import_module(mod_name)

        class MonkeyPatch:
            pass

        class CaptureFixture:
            def __class_getitem__(cls, _item: Any) -> Any:
                return cls

    pytest = _DummyPytest()  # type: ignore[assignment]

from strataq.ascend import (
    ACL_FORMAT_FRACTAL_NZ,
    ASCEND_NPU_SPECS,
    apply_cann_env_tuning,
    build_recommended_cann_env,
    build_tilelang_ascend_gdn_recurrent_source,
    build_tilelang_ascend_strataq_wy_chunk_source,
    compute_smoothquant_scales_py,
    decode_e4m3fn_byte,
    dequant_fp8_blockwise_2d_py,
    infer_ascend_sku_from_backend,
    pack_fractal_nz_int8_py,
    plan_ascend_deployment,
    plan_eplb_expert_placement,
    unpack_fractal_nz_int8_py,
    verify_davinci_cube_alignment,
)
from strataq.ascend.npu_runtime import AcceleratorBackendInfo
from strataq.cli import main as cli_main
from strataq.config import ConfigValidationError, StrataQConfig


# ---------------------------------------------------------------------------
# Tier 1 & 2: Pure-Python Hardware Planner, Cube Alignment & CANN Env Tests
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_qwen4_strataq_zero_padding_davinci_cube_and_64kb_ub_fit() -> None:
    cfg = StrataQConfig()
    rep = verify_davinci_cube_alignment(cfg, ub_kb_per_core=192)
    assert rep.zero_padding_bf16_cube is True
    assert rep.zero_padding_int8_cube is True
    assert rep.zero_padding_ub_32b is True
    assert rep.gdn_per_head_state_kb_fp32 == 64.0
    assert rep.gdn_state_fits_single_core_ub is True
    for dim_info in rep.dimension_audit.values():
        assert dim_info["padding_elements_needed"] == 0


@pytest.mark.tier1
def test_plan_ascend_910b_single_card_auto_transcodes_fp8_to_w8a8() -> None:
    cfg = StrataQConfig.from_json_file(
        REPO_ROOT / "configs" / "qwen4_35b_a3b_ascend_910b_w8a8_strataq.json"
    )
    plan = plan_ascend_deployment(cfg, npu_sku="Ascend_910B_64GB", num_cards=1, mode="infer")
    assert plan.feasible is True
    assert plan.requires_fp8_to_w8a8_transcode is True
    assert plan.effective_weight_format == "w8a8_smooth_int8"
    assert plan.effective_compute_dtype == "bf16"
    assert plan.estimated_hbm_per_card_gb < 48.0
    l1_mib = getattr(plan, "active_strataq_l1_mib", getattr(plan, "active_memt_l1_mib", None))
    assert l1_mib is not None and l1_mib <= 320.0
    assert plan.ple_placement == "host_ddr_pinned_async_h2d"
    assert plan.roofline_c1_tok_per_s > 20.0
    assert plan.roofline_batch32_tok_per_s > plan.roofline_c1_tok_per_s


@pytest.mark.tier1
def test_plan_ascend_910c_dual_die_bf16_and_950_native_fp8() -> None:
    cfg_bf16 = StrataQConfig.from_json_file(
        REPO_ROOT / "configs" / "qwen4_35b_a3b_ascend_910c_bf16_strataq.json"
    )
    plan_910c = plan_ascend_deployment(cfg_bf16, npu_sku="Ascend_910C_128GB", num_cards=1, mode="infer")
    assert plan_910c.feasible is True
    assert plan_910c.total_dies == 2
    assert plan_910c.tp_size == 2
    assert plan_910c.ep_size == 2
    assert plan_910c.effective_weight_format == "bf16"
    assert plan_910c.requires_fp8_to_w8a8_transcode is False
    assert plan_910c.cann_env["HCCL_OP_EXPANSION_MODE"] == "AIV"

    cfg_fp8 = StrataQConfig.from_json_file(
        REPO_ROOT / "configs" / "qwen4_35b_a3b_ascend_910b_w8a8_strataq.json"
    )
    plan_950 = plan_ascend_deployment(cfg_fp8, npu_sku="Ascend_950_144GB", num_cards=1, mode="infer")
    assert plan_950.feasible is True
    assert plan_950.effective_weight_format == "fp8_e4m3_native"
    assert plan_950.requires_fp8_to_w8a8_transcode is False


@pytest.mark.tier2
def test_plan_ascend_310p_fp16_fallback_and_invalid_sku_rejection() -> None:
    cfg = StrataQConfig.from_json_file(
        REPO_ROOT / "configs" / "qwen4_35b_a3b_ascend_910b_w8a8_strataq.json"
    )
    plan_310p = plan_ascend_deployment(cfg, npu_sku="Ascend_310P_Duo_48GB", num_cards=2, mode="infer")
    assert plan_310p.effective_compute_dtype == "fp16"
    assert any("lacks BF16 Cube support" in w for w in plan_310p.warnings)

    with pytest.raises(ConfigValidationError):
        plan_ascend_deployment(cfg, npu_sku="Unknown_NPU_999")


@pytest.mark.tier1
def test_cann_env_builder_and_sku_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = ASCEND_NPU_SPECS["Ascend_910C_128GB"]
    env = build_recommended_cann_env(spec, total_dies=2, enable_aclgraph=True)
    assert env["TASK_QUEUE_ENABLE"] == "2"
    assert env["ACL_OP_INIT_MODE"] == "1"
    assert "expandable_segments:True" in env["PYTORCH_NPU_ALLOC_CONF"]
    assert env["HCCL_OP_EXPANSION_MODE"] == "AIV"

    monkeypatch.delenv("TASK_QUEUE_ENABLE", raising=False)
    applied = apply_cann_env_tuning("Ascend_910B_64GB", total_dies=1)
    assert applied["TASK_QUEUE_ENABLE"] == "2"

    info_910c = AcceleratorBackendInfo(
        backend="npu",
        device_str="npu:0",
        device_name="Ascend910_93",
        device_count=1,
        total_memory_gb=128.0,
        soc_or_arch="Ascend910_93",
        supports_bf16=True,
        supports_native_fp8=False,
        has_torch_npu=True,
        has_tilelang=True,
        has_torchair=True,
    )
    assert infer_ascend_sku_from_backend(info_910c) == "Ascend_910C_128GB"


# ---------------------------------------------------------------------------
# Tier 1 & 2: Pure-Python E4M3FN, SmoothQuant & DaVinci FRACTAL_NZ Tests
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_e4m3fn_bit_level_decode_and_blockwise_dequant() -> None:
    assert ACL_FORMAT_FRACTAL_NZ == 29
    assert decode_e4m3fn_byte(0x00) == 0.0
    assert decode_e4m3fn_byte(0x80) == -0.0
    # exp=7 (0b0111 << 3 = 0x38), mant=0 -> 1.0 * 2^0 = 1.0
    assert decode_e4m3fn_byte(0x38) == 1.0
    # sign=1, exp=8 (0x40), mant=4 (0.5) -> -1.5 * 2^1 = -3.0
    assert decode_e4m3fn_byte(0xC4) == -3.0
    # Max normal E4M3FN: exp=15 (0x78), mant=6 (0.75) -> 1.75 * 2^8 = 448.0
    assert decode_e4m3fn_byte(0x7E) == 448.0
    # NaN: 0x7F and 0xFF
    assert math.isnan(decode_e4m3fn_byte(0x7F))
    assert math.isnan(decode_e4m3fn_byte(0xFF))

    mat = [[0x38, 0x38, 0xC4, 0xC4], [0x38, 0x38, 0xC4, 0xC4]]
    scales = [[2.0, 0.5]]
    deq = dequant_fp8_blockwise_2d_py(mat, scales, block_rows=2, block_cols=2)
    assert deq == [[2.0, 2.0, -1.5, -1.5], [2.0, 2.0, -1.5, -1.5]]


@pytest.mark.tier1
def test_smoothquant_scales_and_fractal_nz_exact_roundtrip_py() -> None:
    scales = compute_smoothquant_scales_py([16.0, 4.0, 1.0], [1.0, 4.0, 16.0], alpha=0.5)
    assert math.isclose(scales[0], 4.0, rel_tol=1e-6)
    assert math.isclose(scales[1], 1.0, rel_tol=1e-6)
    assert math.isclose(scales[2], 0.25, rel_tol=1e-6)

    # Test both exact DaVinci multiple (32x64) and unaligned edge matrix (19x37)
    for n_rows, k_cols in ((32, 64), (19, 37)):
        orig = [[((r * 37 + c * 13) % 255) - 127 for c in range(k_cols)] for r in range(n_rows)]
        nz, shape = pack_fractal_nz_int8_py(orig)
        assert len(nz) == math.ceil(k_cols / 32)
        assert len(nz[0]) == math.ceil(n_rows / 16)
        assert len(nz[0][0]) == 16
        assert len(nz[0][0][0]) == 32
        restored = unpack_fractal_nz_int8_py(nz, shape)
        assert restored == orig


# ---------------------------------------------------------------------------
# Tier 1 & 3: DeepSeek-Style EPLB Load Balancer & TileLang-Ascend DSL AST
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_eplb_reduces_zipfian_256_expert_imbalance() -> None:
    # Skewed Zipfian routing load where first 16 experts carry massive hot traffic
    loads = [100.0 / ((i + 1) ** 0.85) for i in range(256)]
    plan = plan_eplb_expert_placement(loads, ep_size=4, redundant_slots_per_die=4)
    assert plan.num_logical_experts == 256
    assert plan.ep_size == 4
    assert plan.slots_per_die == 68
    assert plan.total_physical_slots == 272
    assert all(len(d) == 68 for d in plan.die_to_logical_experts)
    # Every logical expert 0..255 must map to >= 1 physical slot
    assert all(len(slots) >= 1 for slots in plan.logical_to_physical_slots)
    assert plan.replica_counts[0] > 1
    assert plan.before_imbalance_ratio > 1.8
    assert plan.after_imbalance_ratio < 1.05


@pytest.mark.tier1
def test_tilelang_ascend_generated_sources_are_valid_npu_dsl_ast() -> None:
    gdn_src = build_tilelang_ascend_gdn_recurrent_source(
        num_k_heads=16, num_v_heads=32, head_k_dim=128, head_v_dim=128
    )
    wy_src = build_tilelang_ascend_strataq_wy_chunk_source(
        num_heads=16, head_dim=256, wy_tile_tokens=64, softcap_limit=2.0
    )
    tree_gdn = ast.parse(gdn_src)
    tree_wy = ast.parse(wy_src)
    assert tree_gdn.body and tree_wy.body
    assert 'target="ascend"' in gdn_src
    assert "is_npu=True" in gdn_src
    assert "T.alloc_ub((dk, dv)" in gdn_src
    assert 'T.Scope("C")' in wy_src
    assert 'T.Scope("V")' in wy_src
    assert "T.tanh(silu_g / softcap_tau)" in wy_src


# ---------------------------------------------------------------------------
# Tier 4: CLI `plan-ascend` & Strict Ascend Config Validation
# ---------------------------------------------------------------------------


@pytest.mark.tier4
def test_cli_validate_and_plan_ascend_json(capsys: pytest.CaptureFixture[str]) -> None:
    cfg_910b = str(REPO_ROOT / "configs" / "qwen4_35b_a3b_ascend_910b_w8a8_strataq.json")
    cfg_910c = str(REPO_ROOT / "configs" / "qwen4_35b_a3b_ascend_910c_bf16_strataq.json")

    assert cli_main(["validate-config", "--config", cfg_910b, "--strict"]) == 0
    _ = capsys.readouterr()
    assert cli_main(["validate-config", "--config", cfg_910c, "--strict"]) == 0
    _ = capsys.readouterr()

    rc = cli_main(
        [
            "plan-ascend",
            "--config",
            cfg_910b,
            "--npu",
            "Ascend_910B_64GB",
            "--num-cards",
            "1",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["feasible"] is True
    assert payload["effective_weight_format"] == "w8a8_smooth_int8"
    assert payload["cube_alignment"]["gdn_state_fits_single_core_ub"] is True


# ---------------------------------------------------------------------------
# Optional PyTorch + FakeTorchNPU End-to-End CANN Operator Contract Tests
# ---------------------------------------------------------------------------


def _build_fake_torch_npu(torch: Any) -> Any:
    """Deterministic Huawei CANN `torch_npu` hardware-contract simulator on CPU tensors."""
    F = pytest.importorskip("torch.nn.functional")
    call_counts: dict[str, int] = {
        "npu_dynamic_quant": 0,
        "npu_quant_matmul": 0,
        "npu_moe_init_routing_v2": 0,
        "npu_grouped_matmul": 0,
        "npu_swiglu": 0,
        "npu_moe_finalize_routing": 0,
        "npu_fused_infer_attention_score": 0,
        "npu_rms_norm": 0,
    }

    def npu_dynamic_quant(x: Any) -> tuple[Any, Any]:
        call_counts["npu_dynamic_quant"] += 1
        xf = x.float()
        scale = (xf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
        xq = torch.clamp(torch.round(xf / scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
        return xq, scale

    def npu_quant_matmul(
        x1: Any,
        x2: Any,
        scale: Any,
        *,
        pertoken_scale: Any = None,
        bias: Any = None,
        output_dtype: Any = None,
    ) -> Any:
        call_counts["npu_quant_matmul"] += 1
        acc = torch.matmul(x1.float(), x2.float())
        deq = scale.float().unsqueeze(0)
        if pertoken_scale is not None:
            deq = pertoken_scale.float().unsqueeze(-1) * deq
        out = acc * deq
        if bias is not None:
            out = out + bias.float()
        return out.to(dtype=output_dtype or torch.bfloat16)

    def npu_moe_init_routing_v2(
        x: Any,
        expert_idx: Any,
        *,
        active_num: int,
        expert_num: int,
        **_: Any,
    ) -> tuple[Any, Any, Any]:
        call_counts["npu_moe_init_routing_v2"] += 1
        n_tok, k_sel = expert_idx.shape
        flat_exp = expert_idx.reshape(-1)
        sorted_pos = torch.argsort(flat_exp, stable=True)
        tok_ids = sorted_pos // k_sel
        expanded_x = x[tok_ids]
        inv_row = torch.empty_like(sorted_pos, dtype=torch.int32)
        inv_row[sorted_pos] = torch.arange(active_num, dtype=torch.int32, device=x.device)
        counts = torch.bincount(flat_exp.long(), minlength=expert_num).to(torch.int64)
        return expanded_x, inv_row, counts

    def npu_grouped_matmul(
        x_list: list[Any],
        w_list: list[Any],
        *,
        group_list: Any,
        scale: list[Any] | None = None,
        per_token_scale: list[Any] | None = None,
        output_dtype: Any = None,
        **_: Any,
    ) -> list[Any]:
        call_counts["npu_grouped_matmul"] += 1
        x_all = x_list[0]
        w_all = w_list[0]
        out_chunks: list[Any] = []
        offset = 0
        for e_id, cnt in enumerate(group_list.tolist()):
            c = int(cnt)
            if c <= 0:
                continue
            xe = x_all[offset : offset + c].float()
            we = w_all[e_id].float()
            ye = torch.matmul(xe, we)
            if scale is not None and per_token_scale is not None:
                ye = ye * (per_token_scale[0][offset : offset + c].float().unsqueeze(-1) * scale[0][e_id].float().unsqueeze(0))
            out_chunks.append(ye.to(dtype=output_dtype or (x_all.dtype if scale is None else torch.bfloat16)))
            offset += c
        if not out_chunks:
            return [torch.zeros((0, int(w_all.shape[-1])), device=x_all.device, dtype=output_dtype or torch.bfloat16)]
        return [torch.cat(out_chunks, dim=0)]

    def npu_swiglu(x: Any, dim: int = -1) -> Any:
        call_counts["npu_swiglu"] += 1
        g, u = x.chunk(2, dim=dim)
        return F.silu(g) * u

    def npu_moe_finalize_routing(
        expanded_permuted_rows: Any,
        skip1: Any,
        skip2: Any,
        bias: Any,
        scales: Any,
        expanded_src_to_dst_row: Any,
        export_for_source_row: Any,
    ) -> Any:
        call_counts["npu_moe_finalize_routing"] += 1
        _ = (skip1, skip2, bias, export_for_source_row)
        n_tok, k_sel = scales.shape
        gathered = expanded_permuted_rows[expanded_src_to_dst_row.long()].reshape(n_tok, k_sel, -1)
        return (gathered.float() * scales.float().unsqueeze(-1)).sum(dim=1).to(expanded_permuted_rows.dtype)

    def npu_fused_infer_attention_score(
        q: Any,
        k: Any,
        v: Any,
        *,
        num_heads: int,
        num_key_value_heads: int,
        scale: float = 1.0,
        **_: Any,
    ) -> tuple[Any, None]:
        call_counts["npu_fused_infer_attention_score"] += 1
        rep = max(1, num_heads // max(1, num_key_value_heads))
        kr = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        vr = v.repeat_interleave(rep, dim=1) if rep > 1 else v
        out = F.scaled_dot_product_attention(q, kr, vr, is_causal=False, scale=scale)
        return out, None

    def npu_rms_norm(x: Any, gamma: Any, epsilon: float = 1e-6) -> tuple[Any, Any]:
        call_counts["npu_rms_norm"] += 1
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + epsilon)
        return (xf * rstd * gamma.float()).to(x.dtype), rstd

    return SimpleNamespace(
        _IS_FAKE_TORCH_NPU=True,
        call_counts=call_counts,
        npu_dynamic_quant=npu_dynamic_quant,
        npu_quant_matmul=npu_quant_matmul,
        npu_moe_init_routing_v2=npu_moe_init_routing_v2,
        npu_grouped_matmul=npu_grouped_matmul,
        npu_swiglu=npu_swiglu,
        npu_moe_finalize_routing=npu_moe_finalize_routing,
        npu_fused_infer_attention_score=npu_fused_infer_attention_score,
        npu_rms_norm=npu_rms_norm,
    )


@pytest.mark.torch
def test_fake_torch_npu_w8a8_moe_fia_gdn_and_aclgraph(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    F = pytest.importorskip("torch.nn.functional")
    from strataq.ascend import (
        AscendACLGraphDecodeRunner,
        AscendDeepEPDispatcher,
        AscendW8A8Linear,
        ascend_gdn_recurrent_step,
        ascend_softcap_silu_gate,
        execute_ascend_fused_moe_layer,
        gather_qsa_sparse_kv_no_searchsorted,
    )

    fake_npu = _build_fake_torch_npu(torch)
    monkeypatch.setitem(sys.modules, "torch_npu", fake_npu)

    # 1. W8A8 Linear accuracy vs FP32 reference
    torch.manual_seed(42)
    lin = torch.nn.Linear(128, 64, bias=True)
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    y_ref = lin(x.float()).to(torch.bfloat16)
    w8_lin = AscendW8A8Linear.from_float_or_fp8(lin, act_absmax=x.float().abs().amax(dim=0))
    y_w8 = w8_lin(x)
    cos_lin = float(F.cosine_similarity(y_ref.float().flatten(), y_w8.float().flatten(), dim=0).item())
    assert cos_lin > 0.998

    # 2. 5-Op CANN Fused MoE via FakeTorchNPU (`npu_moe_init_routing_v2` -> `npu_grouped_matmul` -> `npu_swiglu`)
    exp_mod = SimpleNamespace(
        gate_up_proj=torch.randn(16, 64, 32, dtype=torch.bfloat16) * 0.1,  # [E, 2*I, H] transposed
        down_proj=torch.randn(16, 32, 32, dtype=torch.bfloat16) * 0.1,
    )
    hx = torch.randn(3, 32, dtype=torch.bfloat16)
    tk_i = torch.tensor([[0, 3, 7, 15], [1, 2, 8, 14], [0, 5, 9, 12]], dtype=torch.long)
    tk_w = torch.softmax(torch.randn(3, 4), dim=-1).to(torch.bfloat16)
    y_moe = execute_ascend_fused_moe_layer(exp_mod, hx, tk_i, tk_w, hidden_size=32)
    assert y_moe.shape == (3, 32)
    assert fake_npu.call_counts["npu_moe_init_routing_v2"] >= 1
    assert fake_npu.call_counts["npu_grouped_matmul"] >= 2
    assert fake_npu.call_counts["npu_swiglu"] >= 1
    assert fake_npu.call_counts["npu_moe_finalize_routing"] >= 1

    # 3. DeepEP + EPLB local multi-die equivalence
    eplb = plan_eplb_expert_placement([float(16 - i) for i in range(16)], ep_size=2, redundant_slots_per_die=2)
    disp = AscendDeepEPDispatcher(ep_size=2, eplb_plan=eplb)
    y_ep = disp.simulate_local_ep_roundtrip(
        hx,
        tk_i,
        tk_w,
        per_die_expert_fn=lambda _d, dx, _le: dx * 0.5,
        shared_expert_fn=lambda sx: sx * 0.5,
    )
    assert torch.allclose(y_ep.float(), hx.float(), atol=1e-2)

    # 4. Zero-searchsorted QSA Sparse Top-K Gather + SoftCapSiLU(tau=2.0) + GDN step
    k_st = torch.randn(1, 2, 128, 64, dtype=torch.bfloat16)
    v_st = torch.randn(1, 2, 128, 64, dtype=torch.bfloat16)
    blk_sc = torch.randn(1, 32)
    ks, vs, tidx = gather_qsa_sparse_kv_no_searchsorted(
        k_st, v_st, blk_sc, token_budget=32, compress_ratio=4, recent_sink_tokens=8
    )
    assert ks.shape == (1, 2, 32, 64) and vs.shape == (1, 2, 32, 64) and tidx.shape == (1, 32)

    capped = ascend_softcap_silu_gate(torch.tensor([-10.0, 0.0, 10.0]), softcap_limit=2.0)
    assert float(capped.max().item()) <= 2.0001

    yo, so = ascend_gdn_recurrent_step(
        torch.randn(1, 1, 2, 16, dtype=torch.bfloat16),
        torch.randn(1, 1, 2, 16, dtype=torch.bfloat16),
        torch.randn(1, 1, 4, 16, dtype=torch.bfloat16),
        -torch.rand(1, 1, 4),
        torch.sigmoid(torch.randn(1, 1, 4, dtype=torch.bfloat16)),
        torch.zeros(1, 4, 16, 16),
    )
    assert yo.shape == (1, 1, 4, 16) and so.shape == (1, 4, 16, 16)

    # 5. ACLGraph static capture & replay contract
    replays = {"n": 0}

    class _FakeGraph:
        def replay(self) -> None:
            replays["n"] += 1

    class _FakeGraphCtx:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            pass

        def __enter__(self) -> _FakeGraphCtx:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    fake_torch_npu_ns = SimpleNamespace(
        _IS_FAKE_NPU_NS=True,
        NPUGraph=_FakeGraph,
        graph=_FakeGraphCtx,
        synchronize=lambda: None,
    )
    monkeypatch.setattr(torch, "npu", fake_torch_npu_ns, raising=False)
    runner = AscendACLGraphDecodeRunner(lambda tok, pos: (tok + pos).float(), device="cpu")
    out_g = runner.step(torch.tensor([[5]]), torch.tensor([[10]]))
    assert runner.captured is True
    assert replays["n"] == 1
    assert float(out_g.item()) == 15.0


def _run_stdlib_self_tests() -> None:
    """Execute all pure-Python tests directly when run via `python tests/test_ascend_npu_backend.py`."""

    class _MiniMonkey:
        def delenv(self, k: str, raising: bool = False) -> None:
            _ = raising
            os.environ.pop(k, None)

    class _MiniCap:
        def __init__(self) -> None:
            self._buf = io.StringIO()

        def readouterr(self) -> Any:
            val = self._buf.getvalue()
            self._buf.seek(0)
            self._buf.truncate(0)
            return SimpleNamespace(out=val, err="")

    test_qwen4_strataq_zero_padding_davinci_cube_and_64kb_ub_fit()
    test_plan_ascend_910b_single_card_auto_transcodes_fp8_to_w8a8()
    test_plan_ascend_910c_dual_die_bf16_and_950_native_fp8()
    test_plan_ascend_310p_fp16_fallback_and_invalid_sku_rejection()
    test_cann_env_builder_and_sku_inference(_MiniMonkey())  # type: ignore[arg-type]
    test_e4m3fn_bit_level_decode_and_blockwise_dequant()
    test_smoothquant_scales_and_fractal_nz_exact_roundtrip_py()
    test_eplb_reduces_zipfian_256_expert_imbalance()
    test_tilelang_ascend_generated_sources_are_valid_npu_dsl_ast()

    cap = _MiniCap()
    with contextlib.redirect_stdout(cap._buf):
        test_cli_validate_and_plan_ascend_json(cap)  # type: ignore[arg-type]
    print("ALL 10 PURE-PYTHON HUAWEI ASCEND NPU TESTS PASSED (0 ERRORS).")


if __name__ == "__main__":
    _run_stdlib_self_tests()
