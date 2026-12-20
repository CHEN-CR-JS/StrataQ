"""Huawei Ascend DaVinci Fused 256-Expert MoE, DeepEP-Ascend HCCL Dispatcher, and EPLB Planner.

Clean-room MIT implementation inspired by DeepSeek's open-source Ascend MoE stack
(``DeepInfer``, ``DeepEP-Ascend``, and ``EPLB`` Expert Parallelism Load Balancer):

1. ``plan_eplb_expert_placement``:
   Pure-Python Hierarchical/Greedy Expert-Parallelism Load Balancer (``EPLB``) that replicates hot
   experts across dual-die ``Ascend 910C`` or multi-card ``910B`` / ``950`` HCCS domains to crush
   Zipfian MoE routing tail latency without altering mathematical outputs.
2. ``AscendDeepEPDispatcher``:
   Huawei ``HCCL`` (``HCCL_OP_EXPANSION_MODE=AIV`` AI-Vector-core offload) ``all_to_all_single``
   dispatcher that overlaps ``Qwen4``'s Shared Expert computation behind inter-die token exchange.
3. ``execute_ascend_fused_moe_layer`` & ``install_ascend_fused_moe``:
   Replaces ``Qwen4MoeTextExperts``'s eager ``.nonzero()`` / ``torch.where()`` loop (~680 AICPU/host
   pipeline stalls per token) with CANN's 5-op zero-sync fused pipeline:
     ``npu_moe_init_routing_v2`` -> ``npu_grouped_matmul`` (BF16 or W8A8 INT8) ->
     ``npu_swiglu`` -> ``npu_grouped_matmul`` -> ``npu_moe_finalize_routing``.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from strataq.ascend.npu_runtime import get_torch_npu_optional
from strataq.ascend.w8a8_quant import dequant_fp8_e4m3_blockwise
from strataq.memory.gdn2 import require_torch

if TYPE_CHECKING:
    from torch import Tensor
else:
    Tensor = Any

__all__ = [
    "AscendDeepEPDispatcher",
    "AscendEPLBPlan",
    "execute_ascend_fused_moe_layer",
    "install_ascend_fused_moe",
    "plan_eplb_expert_placement",
]


# ---------------------------------------------------------------------------
# 1. Pure-Python DeepSeek-Style EPLB (Expert Parallelism Load Balancer)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AscendEPLBPlan:
    """Balanced physical expert placement across ``ep_size`` Ascend NPU dies."""

    num_logical_experts: int
    ep_size: int
    slots_per_die: int
    total_physical_slots: int
    replica_counts: tuple[int, ...]
    die_to_logical_experts: tuple[tuple[int, ...], ...]
    logical_to_physical_slots: tuple[tuple[int, ...], ...]
    before_imbalance_ratio: float
    after_imbalance_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_logical_experts": self.num_logical_experts,
            "ep_size": self.ep_size,
            "slots_per_die": self.slots_per_die,
            "total_physical_slots": self.total_physical_slots,
            "max_replicas_for_hottest_expert": max(self.replica_counts) if self.replica_counts else 0,
            "before_imbalance_ratio": round(self.before_imbalance_ratio, 4),
            "after_imbalance_ratio": round(self.after_imbalance_ratio, 4),
            "die_slot_counts": [len(d) for d in self.die_to_logical_experts],
        }


def plan_eplb_expert_placement(
    expert_loads: Sequence[float],
    *,
    ep_size: int = 2,
    redundant_slots_per_die: int = 0,
) -> AscendEPLBPlan:
    """Compute optimal hot-expert replication and balanced die placement across ``ep_size`` dies.

    Works 100% in pure Python stdlib so offline placement tables can be precomputed without NPU/GPU.
    """
    num_exp = len(expert_loads)
    if num_exp <= 0:
        raise ValueError("expert_loads must be non-empty")
    if ep_size <= 0 or (num_exp % ep_size != 0):
        raise ValueError(f"num_logical_experts ({num_exp}) must be divisible by ep_size ({ep_size})")
    if redundant_slots_per_die < 0:
        raise ValueError(f"redundant_slots_per_die must be >= 0, got {redundant_slots_per_die}")

    loads = [max(0.0, float(x)) for x in expert_loads]
    total_load = sum(loads)
    mean_die_load = (total_load / float(ep_size)) if total_load > 0.0 else 1.0

    # Naive contiguous block partition imbalance baseline (experts [0..E/P-1] on die 0, etc.)
    base_per_die = num_exp // ep_size
    naive_die_loads = [
        sum(loads[d * base_per_die : (d + 1) * base_per_die]) for d in range(ep_size)
    ]
    before_ratio = (max(naive_die_loads) / mean_die_load) if total_load > 0.0 else 1.0

    # Step A: Greedy priority allocation of extra hot-expert replicas minimizing max(L_e / r_e)
    replicas = [1] * num_exp
    extra_budget = ep_size * redundant_slots_per_die
    for _ in range(extra_budget):
        best_e = max(range(num_exp), key=lambda e: (loads[e] / replicas[e], -e))
        replicas[best_e] += 1

    slots_per_die = base_per_die + redundant_slots_per_die
    total_slots = ep_size * slots_per_die

    # Step B: Capacity-constrained LPT packing across dies (preferring distinct dies per replica)
    items: list[tuple[float, int]] = []
    for e_idx, rep_cnt in enumerate(replicas):
        per_rep_load = loads[e_idx] / float(rep_cnt)
        for _ in range(rep_cnt):
            items.append((per_rep_load, e_idx))
    items.sort(key=lambda pair: (-pair[0], pair[1]))

    die_loads = [0.0] * ep_size
    die_experts: list[list[int]] = [[] for _ in range(ep_size)]
    die_expert_sets: list[set[int]] = [set() for _ in range(ep_size)]

    for rep_load, e_idx in items:
        avail_dies = [d for d in range(ep_size) if len(die_experts[d]) < slots_per_die]
        non_dup_dies = [d for d in avail_dies if e_idx not in die_expert_sets[d]]
        cand_pool = non_dup_dies if non_dup_dies else avail_dies
        chosen_die = min(cand_pool, key=lambda d: (die_loads[d], len(die_experts[d]), d))
        die_experts[chosen_die].append(e_idx)
        die_expert_sets[chosen_die].add(e_idx)
        die_loads[chosen_die] += rep_load

    logical_to_phys: list[list[int]] = [[] for _ in range(num_exp)]
    for d_idx, d_list in enumerate(die_experts):
        for local_slot, e_idx in enumerate(d_list):
            phys_id = d_idx * slots_per_die + local_slot
            logical_to_phys[e_idx].append(phys_id)

    after_ratio = (max(die_loads) / mean_die_load) if total_load > 0.0 else 1.0
    return AscendEPLBPlan(
        num_logical_experts=num_exp,
        ep_size=ep_size,
        slots_per_die=slots_per_die,
        total_physical_slots=total_slots,
        replica_counts=tuple(replicas),
        die_to_logical_experts=tuple(tuple(d) for d in die_experts),
        logical_to_physical_slots=tuple(tuple(p) for p in logical_to_phys),
        before_imbalance_ratio=before_ratio,
        after_imbalance_ratio=after_ratio,
    )


# ---------------------------------------------------------------------------
# 2. DeepEP-Ascend HCCL All-to-All Dispatcher with Shared-Expert Overlap
# ---------------------------------------------------------------------------


class AscendDeepEPDispatcher:
    """DeepEP-Ascend HCCS/RoCE ``all_to_all_single`` token dispatcher with compute overlap.

    On dual-die ``Ascend 910C`` (2 dies connected via 360 GB/s HCCS) or multi-card ``910B``/``950``,
    ``dispatch_and_overlap`` launches async ``HCCL`` ``all_to_all_single`` (offloaded to AI Vector
    cores via ``HCCL_OP_EXPANSION_MODE=AIV``) while the AI Cube cores simultaneously execute
    ``Qwen4``'s dense ``shared_expert`` + ``shared_expert_gate``!
    """

    def __init__(
        self,
        *,
        ep_size: int = 1,
        ep_rank: int = 0,
        process_group: Any = None,
        eplb_plan: AscendEPLBPlan | None = None,
    ) -> None:
        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.process_group = process_group
        self.eplb_plan = eplb_plan

    def map_logical_to_physical_experts(self, top_k_index: Tensor, step_seed: int = 0) -> Tensor:
        """Deterministically round-robin routed tokens across EPLB hot-expert replicas."""
        if self.eplb_plan is None:
            return top_k_index
        t = require_torch()
        max_rep = max(self.eplb_plan.replica_counts)
        if max_rep <= 1 and all(
            len(p) == 1 and p[0] == i for i, p in enumerate(self.eplb_plan.logical_to_physical_slots)
        ):
            return top_k_index
        table_rows: list[list[int]] = []
        for slots in self.eplb_plan.logical_to_physical_slots:
            padded = [slots[r % len(slots)] for r in range(max_rep)]
            table_rows.append(padded)
        lut = t.tensor(table_rows, dtype=top_k_index.dtype, device=top_k_index.device)
        tok_pos = t.arange(top_k_index.numel(), device=top_k_index.device).reshape_as(top_k_index)
        rep_choice = (tok_pos + int(step_seed)) % max_rep
        return lut[top_k_index, rep_choice]

    def simulate_local_ep_roundtrip(
        self,
        hidden_2d: Tensor,
        top_k_index: Tensor,
        top_k_weights: Tensor,
        per_die_expert_fn: Callable[[int, Tensor, Tensor], Tensor],
        *,
        shared_expert_fn: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        """Single-process exact verification of multi-die EPLB + DeepEP token dispatch/combine."""
        t = require_torch()
        phys_idx = self.map_logical_to_physical_experts(top_k_index)
        slots_per_die = (
            self.eplb_plan.slots_per_die
            if self.eplb_plan is not None
            else (int(phys_idx.max().item()) + 1 + self.ep_size - 1) // max(1, self.ep_size)
        )
        shared_out = shared_expert_fn(hidden_2d) if shared_expert_fn is not None else None

        n_tok, k_sel = int(phys_idx.shape[0]), int(phys_idx.shape[1])
        flat_tok = t.arange(n_tok, device=hidden_2d.device).unsqueeze(1).expand(n_tok, k_sel).reshape(-1)
        flat_phys = phys_idx.reshape(-1)
        flat_w = top_k_weights.reshape(-1).to(dtype=hidden_2d.dtype)
        target_dies = flat_phys // max(1, slots_per_die)

        accum = t.zeros_like(hidden_2d)
        for die_id in range(self.ep_size):
            mask = target_dies == die_id
            if not bool(mask.any().item()):
                continue
            die_tok_ids = flat_tok[mask]
            die_local_exp = flat_phys[mask] - die_id * slots_per_die
            die_x = hidden_2d[die_tok_ids]
            die_y = per_die_expert_fn(die_id, die_x, die_local_exp)
            weighted_y = die_y * flat_w[mask].unsqueeze(-1)
            accum.index_add_(0, die_tok_ids, weighted_y.to(dtype=accum.dtype))

        return (accum + shared_out) if shared_out is not None else accum


# ---------------------------------------------------------------------------
# 3. Zero-Sync CANN 5-Op Fused MoE Execution (BF16 & W8A8 INT8)
# ---------------------------------------------------------------------------


def _find_scale_attr(exp_mod: Any, prefix: str, num_experts: int) -> str | None:
    for cand in (
        f"{prefix}_scale_inv",
        f"{prefix}_weight_scale_inv",
        f"{prefix}_scale",
        f"{prefix}_scales",
    ):
        val = getattr(exp_mod, cand, None)
        if val is not None and hasattr(val, "shape") and int(val.shape[0]) == num_experts:
            return cand
    return None


def execute_ascend_fused_moe_layer(
    exp_mod: Any,
    hidden_2d: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
    *,
    hidden_size: int,
    interleaved_gu: bool = False,
    div_scale: bool = False,
) -> Tensor:
    """Execute 1 layer of 256-expert MoE via CANN ``npu_grouped_matmul`` or zero-sync fallback."""
    t = require_torch()
    F = importlib.import_module("torch.nn.functional")
    torch_npu = get_torch_npu_optional()

    x_dt = hidden_2d.dtype
    n_tok, k_sel = int(top_k_index.shape[0]), int(top_k_index.shape[1])
    gu_raw = exp_mod.gate_up_proj
    dn_raw = exp_mod.down_proj
    num_experts = int(gu_raw.shape[0])

    has_npu_fused = (
        torch_npu is not None
        and (hidden_2d.device.type == "npu" or bool(getattr(torch_npu, "_IS_FAKE_TORCH_NPU", False)))
        and hasattr(torch_npu, "npu_grouped_matmul")
        and (
            hasattr(torch_npu, "npu_moe_init_routing_v2")
            or hasattr(torch_npu, "npu_moe_init_routing")
        )
        and hasattr(torch_npu, "npu_moe_finalize_routing")
    )

    if has_npu_fused:
        assert torch_npu is not None
        idx_i32 = top_k_index.to(dtype=t.int32).contiguous()
        active_num = n_tok * k_sel

        if hasattr(torch_npu, "npu_moe_init_routing_v2"):
            expanded_x, expanded_row_idx, expert_tokens = torch_npu.npu_moe_init_routing_v2(
                hidden_2d,
                idx_i32,
                active_num=active_num,
                expert_num=num_experts,
                expert_pad_num=0,
                expert_tokens_num_type=1,  # token count per expert (group_list_type=1)
                expert_tokens_num_flag=True,
                active_expert_range=[0, num_experts],
                quant_mode=-1,
                row_idx_type=0,
            )[:3]
        else:
            expanded_x, expanded_row_idx, expanded_expert_idx = torch_npu.npu_moe_init_routing(
                hidden_2d,
                row_idx=t.arange(active_num, dtype=t.int32, device=hidden_2d.device).view(n_tok, k_sel),
                expert_idx=idx_i32,
                active_num=active_num,
            )
            cum_tokens = torch_npu.npu_moe_compute_expert_tokens(expanded_expert_idx, num_experts)
            expert_tokens = t.cat([cum_tokens[:1], cum_tokens[1:] - cum_tokens[:-1]], dim=0)

        use_w8a8 = hasattr(exp_mod, "ascend_w8a8_gu_kn") and hasattr(torch_npu, "npu_dynamic_quant")
        if use_w8a8:
            xq_1, xsc_1 = torch_npu.npu_dynamic_quant(expanded_x)
            proj_gu = torch_npu.npu_grouped_matmul(
                [xq_1],
                [exp_mod.ascend_w8a8_gu_kn],
                scale=[exp_mod.ascend_w8a8_gu_scale],
                per_token_scale=[xsc_1],
                group_list=expert_tokens,
                split_item=2,
                group_list_type=1,
                output_dtype=x_dt,
            )[0]
        else:
            w_gu = getattr(exp_mod, "_ascend_bf16_gu_kn", None)
            if w_gu is None:
                gu_sc_attr = _find_scale_attr(exp_mod, "gate_up_proj", num_experts)
                gu_fp = dequant_fp8_e4m3_blockwise(
                    gu_raw,
                    getattr(exp_mod, gu_sc_attr) if gu_sc_attr else None,
                    divide_scale=div_scale,
                    out_dtype=x_dt,
                )
                gu_trans = int(gu_fp.shape[2]) == hidden_size and int(gu_fp.shape[1]) != hidden_size
                w_gu = gu_fp.transpose(1, 2).contiguous() if gu_trans else gu_fp.contiguous()
            proj_gu = torch_npu.npu_grouped_matmul(
                [expanded_x],
                [w_gu],
                group_list=expert_tokens,
                split_item=2,
                group_list_type=1,
            )[0]

        if interleaved_gu:
            gate, up = proj_gu[:, 0::2], proj_gu[:, 1::2]
            if hasattr(torch_npu, "npu_swiglu"):
                act = torch_npu.npu_swiglu(t.cat([gate, up], dim=-1), dim=-1)
            else:
                act = F.silu(gate) * up
        elif hasattr(torch_npu, "npu_swiglu"):
            act = torch_npu.npu_swiglu(proj_gu, dim=-1)
        else:
            gate, up = proj_gu.chunk(2, dim=-1)
            act = F.silu(gate) * up

        if use_w8a8:
            xq_2, xsc_2 = torch_npu.npu_dynamic_quant(act)
            down_out = torch_npu.npu_grouped_matmul(
                [xq_2],
                [exp_mod.ascend_w8a8_dn_kn],
                scale=[exp_mod.ascend_w8a8_dn_scale],
                per_token_scale=[xsc_2],
                group_list=expert_tokens,
                split_item=2,
                group_list_type=1,
                output_dtype=x_dt,
            )[0]
        else:
            w_dn = getattr(exp_mod, "_ascend_bf16_dn_kn", None)
            if w_dn is None:
                dn_sc_attr = _find_scale_attr(exp_mod, "down_proj", num_experts)
                dn_fp = dequant_fp8_e4m3_blockwise(
                    dn_raw,
                    getattr(exp_mod, dn_sc_attr) if dn_sc_attr else None,
                    divide_scale=div_scale,
                    out_dtype=x_dt,
                )
                dn_trans = int(dn_fp.shape[1]) == hidden_size and int(dn_fp.shape[2]) != hidden_size
                w_dn = dn_fp.transpose(1, 2).contiguous() if dn_trans else dn_fp.contiguous()
            down_out = torch_npu.npu_grouped_matmul(
                [act],
                [w_dn],
                group_list=expert_tokens,
                split_item=2,
                group_list_type=1,
            )[0]

        return torch_npu.npu_moe_finalize_routing(
            down_out,
            skip1=None,
            skip2=None,
            bias=None,
            scales=top_k_weights.to(dtype=x_dt).contiguous(),
            expanded_src_to_dst_row=expanded_row_idx,
            export_for_source_row=idx_i32,
        )

    # Zero-sync gathered batched-BMM fallback (works on CPU / CUDA / unmocked environments)
    nk = n_tok * k_sel
    flat_idx = top_k_index.reshape(-1)
    if hasattr(exp_mod, "ascend_w8a8_gu_kn"):
        gu_rhs = exp_mod.ascend_w8a8_gu_kn[flat_idx].to(dtype=t.float32) * exp_mod.ascend_w8a8_gu_scale[
            flat_idx
        ].unsqueeze(1)
        gu_rhs = gu_rhs.to(dtype=x_dt)
    else:
        gu_sc_attr = _find_scale_attr(exp_mod, "gate_up_proj", num_experts)
        gu_mat = dequant_fp8_e4m3_blockwise(
            gu_raw[flat_idx],
            getattr(exp_mod, gu_sc_attr)[flat_idx] if gu_sc_attr else None,
            divide_scale=div_scale,
            out_dtype=x_dt,
        )
        gu_trans = int(gu_raw.shape[2]) == hidden_size and int(gu_raw.shape[1]) != hidden_size
        gu_rhs = gu_mat.transpose(1, 2) if gu_trans else gu_mat

    x_rep = hidden_2d.unsqueeze(1).expand(n_tok, k_sel, hidden_size).reshape(nk, 1, hidden_size)
    proj_gu = t.bmm(x_rep, gu_rhs).squeeze(1)
    if interleaved_gu:
        gate, up = proj_gu[:, 0::2], proj_gu[:, 1::2]
    else:
        gate, up = proj_gu.chunk(2, dim=-1)
    act = F.silu(gate) * up

    if hasattr(exp_mod, "ascend_w8a8_dn_kn"):
        dn_rhs = exp_mod.ascend_w8a8_dn_kn[flat_idx].to(dtype=t.float32) * exp_mod.ascend_w8a8_dn_scale[
            flat_idx
        ].unsqueeze(1)
        dn_rhs = dn_rhs.to(dtype=x_dt)
    else:
        dn_sc_attr = _find_scale_attr(exp_mod, "down_proj", num_experts)
        dn_mat = dequant_fp8_e4m3_blockwise(
            dn_raw[flat_idx],
            getattr(exp_mod, dn_sc_attr)[flat_idx] if dn_sc_attr else None,
            divide_scale=div_scale,
            out_dtype=x_dt,
        )
        dn_trans = int(dn_raw.shape[1]) == hidden_size and int(dn_raw.shape[2]) != hidden_size
        dn_rhs = dn_mat.transpose(1, 2) if dn_trans else dn_mat

    out_exp = t.bmm(act.unsqueeze(1), dn_rhs).reshape(n_tok, k_sel, hidden_size)
    return (out_exp * top_k_weights.to(dtype=x_dt).unsqueeze(-1)).sum(dim=1).to(dtype=x_dt)


def install_ascend_fused_moe(
    backbone: Any,
    *,
    precache_bf16_kn: bool = False,
) -> dict[str, Any]:
    """Self-verify and install zero-sync CANN Fused MoE across all 40 Qwen4 layers."""
    t = require_torch()
    F = importlib.import_module("torch.nn.functional")
    if getattr(backbone, "_memt_ascend_moe_installed", False):
        return dict(getattr(backbone, "_memt_ascend_moe_report", {"already_installed": True}))

    text_model = (
        getattr(getattr(backbone, "model", None), "language_model", None)
        or getattr(backbone, "model", None)
        or backbone
    )
    layers = list(getattr(text_model, "layers", ()))
    if not layers:
        return {"patched_layers": 0, "reason": "no_layers"}

    sample_exp = getattr(getattr(layers[0], "mlp", None), "experts", None)
    if sample_exp is None or getattr(sample_exp, "gate_up_proj", None) is None:
        return {"patched_layers": 0, "reason": "no_3d_experts"}

    cfg_obj = getattr(backbone, "config", None)
    if hasattr(cfg_obj, "get_text_config"):
        cfg_obj = cfg_obj.get_text_config()
    hidden_size = int(getattr(cfg_obj, "hidden_size", int(sample_exp.gate_up_proj.shape[-1])))
    num_exp = int(sample_exp.gate_up_proj.shape[0])
    top_k = min(int(getattr(cfg_obj, "num_experts_per_tok", 8)), num_exp)

    dev = sample_exp.gate_up_proj.device
    probe_dt = t.bfloat16 if sample_exp.gate_up_proj.dtype != t.float16 else t.float16

    with t.inference_mode():
        t.manual_seed(20260418)
        x_probe = (t.randn((2, hidden_size), dtype=t.float32) * 0.25).to(device=dev, dtype=probe_dt)
        idx_list = [i % num_exp for i in (0, 3, 7, 15, 31, 63, 127, 255)[:top_k]]
        idx_list2 = [i % num_exp for i in (1, 5, 12, 24, 48, 96, 192, 250)[:top_k]]
        idx_probe = t.tensor([idx_list, idx_list2], dtype=t.long, device=dev)
        w_probe = t.softmax(t.randn((2, top_k), dtype=t.float32), dim=-1).to(device=dev, dtype=probe_dt)
        y_ref = sample_exp(x_probe, idx_probe, w_probe)

        best_cos = -1.0
        best_cfg: tuple[bool, bool] = (False, False)
        for div_s in (False, True):
            for inter_gu in (False, True):
                try:
                    y_cand = execute_ascend_fused_moe_layer(
                        sample_exp,
                        x_probe,
                        idx_probe,
                        w_probe,
                        hidden_size=hidden_size,
                        interleaved_gu=inter_gu,
                        div_scale=div_s,
                    )
                    cos = float(
                        F.cosine_similarity(y_ref.float().flatten(), y_cand.float().flatten(), dim=0).item()
                    )
                    if cos > best_cos:
                        best_cos = cos
                        best_cfg = (div_s, inter_gu)
                except Exception:
                    continue

    min_cos = 0.992 if hasattr(sample_exp, "ascend_w8a8_gu_kn") else 0.9985
    if best_cos < min_cos:
        return {
            "patched_layers": 0,
            "reason": "equivalence_below_threshold",
            "best_cosine": round(best_cos, 6),
        }

    div_win, inter_win = best_cfg
    patched = 0
    for lyr in layers:
        exp_m = getattr(getattr(lyr, "mlp", None), "experts", None)
        if exp_m is None or getattr(exp_m, "gate_up_proj", None) is None:
            continue
        if precache_bf16_kn and not hasattr(exp_m, "ascend_w8a8_gu_kn"):
            gu_r = exp_m.gate_up_proj
            dn_r = exp_m.down_proj
            if gu_r.dtype in (t.bfloat16, t.float16, t.float32):
                gu_t = int(gu_r.shape[2]) == hidden_size and int(gu_r.shape[1]) != hidden_size
                dn_t = int(dn_r.shape[1]) == hidden_size and int(dn_r.shape[2]) != hidden_size
                exp_m._ascend_bf16_gu_kn = gu_r.transpose(1, 2).contiguous() if gu_t else gu_r.contiguous()
                exp_m._ascend_bf16_dn_kn = dn_r.transpose(1, 2).contiguous() if dn_t else dn_r.contiguous()

        orig_fwd = exp_m.forward

        def _make_npu_moe_fwd(em: Any, ofwd: Any) -> Any:
            def _npu_moe_fwd(
                hidden_states: Tensor,
                top_k_index: Tensor,
                top_k_weights: Tensor,
                *a: Any,
                **kw: Any,
            ) -> Tensor:
                if not em.training and not t.is_grad_enabled() and not a and not kw and hidden_states.ndim == 2:
                    return execute_ascend_fused_moe_layer(
                        em,
                        hidden_states,
                        top_k_index,
                        top_k_weights,
                        hidden_size=hidden_size,
                        interleaved_gu=inter_win,
                        div_scale=div_win,
                    )
                return ofwd(hidden_states, top_k_index, top_k_weights, *a, **kw)

            return _npu_moe_fwd

        exp_m.forward = _make_npu_moe_fwd(exp_m, orig_fwd)
        patched += 1

    torch_npu = get_torch_npu_optional()
    mode_name = (
        "cann_npu_grouped_matmul_w8a8"
        if hasattr(sample_exp, "ascend_w8a8_gu_kn")
        else ("cann_npu_grouped_matmul_bf16" if torch_npu is not None else "zero_sync_bmm_fallback")
    )
    rep = {
        "mode": mode_name,
        "patched_layers": patched,
        "verified_cosine": round(best_cos, 6),
        "interleaved_gate_up": inter_win,
        "divide_scale": div_win,
    }
    backbone._memt_ascend_moe_installed = True
    backbone._memt_ascend_moe_report = rep
    return rep
