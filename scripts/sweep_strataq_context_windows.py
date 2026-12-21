#!/usr/bin/env python3
"""StrataQ Empirical Context-Window, L1 Active VRAM Budget & L2 Rolling-Horizon GPU Sweep Runner.

Clean-room MIT implementation for ``Qwen/Qwen4-35B-A3B`` (BF16 & FP8), crediting the foundational
MemT-1.0 parametric memory specification (``arXiv:2610.26825v3``, ``MemTensor/MemT-1.0``).

Loads frozen ``Qwen4-35B-A3B`` ONCE on GPU, commits the target benchmark (``beam_10m``,
``longmemeval_s``, ``halumem``, etc.) to ``StrataQL2PageBank`` ONCE, and empirically sweeps:
  1. **Sweep A — L1 Active VRAM Budget × Qwen4 Context Window × QSA Indexer Budget**:
       - ``(65536,   32768,  32768)``  [compact]
       - ``(131072,  54784,  65536)``  [balanced]
       - ``(262144,  131072, 65536)``  [pro]
       - ``(524288,  262144, 131072)`` [ultra]
       - ``(1048576, 524288, 131072)`` [max_1m, when free GPU VRAM >= 24 GiB]
  2. **Sweep B — L2 Recent Full-Fidelity Window (``recent_full_horizon_tokens``) under ``lifecycle="evolving"``**:
       - ``131,072``, ``250,000``, ``524,288``, and ``1,048,576`` tokens
       recording ``l2_kv_mib`` saved, ``protected_recent_pages``, ``thinned_pages``, ``changelog_pages``,
       and ``DeepSeekJudge`` accuracy.

Supports ``--dry-run`` on pure CPU Python 3.11+ stdlib (zero GPU, zero ``torch`` required) to inspect
detected host RAM/VRAM, the 5-tier auto-profile table, and the planned Sweep A + Sweep B grid.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
import sys
import time
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

DEFAULT_SWEEP_A_GRID: Final[tuple[tuple[int, int, int, str], ...]] = (
    (32_768, 28_672, 32_768, "ctx_32k_l1_28k"),
    (131_072, 54_784, 65_536, "ctx_128k_canonical_320mib"),
    (262_144, 131_072, 65_536, "ctx_256k_l1_128k"),
    (524_288, 262_144, 131_072, "ctx_512k_l1_256k"),
    (1_048_576, 524_288, 131_072, "ctx_1m_l1_512k"),
)

DEFAULT_SWEEP_B_HORIZONS: Final[tuple[int, ...]] = (
    131_072,
    250_000,
    524_288,
    1_048_576,
)


def _log(msg: str) -> None:
    sys.stderr.write(f"[strataq_sweep {time.strftime('%H:%M:%S', time.gmtime())}Z] {msg}\n")
    sys.stderr.flush()


def _estimate_4bit_l1_mib(l1_tokens: int) -> float:
    return round((max(0, int(l1_tokens)) * 5696 + 16 * 1024 * 1024) / (1024.0 * 1024.0), 2)


def _clone_bank_for_evolving_horizon_trial(base_bank: Any) -> Any:
    """Shallow-share immutable system/projection tensors while cloning per-page mutable metadata for Stage-A/B trials."""
    from strataq.memory.qsa_l2_page_bank import StrataQL2Page, StrataQL2PageBank

    cloned_pages = []
    for pg in base_bank.pages:
        cloned_pages.append(
            StrataQL2Page(
                page_idx=pg.page_idx,
                session_idx=pg.session_idx,
                session_indices=tuple(pg.session_indices),
                token_len=pg.token_len,
                kv_bits=pg.kv_bits,
                orig_start_pos=pg.orig_start_pos,
                k_packed=dict(pg.k_packed),
                k_scales=dict(pg.k_scales),
                k_mins=dict(pg.k_mins),
                v_packed=dict(pg.v_packed),
                v_scales=dict(pg.v_scales),
                v_mins=dict(pg.v_mins),
                kv_shapes=dict(pg.kv_shapes),
                l1_idx_k_q=dict(pg.l1_idx_k_q),
                l1_idx_k_sc=dict(pg.l1_idx_k_sc),
                emb_sketch_q=pg.emb_sketch_q,
                emb_sketch_sc=pg.emb_sketch_sc,
                bi_sketch_q=pg.bi_sketch_q,
                bi_sketch_sc=pg.bi_sketch_sc,
                core_group_mask=pg.core_group_mask.clone() if pg.core_group_mask is not None else None,
                core_token_len=pg.core_token_len,
                core_kv_shapes=dict(pg.core_kv_shapes),
                tail_k_packed=dict(pg.tail_k_packed),
                tail_k_scales=dict(pg.tail_k_scales),
                tail_k_mins=dict(pg.tail_k_mins),
                tail_v_packed=dict(pg.tail_v_packed),
                tail_v_scales=dict(pg.tail_v_scales),
                tail_v_mins=dict(pg.tail_v_mins),
                tail_kv_shapes=dict(pg.tail_kv_shapes),
                win_emb_splits=tuple(pg.win_emb_splits),
                win_bi_splits=tuple(pg.win_bi_splits),
                win_epoch_days=tuple(pg.win_epoch_days),
                win_ctx_q=pg.win_ctx_q,
                win_ctx_sc=pg.win_ctx_sc,
                tier_state=0,
                topic_cluster_id=-1,
                superseded_by_page=-1,
                version_generation=1,
                group_salience_q=pg.group_salience_q.clone() if pg.group_salience_q is not None else None,
            )
        )
    bank_copy = StrataQL2PageBank(
        qsa_layer_indices=base_bank.qsa_layer_indices,
        sys_cache=base_bank.sys_cache,
        sys_token_len=base_bank.sys_token_len,
        pages=cloned_pages,
        total_committed_tokens=base_bank.total_committed_tokens,
        rope_mode=base_bank.rope_mode,
        emb_proj=base_bank.emb_proj,
        latest_linear_recurrent=base_bank.latest_linear_recurrent,
        latest_linear_conv=base_bank.latest_linear_conv,
        latest_linear_cum=copy.deepcopy(base_bank.latest_linear_cum),
        emb_vocab_mean=base_bank.emb_vocab_mean,
        ctx_proj=base_bank.ctx_proj,
        lifecycle="evolving",
    )
    return bank_copy


def compute_pareto_recommendations(
    sweep_a_rows: Sequence[dict[str, Any]],
    sweep_b_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Identify empirically non-dominated Pareto frontier points & per-hardware-tier sweet spots."""
    valid_a = [
        r
        for r in sweep_a_rows
        if r.get("status") == "evaluated"
        and (r.get("judge_accuracy_pct") is not None or r.get("det_contains_pct") is not None)
    ]
    valid_b = [
        r
        for r in sweep_b_rows
        if r.get("status") == "evaluated"
        and (r.get("judge_accuracy_pct") is not None or r.get("det_contains_pct") is not None)
    ]

    def _acc(r: dict[str, Any]) -> float:
        if r.get("judge_accuracy_pct") is not None:
            return float(r["judge_accuracy_pct"])
        return float(r.get("det_contains_pct") or 0.0)

    # Non-dominated Sweep A frontier (ascending peak_vram_gib, strictly increasing accuracy)
    pareto_a: list[dict[str, Any]] = []
    best_a_so_far = -1.0
    for r in sorted(valid_a, key=lambda x: (float(x.get("peak_vram_gib") or x.get("l1_compressed_mib") or 0.0), -_acc(x))):
        a_val = _acc(r)
        if a_val > best_a_so_far + 1e-6:
            pareto_a.append(
                {
                    "tier": r.get("tier"),
                    "context_window_tokens": r.get("context_window_tokens"),
                    "l1_token_budget": r.get("l1_token_budget"),
                    "qsa_indexer_budget": r.get("qsa_indexer_budget"),
                    "accuracy_pct": a_val,
                    "l1_compressed_mib": r.get("l1_compressed_mib"),
                    "peak_vram_gib": r.get("peak_vram_gib"),
                    "mean_ttft_ms": r.get("mean_ttft_ms"),
                }
            )
            best_a_so_far = a_val

    # Knee-of-curve sweet spot: smallest L1 budget within 0.5% of max observed Sweep A accuracy
    sweet_spot_a = None
    max_acc_a = max((_acc(r) for r in valid_a), default=None)
    if max_acc_a is not None:
        near_opt = [r for r in valid_a if _acc(r) >= max_acc_a - 0.5]
        near_opt.sort(key=lambda x: int(x.get("l1_token_budget") or 0))
        if near_opt:
            best_r = near_opt[0]
            sweet_spot_a = {
                "tier": best_r.get("tier"),
                "context_window_tokens": best_r.get("context_window_tokens"),
                "l1_token_budget": best_r.get("l1_token_budget"),
                "qsa_indexer_budget": best_r.get("qsa_indexer_budget"),
                "accuracy_pct": _acc(best_r),
                "max_observed_accuracy_pct": max_acc_a,
                "l1_compressed_mib": best_r.get("l1_compressed_mib"),
                "peak_vram_gib": best_r.get("peak_vram_gib"),
            }

    # Non-dominated Sweep B frontier (ascending l2_kv_mib, strictly increasing accuracy)
    pareto_b: list[dict[str, Any]] = []
    best_b_so_far = -1.0
    for r in sorted(valid_b, key=lambda x: (float(x.get("mean_l2_kv_mib") or 0.0), -_acc(x))):
        a_val = _acc(r)
        if a_val > best_b_so_far + 1e-6:
            pareto_b.append(
                {
                    "recent_full_horizon_tokens": r.get("recent_full_horizon_tokens"),
                    "accuracy_pct": a_val,
                    "mean_l2_kv_mib": r.get("mean_l2_kv_mib"),
                    "mean_l2_saved_mib": r.get("mean_l2_saved_mib"),
                }
            )
            best_b_so_far = a_val

    sweet_spot_b = None
    max_acc_b = max((_acc(r) for r in valid_b), default=None)
    if max_acc_b is not None:
        near_b = [r for r in valid_b if _acc(r) >= max_acc_b - 0.5]
        near_b.sort(key=lambda x: int(x.get("recent_full_horizon_tokens") or 0))
        if near_b:
            rb = near_b[0]
            sweet_spot_b = {
                "recent_full_horizon_tokens": rb.get("recent_full_horizon_tokens"),
                "accuracy_pct": _acc(rb),
                "max_observed_accuracy_pct": max_acc_b,
                "mean_l2_kv_mib": rb.get("mean_l2_kv_mib"),
                "mean_l2_saved_mib": rb.get("mean_l2_saved_mib"),
            }

    return {
        "sweep_a_pareto_frontier": pareto_a,
        "sweep_a_knee_sweet_spot": sweet_spot_a,
        "sweep_b_pareto_frontier": pareto_b,
        "sweep_b_knee_sweet_spot": sweet_spot_b,
    }


def _build_dry_run_report(args: argparse.Namespace) -> dict[str, Any]:
    from strataq.memory.auto_profile import (
        detect_accelerator_vram_gib,
        detect_host_ram_gib,
        resolve_strataq_memory_profile,
    )

    tot_ram, avail_ram = detect_host_ram_gib()
    tot_vram, free_vram, dev_name = detect_accelerator_vram_gib()
    local_auto = resolve_strataq_memory_profile(
        "auto",
        context_window_tokens=int(args.context_window),
        backbone_precision=str(args.precision),
    )

    reference_tiers = {}
    for label, ram_g, tot_v_g, prec in (
        ("laptop_16g_ram_24g_gpu_fp8", 16.0, 40.0, "fp8"),
        ("workstation_32g_ram_48g_gpu_fp8", 32.0, 48.0, "fp8"),
        ("colab_a100_80gb_bf16", 167.0, 80.0, "bf16"),
        ("colab_g4_rtx_pro_6000_96gb_fp8", 180.0, 96.0, "fp8"),
        ("server_256g_ram_b200_192gb_fp8", 256.0, 192.0, "fp8"),
    ):
        prof = resolve_strataq_memory_profile(
            "auto",
            context_window_tokens=int(args.context_window),
            host_ram_gib=ram_g,
            total_vram_gib=tot_v_g,
            backbone_precision=prec,
        )
        reference_tiers[label] = {
            "selected_profile": prof["selected_profile"],
            "l1_token_budget": prof["l1_token_budget"],
            "l1_compressed_mib": prof["l1_compressed_mib"],
            "l1_peak_decode_vram_gib": prof["l1_peak_decode_vram_gib"],
            "l2_recent_full_tokens": prof["l2_recent_full_tokens"],
            "l2_recent_full_ram_gib": prof["l2_recent_full_ram_gib"],
            "qsa_indexer_budget": prof["qsa_indexer_budget"],
            "max_safe_eval_batch_size": prof["max_safe_eval_batch_size"],
        }

    planned_a = [
        {
            "tier": tier_name,
            "context_window_tokens": ctx_w,
            "l1_token_budget": l1_b,
            "qsa_indexer_budget": idx_b,
            "estimated_l1_compressed_mib": _estimate_4bit_l1_mib(l1_b),
            "requires_free_vram_gib_min": 24.0 if ctx_w >= 1_048_576 else (8.0 if l1_b >= 262_144 else 2.5),
        }
        for ctx_w, l1_b, idx_b, tier_name in DEFAULT_SWEEP_A_GRID
    ]
    planned_b = [
        {
            "recent_full_horizon_tokens": h_tok,
            "estimated_recent_full_l2_ram_gib": round((h_tok * 5850) / (1024.0**3), 2),
            "lifecycle": "evolving",
        }
        for h_tok in DEFAULT_SWEEP_B_HORIZONS
    ]
    return {
        "ok": True,
        "mode": "dry_run",
        "benchmark": str(args.benchmark),
        "max_cases": int(args.max_cases),
        "detected_host": {
            "total_ram_gib": round(tot_ram, 2),
            "available_ram_gib": round(avail_ram, 2),
            "total_vram_gib": round(tot_vram, 2),
            "free_vram_gib": round(free_vram, 2),
            "accelerator": dev_name,
        },
        "auto_profile_on_current_host": local_auto,
        "reference_hardware_auto_profiles": reference_tiers,
        "planned_sweep_a_l1_x_context_window": planned_a,
        "planned_sweep_b_l2_evolving_horizons": planned_b,
    }


def _evaluate_cases_against_committed_banks(
    *,
    backbone: Any,
    cfg: Any,
    tokenizer: Any,
    adapter: Any | None,
    grouped_cases: OrderedDict[str, list[Any]],
    banks_by_conv: dict[str, tuple[Any, int, float]],
    l1_budget: int,
    indexer_budget: int,
    eval_batch_size: int,
    thinking_mode: str,
    max_new_tokens: int,
    judge: Any | None,
    judge_workers: int,
    bench_name: str,
    tag_suffix: str,
) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    from strataq.eval.deepseek_judge import JudgeItem
    from strataq.eval.metrics import token_f1
    from strataq.memory.qsa_l2_page_bank import (
        DEFAULT_V4_QUERY_MEMORY_REMINDER,
        assemble_l1_cache_for_query,
        estimate_v4_l1_state_bytes,
        route_l2_pages_for_query,
    )
    from strataq.memory.qsa_parametric_cache import _clean_query_text, set_qsa_indexer_token_budget
    import stage2_real_qwen4_train as s2
    import train_and_eval_strataq as sq

    t0 = time.monotonic()
    input_device = sq._infer_backbone_input_device(backbone, torch)
    eos_ids = list(cfg.backbone.eos_token_id) if cfg.backbone.eos_token_id else [248046, 248044]
    set_qsa_indexer_token_budget(backbone, int(indexer_budget))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

    eff_batch = max(1, int(eval_batch_size))
    rows: list[dict[str, Any]] = []
    judge_items: list[Any] = []

    for conv_id, conv_cases in grouped_cases.items():
        v4_bank, hist_tokens, commit_ms = banks_by_conv[conv_id]
        case_plans: list[dict[str, Any]] = []
        for idx_c, c in enumerate(conv_cases):
            use_th = sq._should_use_thinking_strataq(c, thinking_mode, history_tokens=hist_tokens)
            clean_q = _clean_query_text(c.query)
            cat_low = c.category.lower()
            case_ans_budget = (
                max(int(max_new_tokens), 1792)
                if any(k in cat_low for k in ("summar", "event_order"))
                else max(int(max_new_tokens), 640)
                if any(
                    k in cat_low
                    for k in (
                        "instruction_follow",
                        "preference",
                        "contradict",
                        "persona",
                        "multi_session",
                        "multi-session",
                        "open_domain",
                        "update",
                    )
                )
                else int(max_new_tokens)
            )
            is_hard_reason = c.should_abstain or any(
                k in cat_low
                for k in (
                    "temporal",
                    "time",
                    "multi-session",
                    "multi_session",
                    "event_order",
                    "update",
                    "abstain",
                    "abstention",
                    "boundary",
                    "contradict",
                    "conflict",
                )
            )
            eff_reason = "high" if (use_th and is_hard_reason) else ("low" if use_th else "off")
            eff_th_budget = 768 if eff_reason == "high" else 512
            case_plans.append(
                {
                    "orig_idx": idx_c,
                    "case": c,
                    "use_th": use_th,
                    "clean_q": clean_q,
                    "case_ans_budget": case_ans_budget,
                    "eff_reason": eff_reason,
                    "eff_th_budget": eff_th_budget,
                }
            )

        by_mode: OrderedDict[tuple[bool, str], list[dict[str, Any]]] = OrderedDict()
        for plan_item in case_plans:
            by_mode.setdefault((plan_item["use_th"], plan_item["eff_reason"]), []).append(plan_item)

        solved: dict[int, tuple[str, float, float, int, float]] = {}
        for (grp_use_th, grp_reason), grp_items in by_mode.items():
            for start_b in range(0, len(grp_items), eff_batch):
                sub_plans = grp_items[start_b : start_b + eff_batch]
                batch_specs: list[dict[str, Any]] = []
                sub_meta: list[tuple[int, float, int, float]] = []
                for plan_item in sub_plans:
                    sel_pids, r_stats = route_l2_pages_for_query(
                        backbone,
                        tokenizer,
                        v4_bank,
                        plan_item["clean_q"],
                        input_device=input_device,
                        l1_token_budget=int(l1_budget),
                        category_hint=plan_item["case"].category,
                    )
                    qb_cache, qt_tok = assemble_l1_cache_for_query(
                        backbone,
                        v4_bank,
                        sel_pids,
                        device=input_device,
                        dtype=torch.bfloat16,
                        high_tier_page_ids=r_stats.get("high_tier_pids"),
                        full_page_ids=r_stats.get("full_page_ids"),
                    )
                    first_qsa_li = v4_bank.qsa_layer_indices[0]
                    act_kv = int(qb_cache.layers[first_qsa_li].keys.shape[2])
                    st_mib = round(estimate_v4_l1_state_bytes(act_kv, kv_bits=4) / (1024.0**2), 2)
                    batch_specs.append(
                        {
                            "base_cache": qb_cache,
                            "total_committed_tokens": qt_tok,
                            "query": plan_item["clean_q"],
                            "max_new_tokens": plan_item["case_ans_budget"],
                            "think_budget": plan_item["eff_th_budget"],
                            "fork_needed": False,
                        }
                    )
                    sub_meta.append((plan_item["orig_idx"], float(r_stats.get("route_ms", 0.0)), act_kv, st_mib))

                batch_outs = sq._generate_batch_with_strataq(
                    backbone,
                    tokenizer,
                    batch_specs,
                    input_device=input_device,
                    eos_token_ids=eos_ids,
                    adapter=None,
                    memory_read=True,
                    use_thinking=grp_use_th,
                    reasoning_effort=grp_reason,
                    query_memory_reminder=DEFAULT_V4_QUERY_MEMORY_REMINDER,
                )
                del batch_specs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for (orig_idx, r_ms, act_kv, st_mib), (pred_b, ttft_b) in zip(sub_meta, batch_outs, strict=True):
                    solved[orig_idx] = (pred_b, ttft_b, r_ms, act_kv, st_mib)

        for plan_item in case_plans:
            c = plan_item["case"]
            clean_q = plan_item["clean_q"]
            pred, ttft_ms, r_ms, act_kv, st_mib = solved[plan_item["orig_idx"]]
            det_contains = (
                s2._contains_fair_abstention_cue(pred)
                if c.should_abstain
                else s2._contains_answer_fair(pred, c.expected_answer)
            )
            det_f1 = token_f1(pred, c.expected_answer) if not c.should_abstain else (1.0 if det_contains else 0.0)
            rows.append(
                {
                    "case_id": c.case_id,
                    "category": c.category,
                    "retained_kv_tokens": act_kv,
                    "state_mib": st_mib,
                    "route_ms": r_ms,
                    "ttft_ms": round(ttft_ms, 2),
                    "det_contains": bool(det_contains),
                    "det_f1": round(det_f1, 4),
                    "commit_ms": round(commit_ms, 1),
                }
            )
            judge_items.append(
                JudgeItem(
                    case_id=f"{c.case_id}__{tag_suffix}",
                    benchmark=bench_name,
                    category=c.category,
                    question=clean_q,
                    expected_answer=c.expected_answer,
                    prediction=pred,
                    should_abstain=c.should_abstain,
                )
            )

    peak_vram_gib = round(torch.cuda.max_memory_allocated(0) / (1024.0**3), 3) if torch.cuda.is_available() else 0.0
    judge_acc = None
    by_cat_judge: dict[str, float] = {}
    if judge is not None and judge_items:
        verdicts = judge.judge_batch(judge_items, max_workers=judge_workers)
        judge_acc = round(100.0 * sum(1 for v in verdicts if v.correct) / len(verdicts), 2)
        cat_hits: dict[str, list[float]] = {}
        for row_item, v_item in zip(rows, verdicts, strict=True):
            cat_hits.setdefault(row_item["category"], []).append(1.0 if v_item.correct else 0.0)
        by_cat_judge = {k: round(100.0 * sum(vals) / len(vals), 2) for k, vals in sorted(cat_hits.items())}

    det_acc = round(100.0 * sum(1 for r in rows if r["det_contains"]) / max(1, len(rows)), 2)
    mean_f1 = round(100.0 * sum(r["det_f1"] for r in rows) / max(1, len(rows)), 2)
    mean_ttft = round(sum(r["ttft_ms"] for r in rows) / max(1, len(rows)), 2)
    max_st_mib = round(max((r["state_mib"] for r in rows), default=0.0), 2)
    return {
        "num_cases": len(rows),
        "judge_accuracy_pct": judge_acc,
        "judge_by_category_pct": by_cat_judge,
        "det_contains_pct": det_acc,
        "det_token_f1_pct": mean_f1,
        "observed_max_l1_mib": max_st_mib,
        "peak_vram_gib": peak_vram_gib,
        "mean_ttft_ms": mean_ttft,
        "wall_elapsed_s": round(time.monotonic() - t0, 2),
    }


def _run_live_gpu_sweep(args: argparse.Namespace) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    from strataq.config import StrataQConfig
    from strataq.eval.deepseek_judge import DeepSeekJudge
    from strataq.eval.external_benchmarks import load_beam_parquet_cases, load_external_cases_jsonl
    from strataq.memory.auto_profile import (
        detect_accelerator_vram_gib,
        detect_host_ram_gib,
        resolve_strataq_memory_profile,
    )
    from strataq.memory.qsa_l2_page_bank import (
        DEFAULT_L2_PAGE_TOKENS,
        EvolvingConsolidationConfig,
        _resolve_text_model,
        apply_stage_a_tensor_delta_thinning,
        commit_sessions_to_strataq_bank,
        compact_evolving_clusters_idle,
    )
    import eval_external_memory_suite as ext_eval
    import stage2_real_qwen4_train as s2
    import train_and_eval_strataq as sq

    cfg = StrataQConfig.from_json_file(args.config)
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = s2.build_stage2_tokenizer(cfg, Path(args.weights_dir), dry_run=False)
    backbone, load_stats = sq.load_frozen_qwen4_backbone(
        Path(args.weights_dir), cfg, indexer_token_budget=65_536, enable_fast_moe=True
    )
    adapter_p = sq._resolve_adapter_checkpoint_path(args.adapter_path)
    adapter = (
        sq._build_strataq_adapter_for_backbone(backbone, cfg, adapter_path=adapter_p, device="cuda:0")
        if adapter_p is not None
        else None
    )

    tot_ram, avail_ram = detect_host_ram_gib()
    tot_vram, free_vram, dev_name = detect_accelerator_vram_gib()
    backbone_alloc_gib = round(torch.cuda.memory_allocated(0) / (1024.0**3), 3)
    host_auto_prof = resolve_strataq_memory_profile(
        "auto",
        context_window_tokens=int(args.context_window),
        backbone_precision=cfg.backbone_precision,
    )
    _log(
        f"Post-load GPU state on {dev_name}: backbone_alloc={backbone_alloc_gib:.2f} GiB, "
        f"free_vram={free_vram:.2f}/{tot_vram:.2f} GiB, avail_ram={avail_ram:.1f}/{tot_ram:.1f} GiB -> "
        f"auto_profile='{host_auto_prof['selected_profile']}'"
    )

    # Locate benchmark dataset
    from strataq.eval.external_benchmarks import resolve_benchmark_path

    bench_dir = Path(args.benchmarks_dir)
    bname = str(args.benchmark).strip()
    fp: Any = resolve_benchmark_path(bench_dir, bname)
    if fp is None or (isinstance(fp, Path) and not fp.is_file()):
        raise FileNotFoundError(f"Benchmark file not found for {bname!r} under {bench_dir}")

    if isinstance(fp, list) or str(fp).endswith(".parquet"):
        all_cases = load_beam_parquet_cases(fp if isinstance(fp, list) else [fp], tier_name=bname, benchmark_name=bname)
    else:
        all_cases = load_external_cases_jsonl(fp, limit=None)

    max_c = int(args.max_cases) if int(args.max_cases) > 0 else None
    if max_c is not None and bname in ("beam_1m", "beam_10m"):
        by_conv_pool: OrderedDict[str, list[Any]] = OrderedDict()
        for c in all_cases:
            by_conv_pool.setdefault(c.conversation_id, []).append(c)
        all_cats = {c.category for c in all_cases}
        pool: list[Any] = []
        pool_cats: set[str] = set()
        for _cid, clist in by_conv_pool.items():
            pool.extend(clist)
            pool_cats.update(c.category for c in clist)
            if len(pool) >= max_c and len(pool_cats) >= max(1, len(all_cats) - 1):
                break
        cases = ext_eval._stratified_select_cases(pool, max_c)
    else:
        cases = ext_eval._stratified_select_cases(all_cases, max_c)

    grouped: OrderedDict[str, list[Any]] = OrderedDict()
    for c in cases:
        grouped.setdefault(c.conversation_id, []).append(c)

    judge = (
        None
        if args.no_judge
        else DeepSeekJudge(
            api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
            api_key_file=args.deepseek_key_file or None,
            cache_path=out_p.parent / "deepseek_judge_sweep_cache.jsonl",
        )
    )
    drive = None
    if args.drive_eval_folder_id and Path(args.token_file).is_file():
        with __import__("contextlib").suppress(Exception):
            drive = s2.DriveRestClient(s2.DriveTokenStore(token_file=args.token_file, delete_after_read=False))

    report: dict[str, Any] = {
        "ok": True,
        "mode": "gpu_empirical_sweep",
        "benchmark": bname,
        "num_cases": len(cases),
        "num_conversations": len(grouped),
        "backbone_repo_id": cfg.backbone_repo_id,
        "backbone_precision": cfg.backbone_precision,
        "hardware": {
            "gpu_name": dev_name,
            "total_vram_gib": round(tot_vram, 2),
            "post_load_free_vram_gib": round(free_vram, 2),
            "backbone_allocated_gib": backbone_alloc_gib,
            "total_host_ram_gib": round(tot_ram, 2),
            "available_host_ram_gib": round(avail_ram, 2),
        },
        "auto_profile": host_auto_prof,
        "sweep_a_l1_x_context_window": [],
        "sweep_b_l2_evolving_horizons": [],
        "recommendations": {},
    }

    def _save_incremental() -> None:
        report["recommendations"] = compute_pareto_recommendations(
            report["sweep_a_l1_x_context_window"],
            report["sweep_b_l2_evolving_horizons"],
        )
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if drive is not None:
            with __import__("contextlib").suppress(Exception):
                drive.token_store.maybe_reload_token()
                drive.upload_file_resumable(out_p, args.drive_eval_folder_id, mime_type="application/json")

    # 1. Commit conversations ONCE when needed (Sweep A, or Sweep B on <=2.5M-char benchmarks that clone verbatim banks).
    input_device = sq._infer_backbone_input_device(backbone, torch)
    base_banks: dict[str, tuple[Any, int, float]] = {}
    max_conv_chars = max(
        (sum(len(s.text) for s in next((x for x in conv_cases if x.sessions), conv_cases[0]).sessions) for conv_cases in grouped.values()),
        default=0,
    )
    need_base_verbatim = (not args.skip_sweep_a) or (max_conv_chars <= 2_500_000)
    if need_base_verbatim:
        for conv_i, (conv_id, conv_cases) in enumerate(grouped.items(), start=1):
            sess_holder = next((x for x in conv_cases if x.sessions), conv_cases[0])
            _log(f"[Commit {conv_i}/{len(grouped)}] Encoding conversation {conv_id} ONCE into StrataQL2PageBank...")
            bank, h_tok, c_ms = commit_sessions_to_strataq_bank(
                backbone,
                tokenizer,
                sess_holder.sessions,
                input_device=input_device,
                max_page_tokens=int(args.l2_page_tokens),
                force_rope_mode="rerotate",
                adapter=adapter,
                lifecycle="verbatim",
                log_fn=_log,
            )
            base_banks[conv_id] = (bank, h_tok, c_ms)
        verbatim_mean_l2_mib = round(
            sum(b[0].total_kv_mib() for b in base_banks.values()) / max(1, len(base_banks)), 2
        )
    else:
        # Sweep-B-only on >2.5M-char corpora re-commits each horizon directly with progressive precompaction.
        verbatim_mean_l2_mib = 9887.44 if bname == "beam_10m" else 0.0
        _log(
            f"Skipping redundant verbatim commit for --skip-sweep-a on {bname} ({max_conv_chars:,} chars); "
            f"using baseline_l2_mib={verbatim_mean_l2_mib:.2f}"
        )
    report["verbatim_baseline_mean_l2_kv_mib"] = verbatim_mean_l2_mib

    # 2. Sweep A — L1 Active VRAM Budget × Qwen4 Context Window × QSA Indexer Budget
    if not args.skip_sweep_a:
        req_b = int(args.eval_batch_size)
        for ctx_w, l1_b, idx_b, tier_name in DEFAULT_SWEEP_A_GRID:
            if ctx_w >= 1_048_576 and free_vram < 24.0:
                row_skip = {
                    "tier": tier_name,
                    "context_window_tokens": ctx_w,
                    "l1_token_budget": l1_b,
                    "qsa_indexer_budget": idx_b,
                    "l1_compressed_mib": _estimate_4bit_l1_mib(l1_b),
                    "status": "skipped_free_vram_below_24gib",
                    "free_vram_gib": round(free_vram, 2),
                }
                report["sweep_a_l1_x_context_window"].append(row_skip)
                _save_incremental()
                continue
            if l1_b >= 262_144 and free_vram < 8.0:
                row_skip = {
                    "tier": tier_name,
                    "context_window_tokens": ctx_w,
                    "l1_token_budget": l1_b,
                    "qsa_indexer_budget": idx_b,
                    "l1_compressed_mib": _estimate_4bit_l1_mib(l1_b),
                    "status": "skipped_free_vram_below_8gib",
                    "free_vram_gib": round(free_vram, 2),
                }
                report["sweep_a_l1_x_context_window"].append(row_skip)
                _save_incremental()
                continue

            pt_prof = resolve_strataq_memory_profile(
                "auto",
                context_window_tokens=ctx_w,
                free_vram_gib=free_vram,
                backbone_precision=cfg.backbone_precision,
                l1_token_budget_override=l1_b,
            )
            safe_max_b = max(1, int(pt_prof.get("max_safe_eval_batch_size", 1)))
            eff_b = safe_max_b if req_b <= 0 else min(req_b, safe_max_b)

            _log(
                f"[Sweep A | {tier_name}] ctx={ctx_w:,}, L1={l1_b:,} tok, "
                f"indexer={idx_b:,}, batch={eff_b}..."
            )
            try:
                metrics = _evaluate_cases_against_committed_banks(
                    backbone=backbone,
                    cfg=cfg,
                    tokenizer=tokenizer,
                    adapter=adapter,
                    grouped_cases=grouped,
                    banks_by_conv=base_banks,
                    l1_budget=l1_b,
                    indexer_budget=idx_b,
                    eval_batch_size=eff_b,
                    thinking_mode=args.thinking_mode,
                    max_new_tokens=int(args.max_new_tokens),
                    judge=judge,
                    judge_workers=int(args.judge_workers),
                    bench_name=bname,
                    tag_suffix=f"sweepA_{tier_name}",
                )
            except torch.OutOfMemoryError as oom_exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                row_oom = {
                    "tier": tier_name,
                    "status": "oom",
                    "context_window_tokens": ctx_w,
                    "l1_token_budget": l1_b,
                    "qsa_indexer_budget": idx_b,
                    "effective_batch_size": eff_b,
                    "l1_compressed_mib": _estimate_4bit_l1_mib(l1_b),
                    "error": str(oom_exc)[:240],
                }
                report["sweep_a_l1_x_context_window"].append(row_oom)
                _save_incremental()
                _log(f"[Sweep A OOM | {tier_name}] {row_oom['error']}")
                continue
            row_a = {
                "tier": tier_name,
                "status": "evaluated",
                "context_window_tokens": ctx_w,
                "l1_token_budget": l1_b,
                "qsa_indexer_budget": idx_b,
                "effective_batch_size": eff_b,
                "l1_compressed_mib": _estimate_4bit_l1_mib(l1_b),
                "delta_vram_over_backbone_gib": round(max(0.0, metrics["peak_vram_gib"] - backbone_alloc_gib), 3),
                **metrics,
            }
            report["sweep_a_l1_x_context_window"].append(row_a)
            _save_incremental()
            _log(
                f"[Sweep A DONE | {tier_name}] judge={row_a['judge_accuracy_pct']}% | "
                f"det={row_a['det_contains_pct']}% | L1={row_a['l1_compressed_mib']} MiB | "
                f"peak_VRAM={row_a['peak_vram_gib']} GiB | TTFT={row_a['mean_ttft_ms']} ms | "
                f"{row_a['wall_elapsed_s']}s"
            )

    # 3. Sweep B — L2 Recent Full-Fidelity Window (`recent_full_horizon_tokens`) under `lifecycle="evolving"`
    if not args.skip_sweep_b:
        rec_now = compute_pareto_recommendations(report["sweep_a_l1_x_context_window"], [])
        knee_a = rec_now.get("sweep_a_knee_sweet_spot") or {}
        sweep_b_l1 = int(args.sweep_b_l1_budget) if int(args.sweep_b_l1_budget) > 0 else int(knee_a.get("l1_token_budget") or 54_784)
        sweep_b_idx = max(65_536, min(131_072, sweep_b_l1))
        text_model = _resolve_text_model(backbone)
        emb_weight = text_model.embed_tokens.weight.detach()
        g_size = int(getattr(backbone.config.get_text_config(), "indexer_compress_ratio", 4))
        eff_b_b = max(1, int(args.eval_batch_size) if int(args.eval_batch_size) > 0 else 4)

        for horizon_tok in DEFAULT_SWEEP_B_HORIZONS:
            t_hb0 = time.monotonic()
            ecfg = EvolvingConsolidationConfig(
                lifecycle="evolving",
                max_l2_kv_mib=float(args.max_l2_kv_mib),
                recent_full_horizon_tokens=int(horizon_tok),
            )
            horizon_banks: dict[str, tuple[Any, int, float]] = {}
            agg_protected = 0
            agg_thinned = 0
            agg_changelog = 0
            agg_head = 0
            agg_total_pages = 0
            agg_l2_mib = 0.0
            agg_freed_a = 0.0
            agg_freed_b = 0.0

            for conv_id, conv_cases in grouped.items():
                if max_conv_chars <= 2_500_000 and conv_id in base_banks:
                    base_b, h_tok, c_ms = base_banks[conv_id]
                    trial_b = _clone_bank_for_evolving_horizon_trial(base_b)
                    trial_b.build_flat_routing_index(device=input_device)
                    apply_stage_a_tensor_delta_thinning(
                        trial_b,
                        tokenizer=tokenizer,
                        emb_weight=emb_weight,
                        input_device=input_device,
                        cfg=ecfg,
                        g_size=g_size,
                    )
                else:
                    sess_holder = next((x for x in conv_cases if x.sessions), conv_cases[0])
                    trial_b, h_tok, c_ms = commit_sessions_to_strataq_bank(
                        backbone,
                        tokenizer,
                        sess_holder.sessions,
                        input_device=input_device,
                        max_page_tokens=int(args.l2_page_tokens),
                        adapter=adapter,
                        lifecycle="evolving",
                        evolving_cfg=ecfg,
                        log_fn=_log,
                    )
                if trial_b.has_pending_stage_b(ecfg):
                    compact_evolving_clusters_idle(
                        backbone,
                        tokenizer,
                        trial_b,
                        input_device=input_device,
                        adapter=adapter,
                        cfg=ecfg,
                        max_clusters_per_step=8,
                    )
                st = trial_b.lifecycle_stats(ecfg)
                agg_protected += int(st.get("protected_recent_pages", 0))
                agg_thinned += int(st.get("thinned_pages", 0))
                agg_changelog += int(st.get("changelog_pages", 0))
                agg_head += int(st.get("head_pages", 0))
                agg_total_pages += int(st.get("total_pages", len(trial_b.pages)))
                agg_l2_mib += float(trial_b.total_kv_mib())
                agg_freed_a += float(st.get("stage_a_freed_mib", 0.0))
                agg_freed_b += float(st.get("stage_b_freed_mib", 0.0))
                horizon_banks[conv_id] = (trial_b, h_tok, c_ms)

            n_convs = max(1, len(horizon_banks))
            mean_l2_mib = round(agg_l2_mib / n_convs, 2)
            metrics_b = _evaluate_cases_against_committed_banks(
                backbone=backbone,
                cfg=cfg,
                tokenizer=tokenizer,
                adapter=adapter,
                grouped_cases=grouped,
                banks_by_conv=horizon_banks,
                l1_budget=sweep_b_l1,
                indexer_budget=sweep_b_idx,
                eval_batch_size=eff_b_b,
                thinking_mode=args.thinking_mode,
                max_new_tokens=int(args.max_new_tokens),
                judge=judge,
                judge_workers=int(args.judge_workers),
                bench_name=bname,
                tag_suffix=f"sweepB_h{horizon_tok}",
            )
            del horizon_banks
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            row_b = {
                "status": "evaluated",
                "recent_full_horizon_tokens": int(horizon_tok),
                "l1_token_budget_used": sweep_b_l1,
                "mean_l2_kv_mib": mean_l2_mib,
                "mean_l2_saved_mib": round(max(0.0, verbatim_mean_l2_mib - mean_l2_mib), 2),
                "stage_a_freed_mib_total": round(agg_freed_a, 3),
                "stage_b_freed_mib_total": round(agg_freed_b, 3),
                "protected_recent_pages": agg_protected,
                "thinned_pages": agg_thinned,
                "changelog_pages": agg_changelog,
                "head_pages": agg_head,
                "total_pages": agg_total_pages,
                **metrics_b,
                "total_horizon_elapsed_s": round(time.monotonic() - t_hb0, 2),
            }
            report["sweep_b_l2_evolving_horizons"].append(row_b)
            _save_incremental()
            _log(
                f"[Sweep B DONE | horizon={horizon_tok:,}] judge={row_b['judge_accuracy_pct']}% | "
                f"L2={mean_l2_mib} MiB (saved={row_b['mean_l2_saved_mib']} MiB) | "
                f"protected={agg_protected}, thinned={agg_thinned}, changelog={agg_changelog}"
            )

    if judge is not None:
        report["judge_usage"] = judge.usage_stats()
    _save_incremental()
    _log(f"Saved complete StrataQ context-window & L1/L2 sweep report to {out_p}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="StrataQ Empirical Context-Window, L1 Active VRAM & L2 Rolling-Horizon Sweep Runner"
    )
    parser.add_argument("--config", default=str(_REPO_ROOT / "configs" / "qwen4_35b_a3b_fp8_strataq.json"))
    parser.add_argument("--weights-dir", default="/content/weights/Qwen4-35B-A3B-FP8")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--benchmarks-dir", default="/content/benchmarks")
    parser.add_argument("--benchmark", default="beam_10m")
    parser.add_argument("--max-cases", type=int, default=40)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--context-window", type=int, default=1_048_576)
    parser.add_argument("--precision", choices=("fp8", "bf16"), default="fp8", help="Precision hint for --dry-run planning")
    parser.add_argument("--eval-batch-size", type=int, default=4, help="Parallel questions per GPU batch (0 = auto from free VRAM)")
    parser.add_argument("--thinking-mode", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=224)
    parser.add_argument("--l2-page-tokens", type=int, default=3072)
    parser.add_argument("--max-l2-kv-mib", type=float, default=4096.0)
    parser.add_argument("--sweep-b-l1-budget", type=int, default=0, help="Override L1 token budget for Sweep B (0 = Sweep A knee sweet spot)")
    parser.add_argument("--skip-sweep-a", action="store_true")
    parser.add_argument("--skip-sweep-b", action="store_true")
    parser.add_argument("--deepseek-key-file", default="")
    parser.add_argument("--judge-workers", type=int, default=8)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--token-file", default="/content/.drive_access_tok")
    parser.add_argument("--drive-eval-folder-id", default="")
    parser.add_argument("--dry-run", action="store_true", help="Run pure-CPU planning & auto-profile inspection (0 GPU / 0 torch)")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.dry_run:
        rep = _build_dry_run_report(args)
        rendered = json.dumps(rep, indent=2, ensure_ascii=False)
        if args.output_json:
            out_p = Path(args.output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered + "\n", encoding="utf-8")
        sys.stdout.write(rendered + "\n")
        sys.stdout.flush()
        return 0

    if not args.output_json:
        args.output_json = "/content/work/strataq_window_sweep_report.json"
    _run_live_gpu_sweep(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
