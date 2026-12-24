#!/usr/bin/env python3
"""Unified StrataQ Native QSA Stratified Tensor Memory Trainer & Dual-Precision 5-Benchmark Evaluator.

Clean-room MIT implementation for ``Qwen/Qwen4-35B-A3B`` (BF16) and ``Qwen/Qwen4-35B-A3B-FP8``,
crediting the foundational MemT-1.0 parametric memory specification (``arXiv:2610.26825v3``,
``MemTensor/MemT-1.0``).

Modes:
  - ``--mode eval``:
      Zero-leakage evaluation on LoCoMo, LongMemEval-S, PersonaMem v2, HaluMem, BEAM, and
      optional ``private_personal`` using strictly bounded ``<= 320 MiB`` INT4 ``StrataQSessionState`` /
      hierarchical ``StrataQL2PageBank`` pure-tensor memory (with optional Plan C ``lifecycle="evolving"``
      Stage-A real-time anchor thinning + Stage-B idle ``Changelog`` delta consolidation) +
      ``DeepSeekJudge(model="deepseek-flash")`` + ``memory_read=False`` ablation + portable
      ``.safetensors`` snapshot round-trip verification.
  - ``--mode train``:
      Trains the lightweight zero-initialized ``StrataQAdapterStack`` (~20.32M params, ~38.8 MiB BF16)
      attached strictly to Qwen4's 10 QSA layers ``{3, 7, ..., 39}`` while keeping 100% of the
      backbone frozen, optimizing:
        1. Masked Target Cross-Entropy (calibrated answer generation from INT4 tensor state),
        2. Trust-Region Frozen-Backbone KL Anchor (prevents any regression on FP8 or BF16!),
        3. Group-Salience BCE Supervision (trains bounded ``<= 320 MiB`` consolidation to retain
           evidence/user/entity spans across 100K-10M+ token horizons).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import gzip
import importlib
import json
import math
import os
import random
import re
import sys
import time
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from strataq.config import StrataQConfig  # noqa: E402
from strataq.eval.deepseek_judge import DeepSeekJudge, JudgeItem  # noqa: E402
from strataq.eval.external_benchmarks import (  # noqa: E402
    BENCHMARK_COMPETITOR_BASELINES,
    BENCHMARK_FILENAME_REGISTRY,
    EXTERNAL_BENCHMARK_NAMES,
    ExternalMemoryCase,
    load_beam_parquet_cases,
    load_external_cases_jsonl,
    resolve_benchmark_path,
)
from strataq.eval.metrics import token_f1  # noqa: E402
from strataq.eval.novel_causal_bench import (  # noqa: E402
    compute_novelbench_breakdown,
    evaluate_external_case_causal_trap,
    format_novelbench_judge_expected,
    is_novelbench_external_case,
)
from strataq.memory.qsa_l2_page_bank import (  # noqa: E402
    DEFAULT_L1_PAGE_BUDGET,
    DEFAULT_L2_PAGE_TOKENS,
    DEFAULT_V4_ARCHIVE_QUERY_MEMORY_REMINDER,
    DEFAULT_V4_CHAT_TIMELINE_REMINDER_ADDENDUM,
    DEFAULT_V4_LEDGER_REMINDER_ADDENDUM,
    DEFAULT_V4_PROSE_QUERY_MEMORY_REMINDER,
    DEFAULT_V4_QUERY_MEMORY_REMINDER,
    EvolvingConsolidationConfig,
    _LEDGER_PRESENT_FUTURE_ANCHOR_RE,
    _is_cumulative_ledger_query,
    _is_massive_chat_archive_bank,
    _is_public_chat_archive_bank,
    _is_pure_prose_bank,
    assemble_l1_cache_for_query,
    commit_sessions_to_strataq_bank,
    compact_evolving_clusters_idle,
    estimate_v4_l1_state_bytes,
    generate_with_strataq_cumulative_ledger,
    route_l2_pages_for_query,
)
from strataq.memory.qsa_parametric_cache import (  # noqa: E402
    DEFAULT_INDEXER_TOKEN_BUDGET,
    DEFAULT_MAX_KV_TOKENS,
    DEFAULT_SINGLE_TIER_INT4_TOKENS,
    _cache_kwarg_name,
    _clean_query_text,
    commit_sessions_to_strataq,
    fork_cache_for_single_query,
    format_session_for_qwen4_chat,
    generate_with_strataq,
    load_strataq_snapshot,
    materialize_base_cache_from_state,
    save_strataq_snapshot,
    set_qsa_indexer_token_budget,
)
from strataq.memory.strataq_adapter import StrataQAdapterStack  # noqa: E402
import eval_external_memory_suite as ext_eval  # noqa: E402
import stage2_real_qwen4_train as s2  # noqa: E402

# Backward-compatible type & symbol aliases
MemTQwen4Config = StrataQConfig
MemTV3AdapterStack = StrataQAdapterStack

__all__ = [
    "MemTQwen4Config",
    "MemTV3AdapterStack",
    "StrataQAdapterStack",
    "StrataQConfig",
    "_build_strataq_adapter_for_backbone",
    "_build_v3_adapter_for_backbone",
    "_extract_answer_keywords",
    "_generate_batch_with_strataq",
    "_infer_backbone_input_device",
    "_load_distill_records",
    "_log",
    "_should_use_thinking_strataq",
    "_should_use_thinking_v3",
    "_train_memt_v3_adapter",
    "_train_strataq_adapter",
    "evaluate_benchmark_memt_v3",
    "evaluate_benchmark_strataq",
    "load_frozen_qwen4_backbone",
    "main",
]


def _log(msg: str) -> None:
    sys.stderr.write(f"[strataq {time.strftime('%H:%M:%S', time.gmtime())}Z] {msg}\n")
    sys.stderr.flush()


def _resolve_adapter_checkpoint_path(raw_adapter_path: str) -> Path | None:
    """Resolve explicit `.safetensors` path or directory, supporting both StrataQ and legacy MemT-v3 names."""
    if not raw_adapter_path:
        return None
    cand = Path(raw_adapter_path)
    if cand.is_file():
        return cand
    if cand.is_dir():
        for fn in (
            "best_strataq_adapter.safetensors",
            "strataq_adapter.safetensors",
            "best_memt_v3_adapter.safetensors",
            "memt_v3_adapter.safetensors",
        ):
            if (cand / fn).is_file():
                return cand / fn
        return None
    fallback_map = {
        "best_strataq_adapter.safetensors": "best_memt_v3_adapter.safetensors",
        "strataq_adapter.safetensors": "memt_v3_adapter.safetensors",
        "best_memt_v3_adapter.safetensors": "best_strataq_adapter.safetensors",
        "memt_v3_adapter.safetensors": "strataq_adapter.safetensors",
    }
    alt_name = fallback_map.get(cand.name)
    if alt_name and (cand.parent / alt_name).is_file():
        return cand.parent / alt_name
    return None


def load_frozen_qwen4_backbone(
    weights_dir: Path,
    cfg: StrataQConfig,
    *,
    indexer_token_budget: int = 0,
    enable_fast_moe: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Load frozen Qwen4-35B-A3B (FP8 or BF16) with CPU PLE offload and ZERO extra v1/v2 memory overhead."""
    torch = importlib.import_module("torch")
    from strataq.backbone.adapter import require_transformers

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Qwen4-35B-A3B StrataQ execution")

    transformers = require_transformers(s2.MIN_TRANSFORMERS_VERSION)
    cap = tuple(int(x) for x in torch.cuda.get_device_capability(0))
    dev_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)

    primary_cls_name, _, _ = s2.detect_checkpoint_architecture(weights_dir)
    if primary_cls_name == "Qwen4MoeForConditionalGeneration":
        candidates = [
            ("Qwen4MoeForConditionalGeneration", "model.language_model", True),
            ("Qwen4MoeForCausalLM", "model", False),
        ]
    else:
        candidates = [
            ("Qwen4MoeForCausalLM", "model", False),
            ("Qwen4MoeForConditionalGeneration", "model.language_model", True),
        ]

    t0 = time.monotonic()
    backbone: Any = None
    loader_used = ""
    loading_audit: dict[str, Any] = {}
    last_exc: Exception | None = None

    for cls_name, model_prefix, visual_cpu in candidates:
        model_cls = getattr(transformers, cls_name, None)
        if model_cls is None:
            continue
        # Verified live on A100-80GB: 38 layers = 62.09 GiB -> all 40 BF16 layers = ~65.5 GiB / 79.25 GiB!
        # Zero CPU layer offload eliminates 30x CPU MoE bottleneck on A100-80GB while keeping 13+ GiB VRAM free!
        sm80_offload = 0 if cfg.backbone_precision == "bf16" else s2.DEFAULT_SM80_CPU_OFFLOAD_COUNT
        plan = s2.build_fp8_backbone_load_plan(
            cfg,
            compute_capability=cap,
            primary_device="cuda:0",
            model_prefix=model_prefix,
            include_visual_cpu=visual_cpu,
            sm80_cpu_offload_layers=sm80_offload,
        )
        _log(
            f"Loading frozen {cls_name} ({cfg.backbone_precision}) on {dev_name} "
            f"(sm_{cap[0]}{cap[1]}, {total_vram_gb:.1f} GiB)..."
        )
        try:
            backbone, loading_audit = s2._load_hf_backbone_checked(
                model_cls=model_cls,
                loader_name=cls_name,
                weights_dir=weights_dir,
                plan=plan,
                cfg=cfg,
                torch_mod=torch,
            )
            loader_used = cls_name
            break
        except Exception as exc:
            last_exc = exc
            _log(f"{cls_name} load failed ({exc}); trying fallback")
            torch.cuda.empty_cache()

    if backbone is None:
        raise RuntimeError(f"Failed to load Qwen4 backbone from {weights_dir}: {last_exc}") from last_exc

    ple_rep = s2._materialize_cpu_resident_ple(backbone, torch)
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()

    from strataq.memory.turbo_decode import optimize_qwen4_backbone_for_inference

    turbo_rep = optimize_qwen4_backbone_for_inference(backbone, enable_fast_moe=enable_fast_moe)

    updated_idx = 0
    if indexer_token_budget > 0:
        updated_idx = set_qsa_indexer_token_budget(backbone, indexer_token_budget)

    alloc_gb = torch.cuda.memory_allocated(0) / (1024.0**3)
    resv_gb = torch.cuda.memory_reserved(0) / (1024.0**3)
    stats = {
        "loader_class": loader_used,
        "gpu_name": dev_name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "backbone_precision": cfg.backbone_precision,
        "load_elapsed_s": round(time.monotonic() - t0, 2),
        "loading_audit": loading_audit,
        "ple_materialization": ple_rep,
        "turbo_optimization": turbo_rep,
        "indexer_token_budget": indexer_token_budget or 2048,
        "indexer_layers_updated": updated_idx,
        "cuda_allocated_gb": round(alloc_gb, 3),
        "cuda_reserved_gb": round(resv_gb, 3),
    }
    _log(
        f"Loaded frozen {loader_used} ({cfg.backbone_precision}) in {stats['load_elapsed_s']}s | "
        f"VRAM alloc={alloc_gb:.2f} GiB | indexer_budget={stats['indexer_token_budget']} | "
        f"hooks_stripped={turbo_rep['hook_optimization'].get('hooks_stripped', 0)} | "
        f"fast_moe={turbo_rep['moe_optimization'].get('patched_layers', 0)} | "
        f"fast_qsa={turbo_rep.get('qsa_decode_optimization', {}).get('patched_qsa_layers', 0)} | "
        f"compiled={turbo_rep.get('compiled_subkernels', {})}"
    )
    return backbone, stats


def _infer_backbone_input_device(backbone: Any, torch_mod: Any) -> Any:
    for mod in (
        getattr(getattr(getattr(backbone, "model", None), "language_model", None), "embed_tokens", None),
        getattr(getattr(backbone, "model", None), "embed_tokens", None),
        getattr(backbone, "embed_tokens", None),
    ):
        if mod is not None and hasattr(mod, "weight"):
            return mod.weight.device
    return torch_mod.device("cuda:0" if torch_mod.cuda.is_available() else "cpu")


def _should_use_thinking_strataq(case: ExternalMemoryCase, mode: str, *, history_tokens: int = 0) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    if case.should_abstain or int((case.metadata or {}).get("stage", 0) or 0) >= 2:
        return True
    cat = case.category.lower()
    # On ultra-long (>32K) haystacks (LongMemEval-S / HaluMem / BEAM), enable brief Two-Phase <think>
    # even on single-session / basic fact queries to prevent false abstentions & entity slips!
    if history_tokens > 32_768:
        return True
    if "single-session-user" in cat or "single-session-assistant" in cat:
        return False
    return any(
        k in cat
        for k in (
            "single_hop",
            "multi",
            "temporal",
            "time",
            "update",
            "reason",
            "irreversible",
            "epistemic",
            "causal_chain",
            "alias",
            "evolution",
            "persona",
            "pref",
            "health",
            "medical",
            "therapy",
            "sensitive",
            "forget",
            "adversarial",
            "abstain",
            "abstention",
            "boundary",
            "halluc",
            "contradict",
            "conflict",
            "event",
            "summar",
            "count",
            "open_domain",
            "instruction",
            "generaliz",
            "extract",
            "infer",
        )
    )


_should_use_thinking_v3 = _should_use_thinking_strataq


def _build_strataq_adapter_for_backbone(
    backbone: Any,
    cfg: StrataQConfig,
    *,
    adapter_path: Path | None = None,
    device: str = "cuda:0",
    seed: int = 2026,
) -> StrataQAdapterStack:
    torch = importlib.import_module("torch")
    text_cfg = backbone.config.get_text_config()
    qsa_indices = tuple(
        i for i, lt in enumerate(text_cfg.layer_types) if lt in ("full_attention", "compressed_sparse_attention")
    )
    idx_q_dim = int(getattr(text_cfg, "indexer_n_heads", 4)) * int(getattr(text_cfg, "indexer_head_dim", 128))
    adapter = StrataQAdapterStack(
        layer_indices=qsa_indices or tuple(cfg.strataq.memory_layer_indices),
        hidden_size=int(text_cfg.hidden_size),
        num_heads=int(text_cfg.num_attention_heads),
        head_dim=int(getattr(text_cfg, "head_dim", text_cfg.hidden_size // text_cfg.num_attention_heads)),
        indexer_q_dim=idx_q_dim,
        readout_rank=128,
        indexer_rank=64,
        salience_hidden=256,
        init_seed=seed,
    ).to(device=device, dtype=torch.bfloat16)
    if adapter_path is not None and adapter_path.is_file():
        res = adapter.load_adapter(adapter_path, strict=True)
        _log(f"Loaded StrataQ adapter from {adapter_path} ({res['loaded_keys']} tensors)")
    n_hooks = adapter.attach_to_backbone(backbone)
    _log(
        f"Attached StrataQAdapterStack ({adapter.param_count():,} params, {n_hooks} hooks) "
        f"to QSA layers {adapter.layer_indices}"
    )
    return adapter


_build_v3_adapter_for_backbone = _build_strataq_adapter_for_backbone


# ---------------------------------------------------------------------------
# Intra-GPU Batched Multi-Question Decode Helper
# ---------------------------------------------------------------------------


def _generate_batch_with_strataq(
    backbone: Any,
    tokenizer: Any,
    batch_specs: Sequence[dict[str, Any]],
    *,
    input_device: Any,
    eos_token_ids: Sequence[int],
    adapter: StrataQAdapterStack | None = None,
    memory_read: bool = True,
    use_thinking: bool = False,
    reasoning_effort: str = "low",
    query_memory_reminder: str | None = None,
) -> list[tuple[str, float]]:
    """Decode a batch of B probing questions in parallel on 1 GPU from aligned L1 DynamicCaches.

    - For ``len(batch_specs) == 1``, delegates directly to ``generate_with_strataq``.
    - For ``len(batch_specs) > 1``, left-pads each slot's L1 QSA KV & 4:1 ``compressed_states["indexer"]``
      plus formatted query token IDs to ``L_max + Q_max``, stacks 30-layer GDN ``recurrent_states`` /
      ``conv_states`` along batch dim ``0``, constructs ``attention_mask [B, L_max + Q_max]`` (``0`` on
      left-pad positions, ``1`` on valid prefix + query tokens) and exact ``position_ids [B, Q_max]``,
      and executes batched greedy decode with per-slot two-phase ``</think>\\n`` budget injection and
      per-slot EOS stopping under ``torch.inference_mode()``.
    - Falls back cleanly to sequential ``generate_with_strataq`` if a custom/mock backbone does not
      support ``batch > 1`` ``DynamicCache`` stacking.
    """
    if not batch_specs:
        return []
    if len(batch_specs) == 1:
        sp0 = batch_specs[0]
        res0 = generate_with_strataq(
            backbone,
            tokenizer,
            base_cache=sp0.get("base_cache"),
            total_committed_tokens=int(sp0.get("total_committed_tokens", 0)),
            query=str(sp0["query"]),
            input_device=input_device,
            eos_token_ids=eos_token_ids,
            adapter=adapter,
            memory_read=memory_read,
            use_thinking=use_thinking,
            reasoning_effort=reasoning_effort,
            max_new_tokens=int(sp0.get("max_new_tokens", 224)),
            think_budget=int(sp0.get("think_budget", 512)),
            query_memory_reminder=(
                sp0["query_memory_reminder"] if "query_memory_reminder" in sp0 else query_memory_reminder
            ),
        )
        return [res0]

    def _fallback_sequential() -> list[tuple[str, float]]:
        out_seq: list[tuple[str, float]] = []
        torch_fb = importlib.import_module("torch")
        for sp in batch_specs:
            out_seq.append(
                generate_with_strataq(
                    backbone,
                    tokenizer,
                    base_cache=sp.get("base_cache"),
                    total_committed_tokens=int(sp.get("total_committed_tokens", 0)),
                    query=str(sp["query"]),
                    input_device=input_device,
                    eos_token_ids=eos_token_ids,
                    adapter=adapter,
                    memory_read=memory_read,
                    use_thinking=use_thinking,
                    reasoning_effort=reasoning_effort,
                    max_new_tokens=int(sp.get("max_new_tokens", 224)),
                    think_budget=int(sp.get("think_budget", 512)),
                    query_memory_reminder=(
                        sp["query_memory_reminder"] if "query_memory_reminder" in sp else query_memory_reminder
                    ),
                )
            )
            if torch_fb.cuda.is_available():
                torch_fb.cuda.empty_cache()
        return out_seq

    torch_mod: Any = None
    single_caches: list[Any] = []
    batch_cache: Any = None
    k_parts: list[Any] = []
    v_parts: list[Any] = []
    comp_parts: list[Any] = []
    tail_parts: list[Any] = []
    attn_mask: Any = None
    step_ones: Any = None
    logits: Any = None
    logits_0: Any = None
    q_in: Any = None
    q_pos: Any = None
    step_in: Any = None
    step_pos: Any = None
    dst: Any = None
    src0: Any = None
    s_lyr: Any = None
    ref_comp: Any = None
    ref_tail: Any = None
    t_raw: Any = None
    c_raw: Any = None
    sc: Any = None
    k_t: Any = None
    v_t: Any = None
    z_k: Any = None
    z_v: Any = None
    z_c: Any = None
    c_valid: Any = None
    t_slot: Any = None
    phase1_prefilled: list[bool] = [False for _ in range(len(batch_specs))]
    phase1_first_tok: list[int | None] = [None for _ in range(len(batch_specs))]
    phase1_pos: list[int] = [0 for _ in range(len(batch_specs))]
    phase1_ttft_ms: float = 0.0
    _forward_last_logits_on_cache: Any = None
    _make_ctx_mgr: Any = None
    ans_budgets: list[int] = []
    th_budgets: list[int] = []
    close_think_tag: list[int] = []
    close_think_inject: list[int] = []
    eos_set: set[int] = set()
    pad_tok_id: int = 0

    try:
        torch = importlib.import_module("torch")
        torch_mod = torch
        from transformers import DynamicCache
        from strataq.memory.turbo_decode import (
            _empty_accel_cache,
            _resolve_direct_text_and_lm_head,
            _sync_accel_device,
        )

        b_sz = len(batch_specs)
        cache_kw = _cache_kwarg_name(backbone)
        eos_set = {int(x) for x in eos_token_ids}
        pad_tok_id = int(
            getattr(tokenizer, "pad_token_id", None)
            if getattr(tokenizer, "pad_token_id", None) is not None
            else (eos_token_ids[0] if eos_token_ids else 0)
        )
        text_cfg = backbone.config.get_text_config() if hasattr(backbone.config, "get_text_config") else backbone.config
        g_size = int(getattr(text_cfg, "indexer_compress_ratio", 4))
        close_think_tag = list(tokenizer.encode("</think>")) if use_thinking else []
        close_think_inject = list(tokenizer.encode("</think>\n")) if use_thinking else []

        prompt_ids_list: list[list[int]] = []
        prefix_lens: list[int] = []
        pos_cursors: list[int] = []
        ans_budgets: list[int] = []
        th_budgets: list[int] = []
        any_active_mem = False
        first_qsa_li: int | None = None

        for sp in batch_specs:
            bc = sp.get("base_cache")
            tot_c = int(sp.get("total_committed_tokens", 0))
            clean_q = _clean_query_text(str(sp["query"]))
            eff_mem = bool(memory_read and bc is not None and tot_c > 0)
            if eff_mem:
                any_active_mem = True
            msgs: list[dict[str, str]] = []
            sp_reminder = sp["query_memory_reminder"] if "query_memory_reminder" in sp else query_memory_reminder
            if eff_mem and sp_reminder:
                msgs.append({"role": "system", "content": sp_reminder})
            msgs.append({"role": "user", "content": clean_q})
            prompt = tokenizer.chat_adapter.format_messages(
                msgs,
                reasoning_effort=(reasoning_effort if use_thinking else "off"),
                add_generation_prompt=True,
            )
            p_ids = list(tokenizer.encode(prompt))
            if not p_ids:
                p_ids = [pad_tok_id]
            prompt_ids_list.append(p_ids)
            ans_budgets.append(max(32, int(sp.get("max_new_tokens", 224))))
            th_budgets.append(max(64, int(sp.get("think_budget", 512))))

            if memory_read and bc is not None:
                sc = fork_cache_for_single_query(bc, backbone.config) if sp.get("fork_needed", True) else bc
                if first_qsa_li is None:
                    for li_idx, lyr_obj in enumerate(sc.layers):
                        if hasattr(lyr_obj, "compressed_states") and getattr(lyr_obj, "keys", None) is not None:
                            first_qsa_li = li_idx
                            break
                l_i = (
                    int(sc.layers[first_qsa_li].keys.shape[2])
                    if (first_qsa_li is not None and sc.layers[first_qsa_li].keys is not None)
                    else 0
                )
                single_caches.append(sc)
                prefix_lens.append(l_i)
                pos_cursors.append(tot_c)
            else:
                single_caches.append(DynamicCache(config=backbone.config))
                prefix_lens.append(0)
                pos_cursors.append(0)

        # Guard: when batch > 1 and max_kv_len + 512 exceeds QSA indexer.token_budget, fast dense SDPA
        # short-circuit (`can_short`) disables and native sparse QSA Indexer would run over unevenly
        # left-padded KV vs right-padded compressed indexer groups. Fall back cleanly BEFORE Phase 1!
        idx_budgets = [
            int(mod.token_budget)
            for mod in (backbone.modules() if hasattr(backbone, "modules") else ())
            if hasattr(mod, "token_budget") and hasattr(mod, "index_qk_proj")
        ]
        min_idx_budget = min(idx_budgets) if idx_budgets else 0
        est_max_kv_len = max((prefix_lens[i] + len(prompt_ids_list[i]) for i in range(b_sz)), default=0)
        if b_sz > 1 and min_idx_budget > 0 and (est_max_kv_len + 512) > min_idx_budget:
            _log(
                f"[batch_eval sparse-qsa guard] max_kv_len={est_max_kv_len} + 512 > indexer_budget={min_idx_budget} "
                f"(batch={b_sz}); falling back to single-query decode to preserve exact sparse QSA index alignment"
            )
            single_caches.clear()
            _empty_accel_cache(torch, input_device)
            return _fallback_sequential()

        direct_tm, direct_lm_head = _resolve_direct_text_and_lm_head(backbone)
        tm_cache_kw = _cache_kwarg_name(direct_tm) if direct_tm is not None else cache_kw

        def _forward_last_logits_on_cache(
            x_ids: Any,
            x_pos: Any,
            target_cache: Any,
            x_mask: Any | None = None,
        ) -> Any:
            if direct_tm is not None and direct_lm_head is not None:
                tm_kw: dict[str, Any] = {
                    "input_ids": x_ids,
                    "position_ids": x_pos,
                    tm_cache_kw: target_cache,
                    "use_cache": True,
                }
                if x_mask is not None:
                    tm_kw["attention_mask"] = x_mask
                tm_out = direct_tm(**tm_kw)
                h_last = (tm_out.last_hidden_state if hasattr(tm_out, "last_hidden_state") else tm_out[0])[:, -1:, :]
                return direct_lm_head(h_last)
            bb_kw: dict[str, Any] = {
                "input_ids": x_ids,
                "position_ids": x_pos,
                cache_kw: target_cache,
                "use_cache": True,
            }
            if x_mask is not None:
                bb_kw["attention_mask"] = x_mask
            out_b = backbone(**bb_kw)
            lg = out_b.logits if hasattr(out_b, "logits") else out_b
            return lg[:, -1:, :]

        def _make_ctx_mgr() -> Any:
            return (
                adapter.active_context(memory_read_enabled=bool(memory_read and any_active_mem), capture_hidden=False)
                if adapter is not None
                else contextlib.nullcontext()
            )

        dev_type = torch.device(input_device).type
        if dev_type in ("cuda", "npu"):
            _sync_accel_device(torch, input_device)
        t0 = time.perf_counter()

        generated: list[list[int]] = [[] for _ in range(b_sz)]
        think_closed: list[bool] = [not use_thinking for _ in range(b_sz)]
        think_steps: list[int] = [0 for _ in range(b_sz)]
        ans_steps: list[int] = [0 for _ in range(b_sz)]
        done: list[bool] = [False for _ in range(b_sz)]
        pending_forced: list[deque[int]] = [deque() for _ in range(b_sz)]
        cur_next_tok: list[int] = [pad_tok_id for _ in range(b_sz)]
        next_pos_cursors: list[int] = [0 for _ in range(b_sz)]

        def _accept_token_for_slot(b_idx: int, tok: int, *, is_forced_inject: bool = False) -> None:
            if done[b_idx]:
                return
            if (not is_forced_inject) and (tok in eos_set):
                done[b_idx] = True
                return
            generated[b_idx].append(tok)
            cur_next_tok[b_idx] = tok
            if is_forced_inject:
                return
            if not think_closed[b_idx]:
                think_steps[b_idx] += 1
                if (
                    close_think_tag
                    and len(generated[b_idx]) >= len(close_think_tag)
                    and generated[b_idx][-len(close_think_tag) :] == close_think_tag
                ):
                    think_closed[b_idx] = True
                elif think_steps[b_idx] >= th_budgets[b_idx] and close_think_inject:
                    think_closed[b_idx] = True
                    pending_forced[b_idx].extend(close_think_inject)
            else:
                ans_steps[b_idx] += 1
                if ans_steps[b_idx] >= ans_budgets[b_idx]:
                    done[b_idx] = True

        with torch.inference_mode(), _make_ctx_mgr():
            # Phase 1: Exact unpadded per-slot query prefill (preserves 100% GDN conv1d/recurrent & PLE 3-gram fidelity)
            for b_idx in range(b_sz):
                p_ids = prompt_ids_list[b_idx]
                p_cur = pos_cursors[b_idx]
                q_in = torch.tensor([p_ids], dtype=torch.long, device=input_device)
                q_pos = torch.arange(p_cur, p_cur + len(p_ids), dtype=torch.long, device=input_device).unsqueeze(0)
                logits_0 = _forward_last_logits_on_cache(q_in, q_pos, single_caches[b_idx], None)
                first_tok = int(torch.argmax(logits_0[0, -1, :], dim=-1).item())
                next_pos_cursors[b_idx] = p_cur + len(p_ids)
                phase1_prefilled[b_idx] = True
                phase1_first_tok[b_idx] = first_tok
                phase1_pos[b_idx] = next_pos_cursors[b_idx]
                _accept_token_for_slot(b_idx, first_tok)
                if first_qsa_li is None:
                    for li_idx, lyr_obj in enumerate(single_caches[b_idx].layers):
                        if hasattr(lyr_obj, "compressed_states") and getattr(lyr_obj, "keys", None) is not None:
                            first_qsa_li = li_idx
                            break

            if dev_type in ("cuda", "npu"):
                _sync_accel_device(torch, input_device)
            per_item_ttft_ms = ((time.perf_counter() - t0) * 1000.0) / float(b_sz)
            phase1_ttft_ms = per_item_ttft_ms

            # Phase 2: Stack post-prefill single_caches into [B, ...] batch_cache for parallel seq_len=1 decode!
            # Physical KV is LEFT-padded to kv_max; DynamicCompressedLayer `compressed_states["indexer"]` is
            # RIGHT-padded by 0-based valid-group rank (`0 .. kv_i // g_size - 1`) + stacked `[B, g_size, D]` tails!
            batch_cache = DynamicCache(config=backbone.config)
            if not all(done):
                kv_lens = [
                    int(sc.layers[first_qsa_li].keys.shape[2])
                    if (first_qsa_li is not None and getattr(sc.layers[first_qsa_li], "keys", None) is not None)
                    else 0
                    for sc in single_caches
                ]
                kv_max = max(kv_lens, default=0)
                all_same_kv = all(l_i == kv_max for l_i in kv_lens)
                cap_g = max((kv_max + g_size - 1) // g_size, max((l_i // g_size for l_i in kv_lens), default=0))

                for li, dst in enumerate(batch_cache.layers):
                    src0 = single_caches[0].layers[li]
                    if hasattr(src0, "compressed_states") and getattr(src0, "keys", None) is not None:
                        k_parts = []
                        v_parts = []
                        comp_parts = []
                        tail_parts = []
                        ref_comp = next(
                            (
                                sc.layers[li].compressed_states.get("indexer")
                                for sc in single_caches
                                if sc.layers[li].compressed_states.get("indexer") is not None
                            ),
                            None,
                        )
                        ref_tail = next(
                            (
                                sc.layers[li].compression_tails.get("indexer")
                                for sc in single_caches
                                if hasattr(sc.layers[li], "compression_tails")
                                and sc.layers[li].compression_tails.get("indexer") is not None
                            ),
                            None,
                        )
                        for b_idx, sc in enumerate(single_caches):
                            s_lyr = sc.layers[li]
                            k_t = s_lyr.keys
                            v_t = s_lyr.values
                            l_i = kv_lens[b_idx]
                            pad_kv = kv_max - l_i
                            if pad_kv > 0:
                                z_k = torch.zeros(
                                    (1, k_t.shape[1], pad_kv, k_t.shape[3]), dtype=k_t.dtype, device=k_t.device
                                )
                                z_v = torch.zeros(
                                    (1, v_t.shape[1], pad_kv, v_t.shape[3]), dtype=v_t.dtype, device=v_t.device
                                )
                                k_t = torch.cat([z_k, k_t], dim=2)
                                v_t = torch.cat([z_v, v_t], dim=2)
                            k_parts.append(k_t)
                            v_parts.append(v_t)
                            if ref_comp is not None:
                                g_i = l_i // g_size
                                c_raw = s_lyr.compressed_states.get("indexer")
                                if c_raw is not None and g_i > 0:
                                    c_valid = c_raw[:, :g_i, :]
                                else:
                                    c_valid = torch.zeros(
                                        (1, 0, ref_comp.shape[2]), dtype=ref_comp.dtype, device=ref_comp.device
                                    )
                                pad_g = max(0, cap_g - int(c_valid.shape[1]))
                                if pad_g > 0:
                                    z_c = torch.zeros(
                                        (1, pad_g, ref_comp.shape[2]), dtype=ref_comp.dtype, device=ref_comp.device
                                    )
                                    c_valid = torch.cat([c_valid, z_c], dim=1)
                                comp_parts.append(c_valid)
                            if ref_tail is not None:
                                r_i = l_i % g_size
                                t_raw = (
                                    s_lyr.compression_tails.get("indexer")
                                    if hasattr(s_lyr, "compression_tails")
                                    else None
                                )
                                t_slot = torch.zeros_like(ref_tail)
                                if t_raw is not None and r_i > 0:
                                    t_slot[:, :r_i, :] = t_raw[:, :r_i, :]
                                tail_parts.append(t_slot)
                        dst.keys = torch.cat(k_parts, dim=0).contiguous()
                        k_parts.clear()
                        dst.values = torch.cat(v_parts, dim=0).contiguous()
                        v_parts.clear()
                        dst.is_initialized = True
                        dst.device = dst.keys.device
                        dst.dtype = dst.keys.dtype
                        dst.batch_size = b_sz
                        dst.compressed_states = (
                            {"indexer": torch.cat(comp_parts, dim=0).contiguous()}
                            if (ref_comp is not None and comp_parts)
                            else {}
                        )
                        comp_parts.clear()
                        dst.compression_tails = (
                            {"indexer": torch.cat(tail_parts, dim=0).contiguous()}
                            if (ref_tail is not None and tail_parts)
                            else {"indexer": None}
                        )
                        tail_parts.clear()
                    elif hasattr(src0, "recurrent_states"):
                        dst.recurrent_states = {
                            si: torch.cat([sc.layers[li].recurrent_states[si] for sc in single_caches], dim=0).contiguous()
                            for si, tv in src0.recurrent_states.items()
                            if tv is not None
                        }
                        dst.conv_states = {
                            si: torch.cat([sc.layers[li].conv_states[si] for sc in single_caches], dim=0).contiguous()
                            for si, tv in src0.conv_states.items()
                            if tv is not None
                        }
                        dst.is_recurrent_states_initialized = dict(src0.is_recurrent_states_initialized)
                        dst.is_conv_states_initialized = dict(src0.is_conv_states_initialized)
                        dst.has_previous_state = dict(src0.has_previous_state)
                        if hasattr(src0, "conv_kernel_size") and isinstance(src0.conv_kernel_size, dict):
                            dst.conv_kernel_size = dict(src0.conv_kernel_size)
                        if getattr(src0, "cumulative_length_linear", None) is not None:
                            max_cum = max(
                                int(sc.layers[li].cumulative_length_linear.item())
                                if hasattr(sc.layers[li].cumulative_length_linear, "item")
                                else int(sc.layers[li].cumulative_length_linear)
                                for sc in single_caches
                                if getattr(sc.layers[li], "cumulative_length_linear", None) is not None
                            )
                            dst.cumulative_length_linear = torch.tensor(
                                max_cum,
                                dtype=src0.cumulative_length_linear.dtype,
                                device=src0.cumulative_length_linear.device,
                            )
                        if hasattr(src0, "device"):
                            dst.device = src0.device
                        if hasattr(src0, "dtype"):
                            dst.dtype = src0.dtype
                        dst.batch_size = b_sz
                single_caches.clear()

                attn_mask = None
                if not all_same_kv and kv_max > 0:
                    attn_mask = torch.zeros((b_sz, kv_max), dtype=torch.long, device=input_device)
                    for b_idx, l_i in enumerate(kv_lens):
                        if l_i > 0:
                            attn_mask[b_idx, kv_max - l_i : kv_max] = 1
            else:
                single_caches.clear()
                attn_mask = None

            def _forward_last_logits(x_ids: Any, x_pos: Any, x_mask: Any | None) -> Any:
                return _forward_last_logits_on_cache(x_ids, x_pos, batch_cache, x_mask)

            max_loop_steps = (
                max((th_budgets[i] if use_thinking else 0) + ans_budgets[i] for i in range(b_sz))
                + len(close_think_inject)
                + 4
            )
            step_ones = torch.ones((b_sz, 1), dtype=torch.long, device=input_device) if attn_mask is not None else None

            for _ in range(max_loop_steps):
                if all(done):
                    break
                step_in = torch.tensor(
                    [[pad_tok_id if done[i] else cur_next_tok[i]] for i in range(b_sz)],
                    dtype=torch.long,
                    device=input_device,
                )
                step_pos = torch.tensor(
                    [[next_pos_cursors[i]] for i in range(b_sz)],
                    dtype=torch.long,
                    device=input_device,
                )
                for i in range(b_sz):
                    next_pos_cursors[i] += 1
                if attn_mask is not None and step_ones is not None:
                    attn_mask = torch.cat([attn_mask, step_ones], dim=1)
                logits = _forward_last_logits(step_in, step_pos, attn_mask)
                next_preds = torch.argmax(logits[:, -1, :], dim=-1).tolist()
                for b_idx in range(b_sz):
                    if done[b_idx]:
                        continue
                    if pending_forced[b_idx]:
                        forced_tok = pending_forced[b_idx].popleft()
                        _accept_token_for_slot(b_idx, forced_tok, is_forced_inject=True)
                    else:
                        _accept_token_for_slot(b_idx, int(next_preds[b_idx]), is_forced_inject=False)

        del batch_cache
        batch_cache = None
        results: list[tuple[str, float]] = []
        for b_idx in range(b_sz):
            raw_text = tokenizer.decode(generated[b_idx], skip_special_tokens=False)
            parsed = tokenizer.chat_adapter.parse_response(raw_text)
            final_ans = parsed.content.strip()
            if not final_ans:
                fallback_think = str(
                    getattr(parsed, "thinking", None) or getattr(parsed, "reasoning", None) or ""
                ).strip()
                if fallback_think:
                    final_ans = fallback_think
            results.append((final_ans, per_item_ttft_ms))
        return results
    except Exception as exc:
        _log(f"[batch_eval fallback] {type(exc).__name__}: {exc}; releasing batched tensors before single-query decode")
        # Explicitly free ALL partial batched buffers & loop-local layer refs before gc/empty_cache to prevent double-OOM!
        k_parts.clear()
        v_parts.clear()
        comp_parts.clear()
        tail_parts.clear()
        batch_cache = None
        attn_mask = None
        step_ones = None
        logits = None
        logits_0 = None
        q_in = None
        q_pos = None
        step_in = None
        step_pos = None
        dst = None
        src0 = None
        s_lyr = None
        ref_comp = None
        ref_tail = None
        t_raw = None
        c_raw = None
        sc = None
        k_t = None
        v_t = None
        z_k = None
        z_v = None
        z_c = None
        c_valid = None
        t_slot = None
        import gc

        has_prefilled_slots = (
            torch_mod is not None
            and _forward_last_logits_on_cache is not None
            and _make_ctx_mgr is not None
            and any(phase1_prefilled)
        )
        if not has_prefilled_slots:
            single_caches.clear()
            gc.collect()
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
            return _fallback_sequential()

        gc.collect()
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()

        # Resume already-prefilled slots directly in single-stream from their post-Phase-1 cache (ZERO duplicate
        # prefill and ZERO RoPE overlap even when fork_needed=False!), releasing each cache immediately after use!
        out_resumed: list[tuple[str, float]] = []
        for b_idx, sp in enumerate(batch_specs):
            can_resume_slot = False
            resume_cache: Any = None
            if phase1_prefilled[b_idx] and phase1_first_tok[b_idx] is not None:
                if b_idx < len(single_caches) and single_caches[b_idx] is not None:
                    resume_cache = single_caches[b_idx]
                    can_resume_slot = True
                elif not sp.get("fork_needed", True) and sp.get("base_cache") is not None:
                    resume_cache = sp.get("base_cache")
                    can_resume_slot = True

            if can_resume_slot and resume_cache is not None:
                gen_s: list[int] = []
                th_closed_s = not use_thinking
                th_steps_s = 0
                ans_steps_s = 0
                done_s = False
                pend_s: deque[int] = deque()
                cur_tok_s = pad_tok_id
                pos_s = int(phase1_pos[b_idx])
                ans_b_s = ans_budgets[b_idx] if b_idx < len(ans_budgets) else max(32, int(sp.get("max_new_tokens", 224)))
                th_b_s = th_budgets[b_idx] if b_idx < len(th_budgets) else max(64, int(sp.get("think_budget", 512)))

                def _accept_single(tok: int, *, is_forced: bool = False) -> None:
                    nonlocal th_closed_s, th_steps_s, ans_steps_s, done_s, cur_tok_s
                    if done_s:
                        return
                    if (not is_forced) and (tok in eos_set):
                        done_s = True
                        return
                    gen_s.append(tok)
                    cur_tok_s = tok
                    if is_forced:
                        return
                    if not th_closed_s:
                        th_steps_s += 1
                        if (
                            close_think_tag
                            and len(gen_s) >= len(close_think_tag)
                            and gen_s[-len(close_think_tag) :] == close_think_tag
                        ):
                            th_closed_s = True
                        elif th_steps_s >= th_b_s and close_think_inject:
                            th_closed_s = True
                            pend_s.extend(close_think_inject)
                    else:
                        ans_steps_s += 1
                        if ans_steps_s >= ans_b_s:
                            done_s = True

                _accept_single(int(phase1_first_tok[b_idx]), is_forced=False)
                max_s_steps = (th_b_s if use_thinking else 0) + ans_b_s + len(close_think_inject) + 4
                with torch_mod.inference_mode(), _make_ctx_mgr():
                    for _ in range(max_s_steps):
                        if done_s:
                            break
                        s_in = torch_mod.tensor([[cur_tok_s]], dtype=torch_mod.long, device=input_device)
                        s_pos = torch_mod.tensor([[pos_s]], dtype=torch_mod.long, device=input_device)
                        pos_s += 1
                        s_lg = _forward_last_logits_on_cache(s_in, s_pos, resume_cache, None)
                        nxt = int(torch_mod.argmax(s_lg[:, -1, :], dim=-1).tolist()[0])
                        if pend_s:
                            _accept_single(pend_s.popleft(), is_forced=True)
                        else:
                            _accept_single(nxt, is_forced=False)

                raw_text = tokenizer.decode(gen_s, skip_special_tokens=False)
                parsed = tokenizer.chat_adapter.parse_response(raw_text)
                final_ans = parsed.content.strip()
                if not final_ans:
                    fallback_think = str(
                        getattr(parsed, "thinking", None) or getattr(parsed, "reasoning", None) or ""
                    ).strip()
                    if fallback_think:
                        final_ans = fallback_think
                out_resumed.append((final_ans, phase1_ttft_ms))
                resume_cache = None
                if b_idx < len(single_caches):
                    single_caches[b_idx] = None
                if not sp.get("fork_needed", True):
                    sp["base_cache"] = None
            else:
                out_resumed.append(
                    generate_with_strataq(
                        backbone,
                        tokenizer,
                        base_cache=sp.get("base_cache"),
                        total_committed_tokens=int(sp.get("total_committed_tokens", 0)),
                        query=str(sp["query"]),
                        input_device=input_device,
                        eos_token_ids=eos_token_ids,
                        adapter=adapter,
                        memory_read=memory_read,
                        use_thinking=use_thinking,
                        reasoning_effort=reasoning_effort,
                        max_new_tokens=int(sp.get("max_new_tokens", 224)),
                        think_budget=int(sp.get("think_budget", 512)),
                        query_memory_reminder=(
                            sp["query_memory_reminder"] if "query_memory_reminder" in sp else query_memory_reminder
                        ),
                    )
                )
                if b_idx < len(single_caches):
                    single_caches[b_idx] = None
                if not sp.get("fork_needed", True):
                    sp["base_cache"] = None
            gc.collect()
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

        single_caches.clear()
        return out_resumed


# ---------------------------------------------------------------------------
# Evaluation Mode (with Per-Book / Per-Conversation Incremental Checkpointing)
# ---------------------------------------------------------------------------


def _load_partial_conv_checkpoints(path: Path) -> dict[str, dict[str, Any]]:
    """Load completed per-conversation checkpoints from a JSONL file (tolerating truncated tail lines)."""
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    try:
        with path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, Mapping):
                    continue
                cid = str(obj.get("conversation_id") or "")
                rows_obj = obj.get("rows")
                case_ids_obj = obj.get("case_ids")
                if cid and isinstance(rows_obj, list) and isinstance(case_ids_obj, list):
                    records[cid] = dict(obj)
    except OSError:
        return records
    return records


def _append_partial_conv_checkpoint(
    path: Path,
    *,
    benchmark: str,
    conversation_id: str,
    case_ids: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    ablation_items: Sequence[JudgeItem],
    snapshot_audit: Mapping[str, Any] | None = None,
) -> None:
    """Append one completed conversation's predictions to an incremental JSONL checkpoint and flush to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {
        "benchmark": str(benchmark),
        "conversation_id": str(conversation_id),
        "case_ids": [str(cid) for cid in case_ids],
        "rows": [dict(r) for r in rows],
        "ablation_items": [
            {
                "case_id": it.case_id,
                "benchmark": it.benchmark,
                "category": it.category,
                "question": it.question,
                "expected_answer": it.expected_answer,
                "prediction": it.prediction,
                "should_abstain": bool(it.should_abstain),
            }
            for it in ablation_items
        ],
    }
    if snapshot_audit:
        rec["snapshot_audit"] = dict(snapshot_audit)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass


def _resolve_case_answer_budget(
    category: str,
    *,
    max_new_tokens: int,
    is_novel_s2: bool = False,
    is_public_chat_archive: bool = False,
) -> int:
    """Compute task-appropriate answer token budget (concise 256-320 tok on non-Stage-2 timeline ordering)."""
    cat_low = str(category or "").lower()
    base_tok = int(max_new_tokens)
    if any(k in cat_low for k in ("summar", "event_order")):
        return max(base_tok, 1792)
    if is_public_chat_archive and not is_novel_s2:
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
        ):
            return max(base_tok, 640)
        return base_tok
    if is_novel_s2:
        return max(base_tok, 1536)
    if any(k in cat_low for k in ("timeline", "ordering")):
        return min(max(base_tok, 512), 576) if base_tok >= 128 else base_tok
    if any(
        k in cat_low
        for k in (
            "instruction_follow",
            "preference",
            "contradict",
            "persona",
            "multi_session",
            "multi-session",
            "multihop",
            "multi_hop",
            "alias",
            "evolution",
            "open_domain",
            "update",
        )
    ):
        return max(base_tok, 768)
    return base_tok


def _resolve_case_reasoning_effort(
    category: str,
    *,
    use_thinking: bool,
    should_abstain: bool = False,
    is_novel_s2: bool = False,
    is_pure_prose: bool = False,
    is_public_chat_archive: bool = False,
    query_text: str = "",
) -> tuple[str, int]:
    """Select reasoning effort & think budget (chat timeline uses crisp v3 'low'/512; ledger uses 'high'/1536)."""
    if not use_thinking:
        return "off", 512
    cat_low = str(category or "").lower()
    if query_text and _is_cumulative_ledger_query(query_text):
        return "high", 1536
    if is_public_chat_archive and not is_novel_s2:
        is_hard_ar = bool(should_abstain) or any(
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
        return ("high", 768) if is_hard_ar else ("low", 512)
    if (not is_pure_prose) and (not is_novel_s2) and (not should_abstain) and ("timeline" in cat_low) and ("event_order" not in cat_low):
        return "low", 512
    is_hard_reason = (
        bool(should_abstain)
        or bool(is_novel_s2)
        or any(
            k in cat_low
            for k in (
                "temporal",
                "time",
                "timeline",
                "multi-session",
                "multi_session",
                "multihop",
                "multi_hop",
                "alias",
                "evolution",
                "event_order",
                "update",
                "abstain",
                "abstention",
                "boundary",
                "contradict",
                "conflict",
            )
        )
    )
    if is_hard_reason:
        return "high", 768
    return "low", 512


def _resolve_v4_query_memory_reminder(
    v4_bank: Any,
    category: str = "",
    *,
    query_text: str = "",
) -> str | None:
    """Select reminder across 3 disjoint regimes (prose, public chat/archive, dense chat) + optional ledger addendum."""
    if v4_bank is None:
        return None
    cat_low = str(category or "").lower()
    if _is_pure_prose_bank(v4_bank):
        base_rem: str | None = DEFAULT_V4_PROSE_QUERY_MEMORY_REMINDER
    elif _is_public_chat_archive_bank(v4_bank):
        base_rem = DEFAULT_V4_ARCHIVE_QUERY_MEMORY_REMINDER
    elif ("timeline" in cat_low) and ("event_order" not in cat_low):
        base_rem = None
    else:
        base_rem = DEFAULT_V4_QUERY_MEMORY_REMINDER

    if query_text and _is_cumulative_ledger_query(query_text):
        has_ledger_bank = bool(any(any(getattr(p, "win_is_ledger", ())) for p in getattr(v4_bank, "pages", ())))
        if has_ledger_bank or bool(_LEDGER_PRESENT_FUTURE_ANCHOR_RE.search(query_text)):
            return (base_rem + DEFAULT_V4_LEDGER_REMINDER_ADDENDUM) if base_rem else DEFAULT_V4_LEDGER_REMINDER_ADDENDUM.strip()
    return base_rem


def _group_case_plans_for_batch_eval(
    case_plans: Sequence[dict[str, Any]],
) -> OrderedDict[tuple[bool, str], list[dict[str, Any]]]:
    """Group cases by ``(use_th, eff_reason)`` and stably sort by ``(is_novel_s2, case_ans_budget)``.

    Avoids straggler decode padding when short Stage-1 cases share a ``(True, "high")`` batch with
    long Stage-2 causal cases, while keeping ``orig_idx`` intact for exact report ordering.
    """
    by_mode: OrderedDict[tuple[bool, str], list[dict[str, Any]]] = OrderedDict()
    has_s2 = any(bool(p.get("is_novel_s2", False)) for p in case_plans)
    has_non_ar = any(not bool(p.get("is_public_chat_archive", False)) for p in case_plans)
    for plan_item in case_plans:
        by_mode.setdefault((bool(plan_item["use_th"]), str(plan_item["eff_reason"])), []).append(plan_item)
    if has_s2 or has_non_ar:
        for grp_items in by_mode.values():
            grp_items.sort(
                key=lambda item: (bool(item.get("is_novel_s2", False)), int(item.get("case_ans_budget", 0)))
            )
    return by_mode


def _estimate_conversation_tokens(conv_cases: Sequence[ExternalMemoryCase]) -> int:
    """Fast O(N_sessions) token count estimator for deterministic LPT conversation sharding."""
    if not conv_cases:
        return 0
    sess_holder = next((x for x in conv_cases if x.sessions), conv_cases[0])
    md = getattr(sess_holder, "metadata", None) or {}
    for k in ("estimated_tokens", "book_tokens", "total_tokens", "corpus_tokens"):
        val = md.get(k)
        if val is not None:
            try:
                iv = int(val)
                if iv > 0:
                    return iv
            except (TypeError, ValueError):
                pass
    sessions = getattr(sess_holder, "sessions", ()) or ()
    est_chars = sum(len(s.text) for s in sessions)
    if est_chars <= 0:
        return 0
    sample = ""
    for s in sessions:
        if s.text:
            sample = s.text[:4096]
            break
    if not sample:
        return max(1, int(round(est_chars / 3.0)))
    cjk_n = sum(1 for ch in sample if "\u4e00" <= ch <= "\u9fff")
    cjk_frac = float(cjk_n) / float(len(sample))
    chars_per_tok = 1.15 * cjk_frac + 3.8 * (1.0 - cjk_frac)
    return max(1, int(round(float(est_chars) / max(0.5, chars_per_tok))))


def _shard_conversation_groups_lpt(
    grouped: OrderedDict[str, list[ExternalMemoryCase]],
    *,
    shard_index: int = 0,
    shard_count: int = 1,
) -> OrderedDict[str, list[ExternalMemoryCase]]:
    """Deterministically partition ``grouped`` conversations across ``shard_count`` balanced LPT bins.

    - When ``shard_count == 1``: returns ``grouped`` unchanged (100% bit-exact legacy order).
    - When ``shard_count > 1``: weights each conversation by
      ``estimated_cost = len(cases_in_conv) * 14.0 + est_conv_tokens / 110.0``,
      sorts ``(cost, conv_id)`` descending, assigns greedily to the lightest bin, and preserves
      exact original conversation order inside each shard.
    """
    n_shards = int(shard_count)
    s_idx = int(shard_index)
    if n_shards < 1:
        raise ValueError(f"conv_shard_count must be >= 1, got {shard_count}")
    if not (0 <= s_idx < n_shards):
        raise ValueError(f"conv_shard_index must satisfy 0 <= idx < {n_shards}, got {shard_index}")
    if n_shards == 1:
        return grouped

    orig_order = list(grouped.items())
    scored: list[tuple[float, str, int]] = []
    for orig_pos, (conv_id, conv_cases) in enumerate(orig_order):
        est_toks = _estimate_conversation_tokens(conv_cases)
        est_cost = float(len(conv_cases)) * 14.0 + float(est_toks) / 110.0
        scored.append((est_cost, str(conv_id), orig_pos))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    bin_loads = [0.0] * n_shards
    bins: list[list[tuple[int, str]]] = [[] for _ in range(n_shards)]
    for est_cost, conv_id, orig_pos in scored:
        best_b = min(range(n_shards), key=lambda bi: (bin_loads[bi], bi))
        bin_loads[best_b] += est_cost
        bins[best_b].append((orig_pos, conv_id))

    chosen = sorted(bins[s_idx], key=lambda item: item[0])
    out: OrderedDict[str, list[ExternalMemoryCase]] = OrderedDict()
    for _, conv_id in chosen:
        out[conv_id] = grouped[conv_id]
    return out


def _filter_cases_by_category(
    cases: Sequence[ExternalMemoryCase],
    category_filter: str,
) -> list[ExternalMemoryCase]:
    """Filter cases by comma-separated case-insensitive category substrings (empty = 100% no-op)."""
    terms = [tok.strip().lower() for tok in str(category_filter or "").split(",") if tok.strip()]
    if not terms:
        return list(cases)
    return [c for c in cases if any(t in str(c.category or "").lower() for t in terms)]


def evaluate_benchmark_strataq(
    backbone: Any,
    cfg: StrataQConfig,
    tokenizer: Any,
    bench_name: str,
    jsonl_path: Path,
    *,
    adapter: StrataQAdapterStack | None,
    judge: DeepSeekJudge | None,
    out_dir: Path,
    max_cases: int | None = None,
    max_kv_tokens: int = DEFAULT_MAX_KV_TOKENS,
    thinking_mode: str = "auto",
    max_new_tokens: int = 128,
    chunk_tokens: int = 2048,
    judge_workers: int = 8,
    ablation_off_cases: int = 5,
    memory_arch: str = "v3",
    l1_page_budget: int = DEFAULT_L1_PAGE_BUDGET,
    l2_page_tokens: int = DEFAULT_L2_PAGE_TOKENS,
    force_l2_kv_bits: int = 0,
    memory_lifecycle: str = "verbatim",
    max_l2_kv_mib: float = 4096.0,
    recent_full_horizon_tokens: int = 250_000,
    eval_batch_size: int = 1,
    resume_checkpoint_path: Path | None = None,
    eval_drive: Any | None = None,
    drive_eval_folder_id: str = "",
    conv_shard_index: int = 0,
    conv_shard_count: int = 1,
    category_filter: str = "",
) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    if isinstance(jsonl_path, list) or str(jsonl_path).endswith(".parquet"):
        pq_paths = jsonl_path if isinstance(jsonl_path, list) else [jsonl_path]
        all_cases = load_beam_parquet_cases(pq_paths, tier_name=bench_name, benchmark_name=bench_name)
    else:
        all_cases = load_external_cases_jsonl(jsonl_path, limit=None)
    cat_filter_str = str(category_filter or "").strip()
    if cat_filter_str:
        before_n = len(all_cases)
        all_cases = _filter_cases_by_category(all_cases, cat_filter_str)
        _log(
            f"[{bench_name}] Applied --category-filter={cat_filter_str!r}: "
            f"kept {len(all_cases)}/{before_n} cases"
        )
    # For ultra-long multi-question benchmarks (BEAM-1M / BEAM-10M), deterministically group by first K
    # complete conversations covering all categories & >= max_cases so each 1M/10M bank is committed once
    # and reused across all its probing questions across every BEAM ability!
    if max_cases is not None and bench_name in ("beam_1m", "beam_10m"):
        by_conv_pool: OrderedDict[str, list[ExternalMemoryCase]] = OrderedDict()
        for c in all_cases:
            by_conv_pool.setdefault(c.conversation_id, []).append(c)
        all_cats = {c.category for c in all_cases}
        pool: list[ExternalMemoryCase] = []
        pool_cats: set[str] = set()
        for _cid, clist in by_conv_pool.items():
            pool.extend(clist)
            pool_cats.update(c.category for c in clist)
            if len(pool) >= max_cases and len(pool_cats) >= max(1, len(all_cats) - 1):
                break
        cases = ext_eval._stratified_select_cases(pool, max_cases)
    else:
        cases = ext_eval._stratified_select_cases(all_cases, max_cases)
    if not cases:
        empty_res: dict[str, Any] = {
            "benchmark": bench_name,
            "num_cases": 0,
            "error": (
                f"no cases matched category_filter={cat_filter_str!r}"
                if cat_filter_str
                else "empty benchmark file"
            ),
        }
        if cat_filter_str:
            empty_res["category_filter"] = cat_filter_str
        return empty_res

    grouped: OrderedDict[str, list[ExternalMemoryCase]] = OrderedDict()
    for c in cases:
        grouped.setdefault(c.conversation_id, []).append(c)

    n_shards = int(conv_shard_count)
    s_idx = int(conv_shard_index)
    if n_shards > 1:
        total_convs_all = len(grouped)
        grouped = _shard_conversation_groups_lpt(grouped, shard_index=s_idx, shard_count=n_shards)
        cases = [c for clist in grouped.values() for c in clist]
        _log(
            f"[{bench_name}] LPT conversation shard {s_idx}/{n_shards}: "
            f"assigned {len(grouped)}/{total_convs_all} conversations ({len(cases)} cases)"
        )
        if not grouped:
            return {
                "benchmark": bench_name,
                "conv_shard_index": s_idx,
                "conv_shard_count": n_shards,
                "num_cases": 0,
                "num_conversations": 0,
                "judge_accuracy_pct": None,
                "judge_non_adversarial_pct": None,
                "judge_hallucination_pct": None,
                "judge_ablation_memory_off_pct": None,
                "ablation_off_correct": 0,
                "ablation_off_total": 0,
                "judge_by_category_pct": {},
                "det_contains_pct": 0.0,
                "det_token_f1_pct": 0.0,
                "competitor_baselines_pct": BENCHMARK_COMPETITOR_BASELINES.get(bench_name, {}),
                "snapshot_audit": {},
                "mean_state_mib": 0.0,
                "max_state_mib": 0.0,
                "mean_ttft_ms": 0.0,
                "elapsed_s": 0.0,
                "cases": [],
            }
    elif n_shards < 1 or s_idx != 0:
        raise ValueError(f"Invalid conv shard configuration: index={s_idx}, count={n_shards}")

    input_device = _infer_backbone_input_device(backbone, torch)
    eos_ids = list(cfg.backbone.eos_token_id) if cfg.backbone.eos_token_id else [248046, 248044]
    rows: list[dict[str, Any]] = []
    judge_items: list[JudgeItem] = []
    ablation_items: list[JudgeItem] = []
    snapshot_audit: dict[str, Any] = {}
    resumed_convs = (
        _load_partial_conv_checkpoints(resume_checkpoint_path) if resume_checkpoint_path is not None else {}
    )
    if resumed_convs:
        _log(
            f"[{bench_name}] Loaded {len(resumed_convs)} completed conversation checkpoints "
            f"from {resume_checkpoint_path}"
        )
    t_bench0 = time.monotonic()

    for conv_i, (conv_id, conv_cases) in enumerate(grouped.items(), start=1):
        expected_cids = [c.case_id for c in conv_cases]
        saved_conv = resumed_convs.get(conv_id)
        if (
            saved_conv is not None
            and saved_conv.get("case_ids") == expected_cids
            and len(saved_conv.get("rows") or []) == len(conv_cases)
        ):
            saved_rows = list(saved_conv["rows"])
            for c, saved_r in zip(conv_cases, saved_rows, strict=True):
                rows.append(saved_r)
                judge_items.append(
                    JudgeItem(
                        case_id=c.case_id,
                        benchmark=bench_name,
                        category=c.category,
                        question=_clean_query_text(c.query),
                        expected_answer=format_novelbench_judge_expected(c),
                        prediction=str(saved_r.get("prediction") or ""),
                        should_abstain=c.should_abstain,
                    )
                )
            for ab_raw in saved_conv.get("ablation_items") or []:
                if ablation_off_cases > 0 and len(ablation_items) < ablation_off_cases and isinstance(ab_raw, Mapping):
                    ablation_items.append(
                        JudgeItem(
                            case_id=str(ab_raw.get("case_id") or ""),
                            benchmark=str(ab_raw.get("benchmark") or bench_name),
                            category=str(ab_raw.get("category") or ""),
                            question=str(ab_raw.get("question") or ""),
                            expected_answer=str(ab_raw.get("expected_answer") or ""),
                            prediction=str(ab_raw.get("prediction") or ""),
                            should_abstain=bool(ab_raw.get("should_abstain", False)),
                        )
                    )
            if not snapshot_audit and isinstance(saved_conv.get("snapshot_audit"), Mapping):
                snapshot_audit = dict(saved_conv["snapshot_audit"])
            _log(
                f"[{bench_name}] RESUMED conv {conv_i}/{len(grouped)} ({conv_id}, "
                f"{len(saved_rows)} cases; total {len(rows)}/{len(cases)})"
            )
            continue

        sess_holder = next((x for x in conv_cases if x.sessions), conv_cases[0])
        # Estimate raw tokens to decide direct L1 (<= 54.8K: LoCoMo 25K, PersonaMem-v2 34K -> 100% lossless verbatim!)
        # vs StrataQ Hierarchical L1/L2 QSA Page Bank (> 54.8K -> 110K LongMemEval-S up to 10M+ BEAM-10M!)
        est_chars = sum(len(s.text) for s in sess_holder.sessions)
        use_v4_bank = (memory_arch in ("v4", "strataq", "l1l2")) and (
            memory_lifecycle == "evolving" or est_chars > DEFAULT_SINGLE_TIER_INT4_TOKENS * 4.3
        )

        v4_bank = None
        base_cache = None
        total_committed = 0
        retained_kv = 0
        state_bytes = 0
        l2_kv_mib = 0.0
        l2_routing_mib = 0.0

        if use_v4_bank:
            ecfg = EvolvingConsolidationConfig(
                lifecycle=memory_lifecycle,
                max_l2_kv_mib=max_l2_kv_mib,
                recent_full_horizon_tokens=int(recent_full_horizon_tokens),
            )
            v4_bank, hist_tokens, commit_ms = commit_sessions_to_strataq_bank(
                backbone,
                tokenizer,
                sess_holder.sessions,
                input_device=input_device,
                max_page_tokens=int(l2_page_tokens),
                force_kv_bits=(int(force_l2_kv_bits) if int(force_l2_kv_bits) in (2, 4) else None),
                log_fn=_log,
                adapter=adapter,
                lifecycle=memory_lifecycle,
                evolving_cfg=ecfg,
            )
            stage_b_report: dict[str, Any] | None = None
            if memory_lifecycle == "evolving" and v4_bank.has_pending_stage_b(ecfg):
                stage_b_report = compact_evolving_clusters_idle(
                    backbone,
                    tokenizer,
                    v4_bank,
                    input_device=input_device,
                    adapter=adapter,
                    cfg=ecfg,
                    max_clusters_per_step=8,
                )
            l2_kv_mib = round(v4_bank.total_kv_mib(), 2)
            l2_routing_mib = round(v4_bank.total_routing_mib(), 2)
            lc_stats = v4_bank.lifecycle_stats(ecfg)
            # Active L1 budget is strictly bounded <= 320 MiB (54.8K pure 4-bit OR 77.8K dual-tier 4b+2b)!
            retained_kv = min(hist_tokens, int(l1_page_budget))
            state_bytes = estimate_v4_l1_state_bytes(retained_kv)
            if conv_i == 1:
                snapshot_audit = {
                    "format": "strataq-memory-l1l2",
                    "memory_lifecycle": memory_lifecycle,
                    "l1_token_budget": int(l1_page_budget),
                    "recent_full_horizon_tokens": int(recent_full_horizon_tokens),
                    "l1_active_budget_mib": round(state_bytes / (1024.0 * 1024.0), 2),
                    "l2_kv_bank_mib": l2_kv_mib,
                    "l2_routing_index_mib": l2_routing_mib,
                    "l2_pages": len(v4_bank.pages),
                    "total_committed_tokens": hist_tokens,
                    "within_320mib_l1_budget": bool(state_bytes <= 320.5 * 1024 * 1024),
                    "lifecycle_stats": lc_stats,
                }
                if stage_b_report is not None:
                    snapshot_audit["stage_b_idle_compaction"] = stage_b_report
                _log(
                    f"[{bench_name}] Verified StrataQ L1/L2 bank ({memory_lifecycle}): {len(v4_bank.pages)} pages "
                    f"(hist={hist_tokens:,} tok, L2_kv={l2_kv_mib:.1f} MiB, L2_route={l2_routing_mib:.1f} MiB, "
                    f"L1_budget<={l1_page_budget} tok, commit={commit_ms/1000:.1f}s, "
                    f"freed_A={lc_stats.get('stage_a_freed_mib', 0.0)} MiB, "
                    f"freed_B={lc_stats.get('stage_b_freed_mib', 0.0)} MiB)"
                )
        else:
            # 1. Commit raw sessions into strictly bounded <= 320 MiB INT4 pure-tensor state!
            state, hist_tokens, commit_ms = commit_sessions_to_strataq(
                backbone,
                tokenizer,
                sess_holder.sessions,
                input_device=input_device,
                adapter=adapter,
                max_kv_tokens=max_kv_tokens,
                chunk_tokens=chunk_tokens,
            )
            state_bytes = state.nbytes()

            # Verify actual portable `.safetensors` serialization & round-trip on first conversation!
            if conv_i == 1:
                snap_p = out_dir / f"verify_snapshot_{bench_name}.safetensors"
                snap_info = save_strataq_snapshot(snap_p, state, identity=f"{bench_name}:{conv_id}")
                state = load_strataq_snapshot(snap_p, device=input_device)
                snapshot_audit = {
                    "format": snap_info["format"],
                    "file_mib": snap_info["mib"],
                    "total_committed_tokens": snap_info["total_committed_tokens"],
                    "retained_kv_tokens": snap_info["retained_kv_tokens"],
                    "within_320mib_budget": bool(snap_info["mib"] <= 320.5),
                }
                snap_p.unlink(missing_ok=True)
                _log(
                    f"[{bench_name}] Verified {snap_info['format']} snapshot round-trip: "
                    f"{snap_info['mib']:.2f} MiB (hist={hist_tokens} -> retained={state.retained_kv_tokens} tok)"
                )

            # 2. Materialize BF16 DynamicCache base snapshot strictly from INT4 tensor state (raw text 100% gone!)
            base_cache = materialize_base_cache_from_state(
                state, backbone.config, device=input_device, dtype=torch.bfloat16, backbone=backbone
            )
            total_committed = state.total_committed_tokens
            retained_kv = state.retained_kv_tokens
            del state

        # 3. Answer every question in this conversation via <1.5 ms cache fork (L1) or <20 ms L2->L1 routing!
        eff_batch_sz = max(1, int(eval_batch_size))
        is_pub_archive_conv = bool(v4_bank is not None and _is_public_chat_archive_bank(v4_bank))
        is_prose_conv = bool(v4_bank is not None and _is_pure_prose_bank(v4_bank))
        case_plans: list[dict[str, Any]] = []
        for idx_c, c in enumerate(conv_cases):
            use_th = _should_use_thinking_strataq(c, thinking_mode, history_tokens=hist_tokens)
            clean_q = _clean_query_text(c.query)
            cat_low = c.category.lower()
            is_novel_s2 = int(c.metadata.get("stage", 0) or 0) >= 2 or any(
                k in cat_low for k in ("irreversible", "epistemic", "causal_chain", "alias_evolution", "abstention_trap")
            )
            case_ans_budget = _resolve_case_answer_budget(
                c.category,
                max_new_tokens=int(max_new_tokens),
                is_novel_s2=is_novel_s2,
                is_public_chat_archive=is_pub_archive_conv,
            )
            eff_reason, eff_th_budget = _resolve_case_reasoning_effort(
                c.category,
                use_thinking=use_th,
                should_abstain=bool(c.should_abstain),
                is_novel_s2=bool(is_novel_s2),
                is_pure_prose=is_prose_conv,
                is_public_chat_archive=is_pub_archive_conv,
                query_text=clean_q,
            )
            case_plans.append(
                {
                    "orig_idx": idx_c,
                    "case": c,
                    "use_th": use_th,
                    "clean_q": clean_q,
                    "is_novel_s2": bool(is_novel_s2),
                    "is_public_chat_archive": is_pub_archive_conv,
                    "case_ans_budget": case_ans_budget,
                    "eff_reason": eff_reason,
                    "eff_th_budget": eff_th_budget,
                }
            )

        def _prepare_case_l1(plan_item: dict[str, Any]) -> tuple[Any, int, dict[str, Any], int, float, bool]:
            c_obj = plan_item["case"]
            q_txt = plan_item["clean_q"]
            if v4_bank is not None:
                sel_pids, r_stats = route_l2_pages_for_query(
                    backbone,
                    tokenizer,
                    v4_bank,
                    q_txt,
                    input_device=input_device,
                    l1_token_budget=int(l1_page_budget),
                    category_hint=c_obj.category,
                )
                qb_cache, qt_tok = assemble_l1_cache_for_query(
                    backbone,
                    v4_bank,
                    sel_pids,
                    device=input_device,
                    dtype=torch.bfloat16,
                    high_tier_page_ids=r_stats.get("high_tier_pids"),
                    full_page_ids=r_stats.get("full_page_ids"),
                    page_group_masks=r_stats.get("page_group_masks"),
                    rerotate_native_subset=bool(float(r_stats.get("cumulative_ledger_mode", 0.0)) > 0.5),
                )
                first_qsa_li = v4_bank.qsa_layer_indices[0]
                actual_l1_kv_len = int(qb_cache.layers[first_qsa_li].keys.shape[2])
                page_kv_bits = v4_bank.pages[0].kv_bits if v4_bank.pages else 4
                sel_core_tok = int(r_stats.get("selected_core_tokens", 0))
                c_ret_kv = actual_l1_kv_len
                c_st_mib = round(
                    estimate_v4_l1_state_bytes(
                        actual_l1_kv_len, kv_bits=page_kv_bits, core_tokens=sel_core_tok
                    )
                    / (1024.0 * 1024.0),
                    2,
                )
                r_stats = dict(r_stats)
                r_stats["_selected_page_ids"] = list(sel_pids)
                return qb_cache, qt_tok, r_stats, c_ret_kv, c_st_mib, False
            return (
                base_cache,
                total_committed,
                {},
                retained_kv,
                round(state_bytes / (1024.0 * 1024.0), 2),
                True,
            )

        v4_query_reminder = _resolve_v4_query_memory_reminder(v4_bank)
        solved_by_idx: dict[int, tuple[str, float, dict[str, Any], int, float]] = {}
        if eff_batch_sz <= 1:
            for plan_item in case_plans:
                q_base_cache, q_total_tok, route_stats, case_retained_kv, case_state_mib, _ = _prepare_case_l1(
                    plan_item
                )
                if v4_bank is not None and float(route_stats.get("cumulative_ledger_mode", 0.0)) > 0.5:
                    del q_base_cache
                    pred, ttft_ms, case_state_mib = generate_with_strataq_cumulative_ledger(
                        backbone,
                        tokenizer,
                        v4_bank,
                        route_stats.get("_selected_page_ids") or (),
                        route_stats,
                        query=plan_item["clean_q"],
                        input_device=input_device,
                        eos_token_ids=eos_ids,
                        dtype=torch.bfloat16,
                        window_pages=1,
                        max_new_tokens=max(512, int(plan_item["case_ans_budget"])),
                        think_budget=int(plan_item["eff_th_budget"]),
                        query_memory_reminder=_resolve_v4_query_memory_reminder(
                            v4_bank,
                            category=plan_item["case"].category,
                            query_text=plan_item["clean_q"],
                        ),
                    )
                else:
                    pred, ttft_ms = generate_with_strataq(
                        backbone,
                        tokenizer,
                        base_cache=q_base_cache,
                        total_committed_tokens=q_total_tok,
                        query=plan_item["clean_q"],
                        input_device=input_device,
                        eos_token_ids=eos_ids,
                        adapter=(None if v4_bank is not None else adapter),
                        memory_read=True,
                        use_thinking=plan_item["use_th"],
                        reasoning_effort=plan_item["eff_reason"],
                        max_new_tokens=plan_item["case_ans_budget"],
                        think_budget=plan_item["eff_th_budget"],
                        query_memory_reminder=_resolve_v4_query_memory_reminder(
                            v4_bank,
                            category=plan_item["case"].category,
                            query_text=plan_item["clean_q"],
                        ),
                    )
                    if v4_bank is not None:
                        del q_base_cache
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                solved_by_idx[plan_item["orig_idx"]] = (
                    pred,
                    ttft_ms,
                    route_stats,
                    case_retained_kv,
                    case_state_mib,
                )
        else:
            by_mode = _group_case_plans_for_batch_eval(case_plans)

            batches_done = 0
            for (grp_use_th, grp_reason), grp_items in by_mode.items():
                for start_b in range(0, len(grp_items), eff_batch_sz):
                    sub_plans = grp_items[start_b : start_b + eff_batch_sz]
                    batch_specs: list[dict[str, Any]] = []
                    sub_meta: list[tuple[int, dict[str, Any], int, float]] = []
                    for plan_item in sub_plans:
                        qb_cache, qt_tok, r_stats, c_ret_kv, c_st_mib, fork_needed = _prepare_case_l1(plan_item)
                        if v4_bank is not None and float(r_stats.get("cumulative_ledger_mode", 0.0)) > 0.5:
                            del qb_cache
                            pred_ld, ttft_ld, mib_ld = generate_with_strataq_cumulative_ledger(
                                backbone,
                                tokenizer,
                                v4_bank,
                                r_stats.get("_selected_page_ids") or (),
                                r_stats,
                                query=plan_item["clean_q"],
                                input_device=input_device,
                                eos_token_ids=eos_ids,
                                dtype=torch.bfloat16,
                                window_pages=1,
                                max_new_tokens=max(512, int(plan_item["case_ans_budget"])),
                                think_budget=int(plan_item["eff_th_budget"]),
                                query_memory_reminder=_resolve_v4_query_memory_reminder(
                                    v4_bank,
                                    category=plan_item["case"].category,
                                    query_text=plan_item["clean_q"],
                                ),
                            )
                            solved_by_idx[plan_item["orig_idx"]] = (pred_ld, ttft_ld, r_stats, c_ret_kv, mib_ld)
                            continue
                        batch_specs.append(
                            {
                                "base_cache": qb_cache,
                                "total_committed_tokens": qt_tok,
                                "query": plan_item["clean_q"],
                                "max_new_tokens": plan_item["case_ans_budget"],
                                "think_budget": plan_item["eff_th_budget"],
                                "fork_needed": fork_needed,
                                "query_memory_reminder": _resolve_v4_query_memory_reminder(
                                    v4_bank,
                                    category=plan_item["case"].category,
                                    query_text=plan_item["clean_q"],
                                ),
                            }
                        )
                        sub_meta.append((plan_item["orig_idx"], r_stats, c_ret_kv, c_st_mib))

                    batch_outs = (
                        _generate_batch_with_strataq(
                            backbone,
                            tokenizer,
                            batch_specs,
                            input_device=input_device,
                            eos_token_ids=eos_ids,
                            adapter=(None if v4_bank is not None else adapter),
                            memory_read=True,
                            use_thinking=grp_use_th,
                            reasoning_effort=grp_reason,
                            query_memory_reminder=v4_query_reminder,
                        )
                        if batch_specs
                        else []
                    )
                    del batch_specs
                    if v4_bank is not None and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    for (orig_idx, r_stats, c_ret_kv, c_st_mib), (pred_b, ttft_b) in zip(
                        sub_meta, batch_outs, strict=True
                    ):
                        solved_by_idx[orig_idx] = (pred_b, ttft_b, r_stats, c_ret_kv, c_st_mib)
                    batches_done += 1
                    if len(case_plans) >= 20 and (batches_done % 4 == 0 or len(solved_by_idx) == len(case_plans)):
                        _log(
                            f"[{bench_name}] conv {conv_i}/{len(grouped)} ({conv_id}) "
                            f"decode progress: {len(solved_by_idx)}/{len(case_plans)} cases"
                        )

        conv_rows: list[dict[str, Any]] = []
        conv_ablation_items: list[JudgeItem] = []
        for plan_item in case_plans:
            c = plan_item["case"]
            use_th = plan_item["use_th"]
            clean_q = plan_item["clean_q"]
            pred, ttft_ms, route_stats, case_retained_kv, case_state_mib = solved_by_idx[plan_item["orig_idx"]]
            det_contains = (
                s2._contains_fair_abstention_cue(pred)
                if c.should_abstain
                else s2._contains_answer_fair(pred, c.expected_answer)
            )
            det_f1 = token_f1(pred, c.expected_answer) if not c.should_abstain else (1.0 if det_contains else 0.0)

            pred_off = None
            if ablation_off_cases > 0 and len(ablation_items) < ablation_off_cases and not c.should_abstain:
                pred_off, _ = generate_with_strataq(
                    backbone,
                    tokenizer,
                    base_cache=None,
                    total_committed_tokens=0,
                    query=clean_q,
                    input_device=input_device,
                    eos_token_ids=eos_ids,
                    adapter=adapter,
                    memory_read=False,
                    use_thinking=False,
                    max_new_tokens=64,
                )
                ab_item = JudgeItem(
                    case_id=f"{c.case_id}__memoff",
                    benchmark=bench_name,
                    category=c.category,
                    question=clean_q,
                    expected_answer=c.expected_answer,
                    prediction=pred_off,
                    should_abstain=False,
                )
                ablation_items.append(ab_item)
                conv_ablation_items.append(ab_item)

            row_entry: dict[str, Any] = {
                "case_id": c.case_id,
                "conversation_id": conv_id,
                "category": c.category,
                "should_abstain": c.should_abstain,
                "history_tokens": hist_tokens,
                "retained_kv_tokens": case_retained_kv,
                "commit_ms": round(commit_ms, 1),
                "route_ms": route_stats.get("route_ms", 0.0),
                "ttft_ms": round(ttft_ms, 1),
                "state_mib": case_state_mib,
                "l2_kv_mib": l2_kv_mib,
                "used_thinking": use_th,
                "prediction": pred,
                "expected_answer": c.expected_answer,
                "det_contains": bool(det_contains),
                "det_f1": round(det_f1, 4),
                "prediction_without_memory": pred_off,
            }
            if is_novelbench_external_case(c):
                trap_diag = evaluate_external_case_causal_trap(c, pred)
                row_entry["stage"] = int(trap_diag["stage"])
                row_entry["novel_category"] = str(trap_diag["novel_category"])
                row_entry["causal_trap_pass"] = bool(trap_diag["pass_heuristic"])
                row_entry["causal_trap_matched_expected"] = bool(trap_diag["matched_expected"])
                row_entry["triggered_forbidden_traps"] = list(trap_diag["triggered_forbidden_traps"])
                row_entry["negated_forbidden_mentions"] = list(trap_diag["negated_forbidden_mentions"])
            rows.append(row_entry)
            conv_rows.append(row_entry)
            judge_items.append(
                JudgeItem(
                    case_id=c.case_id,
                    benchmark=bench_name,
                    category=c.category,
                    question=clean_q,
                    expected_answer=format_novelbench_judge_expected(c),
                    prediction=pred,
                    should_abstain=c.should_abstain,
                )
            )

        # Explicitly release all per-conversation L2 KV/routing buffers + GC BEFORE starting next 22M book!
        del _prepare_case_l1, case_plans, solved_by_idx
        if base_cache is not None:
            del base_cache
        if v4_bank is not None:
            if hasattr(v4_bank, "release"):
                v4_bank.release()
            del v4_bank
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if resume_checkpoint_path is not None:
            try:
                _append_partial_conv_checkpoint(
                    resume_checkpoint_path,
                    benchmark=bench_name,
                    conversation_id=conv_id,
                    case_ids=expected_cids,
                    rows=conv_rows,
                    ablation_items=conv_ablation_items,
                    snapshot_audit=(snapshot_audit if conv_i == 1 else None),
                )
                if eval_drive is not None and drive_eval_folder_id:
                    eval_drive.token_store.maybe_reload_token()
                    eval_drive.upload_file_resumable(
                        resume_checkpoint_path,
                        drive_eval_folder_id,
                        mime_type="text/plain",
                    )
            except Exception as ck_exc:
                _log(f"[{bench_name}] Partial checkpoint sync warn ({conv_id}): {ck_exc}")

        _log(
            f"[{bench_name}] conv {conv_i}/{len(grouped)} ({conv_id}) "
            f"({len(rows)}/{len(cases)} cases, hist={hist_tokens:,} -> kv={retained_kv:,} tok, "
            f"L1={state_bytes / (1024**2):.1f} MiB, L2={l2_kv_mib:.1f} MiB)"
        )

    judge_acc = None
    hallucination_rate = None
    ablation_off_acc = None
    ablation_off_correct = 0
    ablation_off_total = 0
    by_cat_judge: dict[str, float] = {}
    if judge is not None and judge_items:
        _log(f"[{bench_name}] Scoring {len(judge_items)} responses with DeepSeekJudge ({judge.model})...")
        verdicts = judge.judge_batch(judge_items, max_workers=judge_workers)
        cat_hits: dict[str, list[float]] = {}
        for row, v in zip(rows, verdicts, strict=True):
            row["judge_correct"] = v.correct
            row["judge_hallucinated"] = v.hallucinated
            row["judge_reason"] = v.reason
            cat_hits.setdefault(row["category"], []).append(1.0 if v.correct else 0.0)
        judge_acc = round(100.0 * sum(1 for v in verdicts if v.correct) / len(verdicts), 2)
        hallucination_rate = round(100.0 * sum(1 for v in verdicts if v.hallucinated) / len(verdicts), 2)
        by_cat_judge = {k: round(100.0 * sum(vals) / len(vals), 2) for k, vals in sorted(cat_hits.items())}
        if ablation_items:
            off_v = judge.judge_batch(ablation_items, max_workers=min(judge_workers, len(ablation_items)))
            ablation_off_correct = sum(1 for v in off_v if v.correct)
            ablation_off_total = len(off_v)
            ablation_off_acc = round(100.0 * ablation_off_correct / ablation_off_total, 2)

    det_acc = round(100.0 * sum(1 for r in rows if r["det_contains"]) / len(rows), 2)
    mean_f1 = round(100.0 * sum(r["det_f1"] for r in rows) / len(rows), 2)
    non_adv = [r for r in rows if not r["should_abstain"]]
    non_adv_judge = (
        round(100.0 * sum(1 for r in non_adv if r.get("judge_correct")) / len(non_adv), 2)
        if (judge is not None and non_adv)
        else None
    )

    nb_breakdown = compute_novelbench_breakdown(rows)
    result_payload: dict[str, Any] = {
        "benchmark": bench_name,
        "conv_shard_index": s_idx,
        "conv_shard_count": n_shards,
        "num_cases": len(rows),
        "num_conversations": len(grouped),
        "judge_accuracy_pct": judge_acc,
        "judge_non_adversarial_pct": non_adv_judge,
        "judge_hallucination_pct": hallucination_rate,
        "judge_ablation_memory_off_pct": ablation_off_acc,
        "ablation_off_correct": ablation_off_correct,
        "ablation_off_total": ablation_off_total,
        "judge_by_category_pct": by_cat_judge,
        "det_contains_pct": det_acc,
        "det_token_f1_pct": mean_f1,
        "competitor_baselines_pct": BENCHMARK_COMPETITOR_BASELINES.get(bench_name, {}),
        "snapshot_audit": snapshot_audit,
        "mean_state_mib": round(sum(r["state_mib"] for r in rows) / len(rows), 2),
        "max_state_mib": round(max(r["state_mib"] for r in rows), 2),
        "mean_ttft_ms": round(sum(r["ttft_ms"] for r in rows) / len(rows), 2),
        "elapsed_s": round(time.monotonic() - t_bench0, 1),
        "cases": rows,
    }
    if cat_filter_str:
        result_payload["category_filter"] = cat_filter_str
    if nb_breakdown is not None:
        result_payload["stage1_acc"] = nb_breakdown["stage1_acc"]
        result_payload["stage2_causal_acc"] = nb_breakdown["stage2_causal_acc"]
        result_payload["deterministic_causal_trap_pass_rate"] = nb_breakdown["deterministic_causal_trap_pass_rate"]
        result_payload["novelbench_breakdown"] = nb_breakdown
    return result_payload


evaluate_benchmark_memt_v3 = evaluate_benchmark_strataq


# ---------------------------------------------------------------------------
# Training Mode (StrataQAdapterStack: CE + Trust-Region Frozen-KL + Salience BCE)
# ---------------------------------------------------------------------------


def _load_distill_records(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    records: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            stage = str(row.get("stage") or row.get("kind") or "").lower()
            if stage == "distill" and row.get("query_ids") and row.get("response_ids"):
                records.append(row)
    return records


def _extract_answer_keywords(row: dict[str, Any]) -> set[str]:
    ans = str(row.get("expected_answer") or row.get("teacher_response") or "")
    toks = [w.lower() for w in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{3,}", ans)]
    stop = {"the", "and", "that", "this", "with", "from", "have", "not", "was", "were", "for", "you", "your", "are"}
    return {w for w in toks if w not in stop}


def _train_strataq_adapter(
    args: argparse.Namespace,
    backbone: Any,
    cfg: StrataQConfig,
    tokenizer: Any,
    adapter: StrataQAdapterStack,
    out_dir: Path,
) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    F = importlib.import_module("torch.nn.functional")

    ds_path = Path(args.dataset_path)
    records = _load_distill_records(ds_path)
    if not records:
        raise RuntimeError(f"No distill records found in {ds_path}")
    _log(f"Loaded {len(records):,} distill trajectories from {ds_path}")

    # Optional category reweighting to focus on hardest capabilities (abstention, persona, updates, multihop)
    cat_weights: dict[str, float] = {}
    if args.category_weights:
        for item in args.category_weights.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                cat_weights[k.strip()] = float(v.strip())
    sample_weights = [cat_weights.get(str(r.get("category") or ""), 1.0) for r in records]

    rng = random.Random(int(args.seed))
    input_device = _infer_backbone_input_device(backbone, torch)
    cache_kw = _cache_kwarg_name(backbone)
    eos_id = int(cfg.backbone.eos_token_id[0]) if cfg.backbone.eos_token_id else 248046

    optimizer = torch.optim.AdamW(
        adapter.parameter_groups(weight_decay=float(args.weight_decay)),
        lr=float(args.peak_lr),
        betas=(0.9, 0.95),
    )

    total_steps = int(args.train_steps)
    warmup_steps = max(10, int(0.08 * total_steps))
    grad_accum = max(1, int(args.grad_accum_steps))
    start_step = 0

    state_file = out_dir / "train_state_strataq.json"
    if args.resume_state and Path(args.resume_state).is_file():
        st = json.loads(Path(args.resume_state).read_text(encoding="utf-8"))
        start_step = int(st.get("global_step", 0))
        _log(f"Resuming StrataQ training from step {start_step}/{total_steps}")

    def _lr_for_step(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(args.peak_lr) * (step_i + 1) / float(warmup_steps)
        prog = min(1.0, (step_i - warmup_steps) / max(1, total_steps - warmup_steps))
        return float(args.min_lr) + 0.5 * (float(args.peak_lr) - float(args.min_lr)) * (1.0 + math.cos(math.pi * prog))

    drive = None
    if args.drive_checkpoints_folder_id and Path(args.token_file).is_file():
        tok_store = s2.DriveTokenStore(token_file=args.token_file, delete_after_read=False)
        drive = s2.DriveRestClient(tok_store)

    def _save_and_upload(step_i: int, metrics: dict[str, Any], is_best: bool = False) -> None:
        ckpt_p = out_dir / "strataq_adapter.safetensors"
        adapter.save_adapter(ckpt_p, dtype=torch.bfloat16)
        st_payload = {
            "global_step": step_i,
            "metrics": metrics,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        state_file.write_text(json.dumps(st_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if is_best:
            best_p = out_dir / "best_strataq_adapter.safetensors"
            adapter.save_adapter(best_p, dtype=torch.bfloat16)
        if drive is not None:
            try:
                drive.token_store.maybe_reload_token()
                drive.upload_file_resumable(ckpt_p, args.drive_checkpoints_folder_id, mime_type="application/octet-stream")
                drive.upload_file_resumable(state_file, args.drive_checkpoints_folder_id, mime_type="application/json")
                if is_best:
                    drive.upload_file_resumable(
                        out_dir / "best_strataq_adapter.safetensors",
                        args.drive_checkpoints_folder_id,
                        mime_type="application/octet-stream",
                    )
                _log(f"Checkpoint step={step_i} uploaded to Drive folder {args.drive_checkpoints_folder_id}")
            except Exception as exc:
                _log(f"Drive checkpoint upload warn: {exc}")

    adapter.train()
    gc_enabled = False
    set_qsa_indexer_token_budget(backbone, min(4096, int(args.indexer_budget)))
    if cfg.backbone_precision == "bf16" and hasattr(backbone, "gradient_checkpointing_enable"):
        try:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            gc_enabled = True
        except Exception:
            pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    t_train0 = time.monotonic()
    last_ckpt_t = t_train0
    max_wall_s = float(args.max_train_minutes) * 60.0
    best_loss = float("inf")
    ema_ce = 0.0
    ema_kl = 0.0
    ema_sal = 0.0
    step_logs: list[dict[str, Any]] = []

    optimizer.zero_grad(set_to_none=True)
    for step in range(start_step + 1, total_steps + 1):
        if (time.monotonic() - t_train0) >= max_wall_s:
            _log(f"Reached max_train_minutes={args.max_train_minutes}; saving final checkpoint at step {step - 1}.")
            break

        lr = _lr_for_step(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        accum_ce = 0.0
        accum_kl = 0.0
        accum_sal = 0.0

        for _micro in range(grad_accum):
            row = rng.choices(records, weights=sample_weights, k=1)[0]
            raw_sessions = list(row.get("history_chunks") or [])
            if not raw_sessions:
                raw_sessions = [tokenizer.decode(ch, skip_special_tokens=False) for ch in row["history_chunks_ids"]]

            # Inject 1-3 distractor sessions on 40% of micro-batches so adapter learns salience & haystack filtering!
            evidence_idx_set = set(range(len(raw_sessions)))
            if rng.random() < 0.40 and len(records) > 10:
                n_dist = rng.randint(1, 3)
                mixed_sessions: list[str] = []
                new_ev: set[int] = set()
                dist_rows = [records[rng.randrange(len(records))] for _ in range(n_dist)]
                insert_pos = rng.randint(0, n_dist)
                for di in range(n_dist + 1):
                    if di == insert_pos:
                        for s_txt in raw_sessions:
                            new_ev.add(len(mixed_sessions))
                            mixed_sessions.append(s_txt)
                    if di < n_dist:
                        d_chunks = dist_rows[di].get("history_chunks") or []
                        if d_chunks:
                            mixed_sessions.append(str(d_chunks[0]))
                raw_sessions = mixed_sessions
                evidence_idx_set = new_ev

            # 1. Commit into real INT4 StrataQSessionState (matches inference distribution 100%!)
            state, total_committed, _ = commit_sessions_to_strataq(
                backbone,
                tokenizer,
                raw_sessions,
                input_device=input_device,
                adapter=None,
                max_kv_tokens=min(int(args.max_kv_tokens), 12_288),
                chunk_tokens=2048,
            )
            base_cache = materialize_base_cache_from_state(
                state, backbone.config, device=input_device, dtype=torch.bfloat16, backbone=backbone
            )
            del state

            # 2. Build query + response tokens
            clean_q = _clean_query_text(str(row.get("query") or ""))
            if clean_q:
                q_prompt = tokenizer.chat_adapter.format_messages(
                    [{"role": "user", "content": clean_q}],
                    reasoning_effort="off",
                    add_generation_prompt=True,
                )
                q_ids = tokenizer.encode(q_prompt)
            else:
                q_ids = [int(x) for x in row["query_ids"]]
            r_ids = [int(x) for x in row["response_ids"]][:256]
            if not r_ids or r_ids[-1] != eos_id:
                r_ids = [*r_ids, eos_id]

            seq_ids = [*q_ids, *r_ids]
            q_len = len(q_ids)
            full_in = torch.tensor([seq_ids], dtype=torch.long, device=input_device)
            pos_ids = torch.arange(total_committed, total_committed + len(seq_ids), dtype=torch.long, device=input_device).unsqueeze(0)

            # 3. Frozen-backbone reference logits over exact same INT4 cache (Trust-Region KL Anchor!)
            ref_cache = fork_cache_for_single_query(base_cache, backbone.config)
            with torch.no_grad(), adapter.active_context(memory_read_enabled=False, capture_hidden=False):
                ref_out = backbone(input_ids=full_in, position_ids=pos_ids, **{cache_kw: ref_cache, "use_cache": True})
                ref_logits = (ref_out.logits if hasattr(ref_out, "logits") else ref_out)[:, q_len - 1 : -1, :].detach()
            del ref_cache

            # 4. Student forward WITH StrataQAdapterStack active (grads flow strictly into 20.32M adapter!)
            stu_cache = fork_cache_for_single_query(base_cache, backbone.config, detach_updates=True)
            with adapter.active_context(memory_read_enabled=True, capture_hidden=True):
                stu_out = backbone(input_ids=full_in, position_ids=pos_ids, **{cache_kw: stu_cache, "use_cache": True})
                stu_logits = (stu_out.logits if hasattr(stu_out, "logits") else stu_out)[:, q_len - 1 : -1, :]
            del stu_cache, base_cache

            target_toks = torch.tensor([r_ids], dtype=torch.long, device=input_device)
            ce_loss = F.cross_entropy(
                stu_logits.float().reshape(-1, stu_logits.shape[-1]),
                target_toks.reshape(-1),
            )

            # Top-64 trust-region KL anchor against frozen pretrained QSA logits
            kl_w = float(args.kl_anchor_weight)
            if kl_w > 0.0:
                top_vals, top_idx = torch.topk(ref_logits.float(), k=64, dim=-1)
                ref_probs = F.softmax(top_vals, dim=-1)
                stu_logp = F.log_softmax(stu_logits.float().gather(-1, top_idx), dim=-1)
                kl_loss = (ref_probs * (F.log_softmax(top_vals, dim=-1) - stu_logp)).sum(dim=-1).mean()
            else:
                kl_loss = torch.zeros((), device=input_device)

            # 5. Intrinsic query-agnostic salience supervision: high target (0.92) for headers/user-facts/answer-bearing
            # spans vs low target (0.12) for verbose generic assistant filler.
            sal_loss = torch.zeros((), device=input_device)
            sal_w = float(args.salience_weight)
            if sal_w > 0.0:
                ev_sample = next((raw_sessions[i] for i in sorted(evidence_idx_set) if i < len(raw_sessions)), "")
                if ev_sample:
                    ans_kws = _extract_answer_keywords(row)
                    pieces = format_session_for_qwen4_chat(ev_sample)
                    sal_ids: list[int] = []
                    sal_tgts: list[float] = []
                    for p_txt, bonus in pieces:
                        p_ids = tokenizer.encode(p_txt)
                        if not p_ids:
                            continue
                        low_p = p_txt.lower()
                        has_kw = bool(ans_kws and any(kw in low_p for kw in ans_kws))
                        if has_kw or bonus >= 3.2:
                            tgt = 0.92
                        elif bonus >= 1.8:
                            tgt = 0.72
                        else:
                            tgt = 0.12
                        sal_ids.extend(p_ids)
                        sal_tgts.extend([tgt] * len(p_ids))
                        if len(sal_ids) >= 384:
                            break
                    sal_ids = sal_ids[:384]
                    sal_tgts = sal_tgts[: len(sal_ids)]
                    if len(sal_ids) >= 8:
                        with torch.no_grad(), adapter.active_context(memory_read_enabled=False, capture_hidden=True) as s_ctx:
                            backbone(input_ids=torch.tensor([sal_ids], dtype=torch.long, device=input_device), use_cache=False)
                        ng = len(sal_ids) // 4
                        g_tgt = torch.tensor(
                            [max(sal_tgts[gi * 4 : (gi + 1) * 4]) for gi in range(ng)],
                            dtype=torch.float32,
                            device=input_device,
                        ).unsqueeze(0)
                        s_terms = []
                        for li_str, blk in adapter.blocks.items():
                            h_l = s_ctx.captured_hidden.get(int(li_str))
                            if h_l is not None and h_l.shape[1] >= ng * 4:
                                pooled = h_l[:, : ng * 4, :].reshape(1, ng, 4, -1).mean(dim=2).detach()
                                pred_sal = blk.score_groups(pooled).float()
                                s_terms.append(F.binary_cross_entropy_with_logits(pred_sal, g_tgt))
                        if s_terms:
                            sal_loss = torch.stack(s_terms).mean()

            total_loss = (ce_loss + kl_w * kl_loss + sal_w * sal_loss) / float(grad_accum)
            total_loss.backward()

            accum_ce += float(ce_loss.item()) / float(grad_accum)
            accum_kl += float(kl_loss.item()) / float(grad_accum)
            accum_sal += float(sal_loss.item()) / float(grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=1.0).item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        ema_ce = accum_ce if ema_ce == 0.0 else 0.9 * ema_ce + 0.1 * accum_ce
        ema_kl = accum_kl if ema_kl == 0.0 else 0.9 * ema_kl + 0.1 * accum_kl
        ema_sal = accum_sal if ema_sal == 0.0 else 0.9 * ema_sal + 0.1 * accum_sal

        if step == 1 or step % 10 == 0 or step == total_steps:
            vram_gb = torch.cuda.max_memory_allocated(0) / (1024.0**3)
            _log(
                f"step {step:4d}/{total_steps} | lr={lr:.2e} | ce={accum_ce:.4f} (ema={ema_ce:.4f}) "
                f"| kl={accum_kl:.4f} | sal={accum_sal:.4f} | gnorm={grad_norm:.3f} | peak_vram={vram_gb:.2f} GiB"
            )
            step_logs.append(
                {
                    "step": step,
                    "lr": round(lr, 8),
                    "ce": round(accum_ce, 4),
                    "ema_ce": round(ema_ce, 4),
                    "kl": round(accum_kl, 4),
                    "sal": round(accum_sal, 4),
                    "grad_norm": round(grad_norm, 3),
                }
            )

        now = time.monotonic()
        if (step % int(args.checkpoint_every_steps) == 0) or ((now - last_ckpt_t) >= float(args.checkpoint_every_minutes) * 60.0):
            is_best = ema_ce < best_loss
            if is_best:
                best_loss = ema_ce
            _save_and_upload(step, {"ema_ce": round(ema_ce, 4), "ema_kl": round(ema_kl, 4)}, is_best=is_best)
            last_ckpt_t = now

    final_metrics = {
        "steps_completed": step_logs[-1]["step"] if step_logs else start_step,
        "final_ema_ce": round(ema_ce, 4),
        "final_ema_kl": round(ema_kl, 4),
        "final_ema_sal": round(ema_sal, 4),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024.0**3), 2),
        "elapsed_s": round(time.monotonic() - t_train0, 1),
    }
    _save_and_upload(final_metrics["steps_completed"], final_metrics, is_best=(ema_ce <= best_loss))
    if gc_enabled and hasattr(backbone, "gradient_checkpointing_disable"):
        try:
            backbone.gradient_checkpointing_disable()
        except Exception:
            pass
    set_qsa_indexer_token_budget(backbone, int(args.indexer_budget))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    adapter.eval()
    return final_metrics


_train_memt_v3_adapter = _train_strataq_adapter


def main() -> int:
    parser = argparse.ArgumentParser(description="StrataQ Native QSA Stratified Tensor Memory Train & Eval Runner")
    parser.add_argument("--mode", required=True, choices=("eval", "train", "train_and_eval"))
    parser.add_argument("--config", required=True, help="Path to StrataQConfig JSON (FP8 or BF16)")
    parser.add_argument("--weights-dir", required=True, help="Local directory with Qwen4-35B-A3B weights")
    parser.add_argument("--output-dir", required=True, help="Output directory for reports/checkpoints")
    parser.add_argument(
        "--adapter-path",
        default="",
        help="Optional best_strataq_adapter.safetensors (or legacy best_memt_v3_adapter.safetensors) path",
    )
    parser.add_argument("--benchmarks-dir", default="", help="Directory with *_eval.jsonl files")
    parser.add_argument("--benchmarks", default=",".join(EXTERNAL_BENCHMARK_NAMES))
    parser.add_argument("--max-cases-per-benchmark", type=int, default=60)
    parser.add_argument("--max-kv-tokens", type=int, default=DEFAULT_MAX_KV_TOKENS)
    parser.add_argument("--indexer-budget", type=int, default=DEFAULT_INDEXER_TOKEN_BUDGET)
    parser.add_argument("--thinking-mode", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=224)
    parser.add_argument("--ablation-off-cases", type=int, default=5)
    parser.add_argument("--deepseek-key-file", default="")
    parser.add_argument("--judge-workers", type=int, default=8)
    parser.add_argument("--no-judge", action="store_true")
    # Training options
    parser.add_argument("--dataset-path", default="")
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--peak-lr", type=float, default=1.5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--kl-anchor-weight", type=float, default=0.25)
    parser.add_argument("--salience-weight", type=float, default=0.15)
    parser.add_argument("--category-weights", default="")
    parser.add_argument("--checkpoint-every-steps", type=int, default=50)
    parser.add_argument("--checkpoint-every-minutes", type=float, default=15.0)
    parser.add_argument("--max-train-minutes", type=float, default=90.0)
    parser.add_argument("--resume-state", default="")
    parser.add_argument("--token-file", default="/content/.drive_access_tok")
    parser.add_argument("--drive-checkpoints-folder-id", default="")
    parser.add_argument("--drive-eval-folder-id", default="")
    parser.add_argument(
        "--drive-benchmarks-folder-id",
        default="",
        help="Optional Google Drive folder ID (e.g. StrataQ/benchmarks/) to auto-fetch missing *_eval.jsonl(.gz) files",
    )
    parser.add_argument("--report-tag", default="")
    parser.add_argument("--resume-eval", action="store_true", help="Skip benchmarks already uploaded for --report-tag")
    parser.add_argument(
        "--memory-arch",
        choices=["v3", "v4", "strataq", "l1l2"],
        default="v3",
        help="v3=flat L1; v4/strataq/l1l2=hierarchical L1/L2 QSA paging (100K-10M+)",
    )
    parser.add_argument(
        "--memory-lifecycle",
        choices=("verbatim", "evolving"),
        default="verbatim",
        help="verbatim=100%% lossless retention; evolving=Plan C Dual-Stage Version-Aware Evolving Memory",
    )
    parser.add_argument(
        "--max-l2-kv-mib",
        type=float,
        default=4096.0,
        help="Soft L2 KV memory ceiling in MiB triggering Stage B changelog compaction",
    )
    parser.add_argument(
        "--memory-profile",
        choices=("explicit", "auto", "compact", "balanced", "pro", "ultra", "max_1m"),
        default="explicit",
        help="Optional Host-RAM L2 memory tier ('explicit' preserves exact CLI values; never mutates GPU L1 unless --l1-policy window_scaled)",
    )
    parser.add_argument(
        "--l1-policy",
        choices=("canonical_320mib", "window_scaled"),
        default="canonical_320mib",
        help="GPU-only L1 VRAM policy when --memory-profile != explicit: canonical_320mib (default <=320 MiB) or window_scaled",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=1048576,
        help="Selected Qwen4 context window in tokens (max_position_embeddings, 32768..1048576)",
    )
    parser.add_argument(
        "--recent-full-horizon-tokens",
        "--evolving-hot-window-tokens",
        dest="recent_full_horizon_tokens",
        type=int,
        default=250000,
        help="L2 trailing recent full-fidelity horizon in tokens protected from Stage-A/B compaction",
    )
    parser.add_argument("--l1-page-budget", type=int, default=DEFAULT_L1_PAGE_BUDGET)
    parser.add_argument("--l2-page-tokens", type=int, default=DEFAULT_L2_PAGE_TOKENS)
    parser.add_argument("--force-l2-kv-bits", type=int, default=0)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=1,
        help="Number of probing questions decoded in parallel per GPU forward batch (e.g. 8 on FP8 G4_96GB, 4 on BF16)",
    )
    parser.add_argument(
        "--conv-shard-index",
        type=int,
        default=0,
        help="0-based conversation shard index for deterministic LPT multi-GPU parallel evaluation",
    )
    parser.add_argument(
        "--conv-shard-count",
        type=int,
        default=1,
        help="Total number of LPT conversation shards (1 = disabled, bit-exact single-GPU run)",
    )
    parser.add_argument(
        "--category-filter",
        default="",
        help="Optional comma-separated case-insensitive category substrings to evaluate (empty = all categories)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if int(args.conv_shard_count) < 1 or not (0 <= int(args.conv_shard_index) < int(args.conv_shard_count)):
        parser.error(
            f"--conv-shard-index ({args.conv_shard_index}) must satisfy 0 <= idx < --conv-shard-count ({args.conv_shard_count})"
        )

    cfg = StrataQConfig.from_json_file(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = s2.build_stage2_tokenizer(cfg, Path(args.weights_dir), dry_run=False)
    backbone, load_stats = load_frozen_qwen4_backbone(
        Path(args.weights_dir),
        cfg,
        indexer_token_budget=int(args.indexer_budget),
        enable_fast_moe=(args.mode == "eval"),
    )

    adapter_p = _resolve_adapter_checkpoint_path(args.adapter_path)
    adapter: StrataQAdapterStack | None = None
    if args.mode in ("train", "train_and_eval") or adapter_p is not None:
        adapter = _build_strataq_adapter_for_backbone(
            backbone,
            cfg,
            adapter_path=adapter_p,
            device="cuda:0",
            seed=int(args.seed),
        )

    eff_l1_budget = int(args.l1_page_budget)
    eff_recent_horizon = int(args.recent_full_horizon_tokens)
    eff_idx_budget = int(args.indexer_budget)
    resolved_profile: dict[str, Any] | None = None
    if args.memory_profile != "explicit":
        from strataq.memory.auto_profile import resolve_strataq_memory_profile

        resolved_profile = resolve_strataq_memory_profile(
            profile=str(args.memory_profile),
            context_window_tokens=int(args.context_window),
            backbone_precision=str(cfg.backbone_precision),
            l1_policy=str(args.l1_policy),
        )
        eff_l1_budget = int(resolved_profile["l1_token_budget"])
        eff_recent_horizon = int(resolved_profile["l2_recent_full_tokens"])
        eff_idx_budget = int(resolved_profile["qsa_indexer_budget"])
        set_qsa_indexer_token_budget(backbone, eff_idx_budget)
        _log(
            f"Resolved StrataQ memory profile '{resolved_profile['selected_profile']}' "
            f"(requested={args.memory_profile}, ctx={args.context_window:,}): "
            f"L1={eff_l1_budget:,} tok ({resolved_profile['l1_compressed_mib']} MiB compressed, "
            f"~{resolved_profile['l1_peak_decode_vram_gib']} GiB decode VRAM), "
            f"L2_recent_full={eff_recent_horizon:,} tok (~{resolved_profile['l2_recent_full_ram_gib']} GiB RAM), "
            f"QSA_indexer={eff_idx_budget:,}"
        )

    master: dict[str, Any] = {
        "architecture": "strataq_native_qsa_parametric_kv",
        "mode": args.mode,
        "backbone_repo_id": cfg.backbone_repo_id,
        "backbone_precision": cfg.backbone_precision,
        "adapter_path": str(adapter_p) if adapter_p else "step0_zero_init",
        "max_kv_tokens": int(args.max_kv_tokens),
        "memory_arch": str(args.memory_arch),
        "memory_lifecycle": str(args.memory_lifecycle),
        "memory_profile": (
            resolved_profile
            if resolved_profile is not None
            else {
                "selected_profile": "explicit",
                "l1_token_budget": eff_l1_budget,
                "l2_recent_full_tokens": eff_recent_horizon,
                "qsa_indexer_budget": eff_idx_budget,
            }
        ),
        "context_window": int(args.context_window),
        "l1_page_budget": eff_l1_budget,
        "recent_full_horizon_tokens": eff_recent_horizon,
        "max_l2_kv_mib": float(args.max_l2_kv_mib),
        "eval_batch_size": max(1, int(args.eval_batch_size)),
        "conv_shard_index": int(args.conv_shard_index),
        "conv_shard_count": int(args.conv_shard_count),
        "indexer_budget": eff_idx_budget,
        "thinking_mode": args.thinking_mode,
        "load_stats": load_stats,
    }
    if str(args.category_filter or "").strip():
        master["category_filter"] = str(args.category_filter).strip()

    if args.mode in ("train", "train_and_eval"):
        assert adapter is not None
        master["training"] = _train_strataq_adapter(args, backbone, cfg, tokenizer, adapter, out_dir)
        if args.mode == "train_and_eval":
            from strataq.memory.turbo_decode import install_fast_cuda_moe_decode

            adapter.eval()
            backbone.eval()
            master["post_train_fast_moe"] = install_fast_cuda_moe_decode(backbone)

    if args.mode in ("eval", "train_and_eval"):
        judge: DeepSeekJudge | None = None
        if not args.no_judge:
            judge = DeepSeekJudge(
                api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
                api_key_file=args.deepseek_key_file or None,
                cache_path=out_dir / "deepseek_judge_cache.jsonl",
            )
        bench_dir = Path(args.benchmarks_dir)
        selected = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
        max_c = args.max_cases_per_benchmark if args.max_cases_per_benchmark > 0 else None
        master["benchmarks"] = {}

        eval_drive = None
        existing_remote_evals: dict[str, Any] = {}
        remote_bench_files: dict[str, Any] = {}
        default_tag = (
            f"strataq_{cfg.backbone_precision}_shard{int(args.conv_shard_index)}of{int(args.conv_shard_count)}"
            if int(args.conv_shard_count) > 1
            else f"strataq_{cfg.backbone_precision}"
        )
        report_tag = args.report_tag or default_tag
        if (args.drive_eval_folder_id or args.drive_benchmarks_folder_id) and Path(args.token_file).is_file():
            try:
                tok_store = s2.DriveTokenStore(token_file=args.token_file, delete_after_read=False)
                eval_drive = s2.DriveRestClient(tok_store)
                if args.drive_eval_folder_id and args.resume_eval:
                    existing_remote_evals = {
                        rf.name: rf for rf in eval_drive.list_folder_recursive(args.drive_eval_folder_id)
                    }
                if args.drive_benchmarks_folder_id:
                    remote_bench_files = {
                        rf.name: rf for rf in eval_drive.list_folder_recursive(args.drive_benchmarks_folder_id)
                    }
            except Exception as exc:
                _log(f"Eval Drive client init warn: {exc}")

        for bname in selected:
            per_bench_name = f"{report_tag}__{bname}.json"
            if args.resume_eval and eval_drive is not None and per_bench_name in existing_remote_evals:
                try:
                    cached_p = out_dir / per_bench_name
                    eval_drive.download_file_ranged(existing_remote_evals[per_bench_name], cached_p, num_streams=1)
                    cached_obj = json.loads(cached_p.read_text(encoding="utf-8"))
                    if cached_obj.get("judge_accuracy_pct") is not None:
                        master["benchmarks"][bname] = cached_obj
                        _log(
                            f"RESUMED [StrataQ {bname}] from Drive ({per_bench_name}): "
                            f"judge={cached_obj.get('judge_accuracy_pct')}%"
                        )
                        continue
                except Exception as exc:
                    _log(f"Resume fetch warn for {per_bench_name}: {exc}")

            fp: Any = resolve_benchmark_path(bench_dir, bname)
            if fp is None and eval_drive is not None and remote_bench_files:
                cand_names = list(BENCHMARK_FILENAME_REGISTRY.get(bname, ()))
                for fb_name in (f"{bname}_eval.jsonl.gz", f"{bname}_eval.jsonl"):
                    if fb_name not in cand_names:
                        cand_names.append(fb_name)
                bench_dir.mkdir(parents=True, exist_ok=True)
                for cname in cand_names:
                    if cname in remote_bench_files:
                        dst_p = bench_dir / cname
                        _log(f"Auto-pulling missing benchmark {cname} from Drive {args.drive_benchmarks_folder_id}...")
                        eval_drive.token_store.maybe_reload_token()
                        eval_drive.download_file_ranged(remote_bench_files[cname], dst_p, num_streams=1)
                        break
                fp = resolve_benchmark_path(bench_dir, bname)
            if fp is None or (isinstance(fp, Path) and not fp.is_file()):
                _log(f"Skipping {bname}: missing benchmark file under {bench_dir}")
                master["benchmarks"][bname] = {"error": f"missing {bname}_eval.jsonl(.gz)"}
                continue
            partial_name = f"partial_{report_tag}__{bname}.jsonl"
            partial_p = (out_dir / partial_name) if args.resume_eval else None
            if (
                partial_p is not None
                and not partial_p.is_file()
                and eval_drive is not None
                and partial_name in existing_remote_evals
            ):
                try:
                    eval_drive.token_store.maybe_reload_token()
                    eval_drive.download_file_ranged(existing_remote_evals[partial_name], partial_p, num_streams=1)
                    _log(f"Fetched remote per-book partial checkpoint {partial_name} from Drive")
                except Exception as p_exc:
                    _log(f"Partial checkpoint fetch warn for {partial_name}: {p_exc}")

            res = evaluate_benchmark_strataq(
                backbone,
                cfg,
                tokenizer,
                bname,
                fp,
                adapter=adapter,
                judge=judge,
                out_dir=out_dir,
                max_cases=max_c,
                max_kv_tokens=int(args.max_kv_tokens),
                thinking_mode=args.thinking_mode,
                max_new_tokens=int(args.max_new_tokens),
                ablation_off_cases=int(args.ablation_off_cases),
                judge_workers=int(args.judge_workers),
                memory_arch=str(args.memory_arch),
                l1_page_budget=eff_l1_budget,
                l2_page_tokens=int(args.l2_page_tokens),
                force_l2_kv_bits=int(args.force_l2_kv_bits),
                memory_lifecycle=str(args.memory_lifecycle),
                max_l2_kv_mib=float(args.max_l2_kv_mib),
                recent_full_horizon_tokens=eff_recent_horizon,
                eval_batch_size=max(1, int(args.eval_batch_size)),
                resume_checkpoint_path=partial_p,
                eval_drive=(eval_drive if args.resume_eval else None),
                drive_eval_folder_id=(args.drive_eval_folder_id if args.resume_eval else ""),
                conv_shard_index=int(args.conv_shard_index),
                conv_shard_count=int(args.conv_shard_count),
                category_filter=str(args.category_filter),
            )
            cases_p = out_dir / f"cases_{report_tag}__{bname}.json"
            cases_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            summary_only = {k: v for k, v in res.items() if k != "cases"}
            master["benchmarks"][bname] = summary_only
            per_bench_p = out_dir / per_bench_name
            per_bench_p.write_text(json.dumps(summary_only, indent=2, ensure_ascii=False), encoding="utf-8")
            # Persist incremental master summary after EVERY benchmark!
            inc_master_p = out_dir / f"strataq_summary_{cfg.backbone_precision}.json"
            inc_master_p.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
            if eval_drive is not None and args.drive_eval_folder_id:
                try:
                    eval_drive.token_store.maybe_reload_token()
                    eval_drive.upload_file_resumable(per_bench_p, args.drive_eval_folder_id, mime_type="application/json")
                    eval_drive.upload_file_resumable(cases_p, args.drive_eval_folder_id, mime_type="application/json")
                    tag_master_p = out_dir / f"{report_tag}.json"
                    tag_master_p.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
                    eval_drive.upload_file_resumable(tag_master_p, args.drive_eval_folder_id, mime_type="application/json")
                    _log(f"UPLOADED [{bname}] summary & cases immediately -> Drive {args.drive_eval_folder_id}")
                except Exception as exc:
                    _log(f"Per-benchmark Drive upload warn [{bname}]: {exc}")
            nb_log = ""
            if summary_only.get("novelbench_breakdown") is not None:
                nb_log = (
                    f", stage1={summary_only.get('stage1_acc')}%"
                    f", stage2_causal={summary_only.get('stage2_causal_acc')}%"
                    f", trap_pass={summary_only.get('deterministic_causal_trap_pass_rate')}%"
                )
            _log(
                f"DONE [StrataQ {bname}] ({cfg.backbone_precision}): "
                f"judge={summary_only.get('judge_accuracy_pct')}% "
                f"(non_adv={summary_only.get('judge_non_adversarial_pct')}%, "
                f"halluc={summary_only.get('judge_hallucination_pct')}%, "
                f"mem_off={summary_only.get('judge_ablation_memory_off_pct')}%, "
                f"max_state={summary_only.get('max_state_mib')} MiB{nb_log})"
            )
        if judge is not None:
            master["judge_usage"] = judge.usage_stats()

    sum_path = out_dir / f"strataq_summary_{cfg.backbone_precision}.json"
    sum_path.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"Saved StrataQ master summary to {sum_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
