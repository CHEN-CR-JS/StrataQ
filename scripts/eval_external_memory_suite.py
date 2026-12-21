#!/usr/bin/env python3
"""Unified 5-Benchmark Dual-Precision (FP8 & BF16) + DeepSeek-Flash Judge StrataQ Evaluator.

Clean-room MIT implementation crediting MemT-1.0 (``arXiv:2610.26825v3``, ``MemTensor/MemT-1.0``).
Evaluates any StrataQ (or legacy MemT-v1 / MemT-v2) checkpoint on Qwen4-35B-A3B (FP8 or BF16) across all 5
official external memory benchmarks reported by Hindsight, MemOS, OpenViking, and Honcho:
  - LoCoMo
  - LongMemEval-S
  - PersonaMem v2
  - HaluMem
  - BEAM

Key engineering features:
1. **Zero-Leakage Parametric Evaluation**: Conversation histories are committed strictly into
   the neural memory state (``M_fast`` + optional ``M_hopfield``), raw history text is completely
   cleared, and queries execute purely from the compressed memory tensor state.
2. **Conversation-Grouped Commit-Once Acceleration**: Groups all QA pairs sharing the same
   ``conversation_id`` so each multi-session haystack is committed ONCE and queried N times
   (up to 150x faster on LoCoMo / HaluMem / BEAM!).
3. **Optional Multi-Hop ``<think>`` Readout**: Enables Qwen4 native thinking mode on multi-hop
   and temporal arithmetic categories so the model performs iterative multi-hop reads against
   the frozen parametric memory matrix.
4. **Dual Metrics**: Reports BOTH deterministic rules (Contains / Token-F1 / Abstention) AND
   independent third-party ``DeepSeekJudge(model="deepseek-flash")`` accuracy, plus side-by-side
   comparison against published Hindsight / MemOS / Honcho / OpenViking baselines!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import OrderedDict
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
    EXTERNAL_BENCHMARK_NAMES,
    ExternalMemoryCase,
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
import stage2_real_qwen4_train as s2  # noqa: E402

MemTQwen4Config = StrataQConfig


def _log(msg: str) -> None:
    sys.stderr.write(f"[ext_eval {time.strftime('%H:%M:%S', time.gmtime())}Z] {msg}\n")
    sys.stderr.flush()


def _should_use_thinking(case: ExternalMemoryCase, mode: str) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    cat = case.category.lower()
    return any(k in cat for k in ("multi", "temporal", "time", "update", "reason", "hop"))


def _commit_sessions_into_memory(
    model: Any,
    tokenizer: Any,
    case: ExternalMemoryCase,
    *,
    input_device: Any,
    chunk_tokens: int = 2048,
    window_steps: int = 1,
    torch_mod: Any,
) -> tuple[dict[int, Any], int, float]:
    """Commit all sessions of a conversation sequentially into neural memory state."""
    t0 = time.monotonic()
    states: dict[int, Any] | None = None
    total_tokens = 0
    with torch_mod.no_grad():
        for sess in case.sessions:
            toks = tokenizer.encode(sess.text)
            if not toks:
                continue
            if toks[-1] != tokenizer.eos_token_id:
                toks = [*toks, tokenizer.eos_token_id]
            for start in range(0, len(toks), chunk_tokens):
                sub = toks[start : start + chunk_tokens]
                c_tensor = torch_mod.tensor([sub], dtype=torch_mod.long, device=input_device)
                total_tokens += len(sub)
                states = model.commit_memory_states(
                    c_tensor,
                    states=states,
                    window_steps=window_steps,
                    read_during_commit=False,
                )
    assert states is not None
    return states, total_tokens, (time.monotonic() - t0) * 1000.0


def _clean_query_text(raw: str) -> str:
    txt = str(raw or "").strip()
    if txt.startswith("{") and ("'content'" in txt or '"content"' in txt):
        import ast
        try:
            obj = json.loads(txt)
        except Exception:
            try:
                obj = ast.literal_eval(txt)
            except Exception:
                obj = None
        if isinstance(obj, Mapping) and obj.get("content"):
            return str(obj["content"]).strip()
    return txt


def _generate_answer(
    model: Any,
    cfg: MemTQwen4Config,
    tokenizer: Any,
    query: str,
    *,
    states: Mapping[int, Any] | None,
    memory_read: bool,
    input_device: Any,
    use_thinking: bool,
    max_new_tokens: int,
    torch_mod: Any,
) -> tuple[str, float]:
    eos_ids = list(cfg.backbone.eos_token_id) if cfg.backbone.eos_token_id else [248046, 248044]
    clean_q = _clean_query_text(query)
    prompt = tokenizer.chat_adapter.format_messages(
        [{"role": "user", "content": clean_q}],
        reasoning_effort="low" if use_thinking else "off",
        add_generation_prompt=True,
    )
    prompt_ids = torch_mod.tensor([tokenizer.encode(prompt)], dtype=torch_mod.long, device=input_device)
    eff_max = max(max_new_tokens, 256) if use_thinking else max_new_tokens
    pad_id = int(cfg.backbone.pad_token_id) if cfg.backbone.pad_token_id is not None else eos_ids[0]
    t0 = time.monotonic()
    gen_ids: list[int] | None = None
    if hasattr(model, "generate"):
        try:
            with torch_mod.no_grad():
                out_ids = model.generate(
                    input_ids=prompt_ids,
                    memory_states=states if memory_read else None,
                    memory_read=memory_read,
                    max_new_tokens=eff_max,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                )
            gen_ids = [int(x) for x in out_ids[0, prompt_ids.shape[1] :].tolist()]
            ttft_ms = (time.monotonic() - t0) * 1000.0
        except Exception:
            gen_ids = None
    if gen_ids is None:
        gen_ids, ttft_ms, _ = s2._greedy_generate_with_ttft(
            model,
            prompt_ids,
            memory_states=states if memory_read else None,
            memory_read=memory_read,
            eos_token_ids=eos_ids,
            max_new_tokens=eff_max,
            torch_mod=torch_mod,
        )
    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    parsed = tokenizer.chat_adapter.parse_response(raw_text)
    return parsed.content.strip(), ttft_ms


def _stratified_select_cases(
    cases: list[ExternalMemoryCase],
    max_cases: int | None,
) -> list[ExternalMemoryCase]:
    """Deterministically select up to ``max_cases`` balanced across categories (preserving conv grouping)."""
    if max_cases is None or max_cases <= 0 or len(cases) <= max_cases:
        return cases
    by_cat: OrderedDict[str, list[ExternalMemoryCase]] = OrderedDict()
    for c in cases:
        by_cat.setdefault(c.category, []).append(c)
    selected: list[ExternalMemoryCase] = []
    # Round-robin pick across categories using evenly spaced indices inside each category
    n_cats = len(by_cat)
    quotas: dict[str, int] = {cat: max_cases // n_cats for cat in by_cat}
    rem = max_cases - sum(quotas.values())
    for cat in list(by_cat.keys())[:rem]:
        quotas[cat] += 1
    for cat, items in by_cat.items():
        q = min(quotas[cat], len(items))
        if q <= 0:
            continue
        if q >= len(items):
            selected.extend(items)
        else:
            step = len(items) / float(q)
            selected.extend(items[int(i * step)] for i in range(q))
    # Fill any remaining budget if some categories were smaller than their quota
    if len(selected) < max_cases:
        seen_ids = {c.case_id for c in selected}
        for c in cases:
            if c.case_id not in seen_ids:
                selected.append(c)
                seen_ids.add(c.case_id)
                if len(selected) >= max_cases:
                    break
    return selected[:max_cases]


def evaluate_benchmark_file(
    model: Any,
    cfg: MemTQwen4Config,
    tokenizer: Any,
    bench_name: str,
    jsonl_path: Path,
    *,
    judge: DeepSeekJudge | None,
    max_cases: int | None = None,
    thinking_mode: str = "auto",
    max_new_tokens: int = 96,
    chunk_tokens: int = 2048,
    judge_workers: int = 8,
    run_ablation_off_limit: int = 0,
    torch_mod: Any,
) -> dict[str, Any]:
    """Run commit-once grouped evaluation on one external benchmark JSONL."""
    all_cases = load_external_cases_jsonl(jsonl_path, limit=None)
    cases = _stratified_select_cases(all_cases, max_cases)
    if not cases:
        return {"benchmark": bench_name, "num_cases": 0, "error": "empty benchmark file"}

    # Group by conversation_id to commit each haystack ONCE!
    grouped: OrderedDict[str, list[ExternalMemoryCase]] = OrderedDict()
    for c in cases:
        grouped.setdefault(c.conversation_id, []).append(c)

    input_device = s2._infer_input_device(model, torch_mod)
    rows: list[dict[str, Any]] = []
    judge_items: list[JudgeItem] = []
    t_bench0 = time.monotonic()

    for conv_i, (conv_id, conv_cases) in enumerate(grouped.items(), start=1):
        sess_holder = next((x for x in conv_cases if x.sessions), conv_cases[0])
        states, hist_tokens, commit_ms = _commit_sessions_into_memory(
            model,
            tokenizer,
            sess_holder,
            input_device=input_device,
            chunk_tokens=chunk_tokens,
            torch_mod=torch_mod,
        )
        # Measure actual session tensor state footprint on first conversation
        state_bytes = 0
        for st_val in states.values():
            nb = getattr(st_val, "nbytes", None)
            if nb is not None:
                state_bytes += int(nb() if callable(nb) else nb)
            elif hasattr(st_val, "numel"):
                state_bytes += int(st_val.numel() * st_val.element_size())

        for c in conv_cases:
            use_th = _should_use_thinking(c, thinking_mode)
            pred, ttft_ms = _generate_answer(
                model,
                cfg,
                tokenizer,
                c.query,
                states=states,
                memory_read=True,
                input_device=input_device,
                use_thinking=use_th,
                max_new_tokens=max_new_tokens,
                torch_mod=torch_mod,
            )
            det_contains = (
                s2._contains_fair_abstention_cue(pred)
                if c.should_abstain
                else s2._contains_answer_fair(pred, c.expected_answer)
            )
            det_f1 = token_f1(pred, c.expected_answer) if not c.should_abstain else (1.0 if det_contains else 0.0)

            pred_off = None
            if run_ablation_off_limit > 0 and len(rows) < run_ablation_off_limit:
                pred_off, _ = _generate_answer(
                    model,
                    cfg,
                    tokenizer,
                    c.query,
                    states=None,
                    memory_read=False,
                    input_device=input_device,
                    use_thinking=False,
                    max_new_tokens=max_new_tokens,
                    torch_mod=torch_mod,
                )

            row_entry: dict[str, Any] = {
                "case_id": c.case_id,
                "conversation_id": conv_id,
                "category": c.category,
                "should_abstain": c.should_abstain,
                "history_tokens": hist_tokens,
                "commit_ms": round(commit_ms, 1),
                "ttft_ms": round(ttft_ms, 1),
                "state_mib": round(state_bytes / (1024.0 * 1024.0), 2),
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
            judge_items.append(
                JudgeItem(
                    case_id=c.case_id,
                    benchmark=bench_name,
                    category=c.category,
                    question=c.query,
                    expected_answer=format_novelbench_judge_expected(c),
                    prediction=pred,
                    should_abstain=c.should_abstain,
                )
            )

        # Free conversation states cleanly before next haystack
        del states
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        if conv_i % 5 == 0 or conv_i == len(grouped):
            _log(
                f"[{bench_name}] conv {conv_i}/{len(grouped)} "
                f"({len(rows)}/{len(cases)} cases, hist={hist_tokens} tok, state={state_bytes/(1024**2):.1f} MiB)"
            )

    # Independent third-party DeepSeek-V4.1-Flash-1214 Judge scoring
    judge_acc = None
    hallucination_rate = None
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
        "num_cases": len(rows),
        "num_conversations": len(grouped),
        "judge_accuracy_pct": judge_acc,
        "judge_non_adversarial_pct": non_adv_judge,
        "judge_hallucination_pct": hallucination_rate,
        "judge_by_category_pct": by_cat_judge,
        "det_contains_pct": det_acc,
        "det_token_f1_pct": mean_f1,
        "competitor_baselines_pct": BENCHMARK_COMPETITOR_BASELINES.get(bench_name, {}),
        "mean_state_mib": round(sum(r["state_mib"] for r in rows) / len(rows), 2),
        "mean_ttft_ms": round(sum(r["ttft_ms"] for r in rows) / len(rows), 2),
        "elapsed_s": round(time.monotonic() - t_bench0, 1),
        "cases": rows,
    }
    if nb_breakdown is not None:
        result_payload["stage1_acc"] = nb_breakdown["stage1_acc"]
        result_payload["stage2_causal_acc"] = nb_breakdown["stage2_causal_acc"]
        result_payload["deterministic_causal_trap_pass_rate"] = nb_breakdown["deterministic_causal_trap_pass_rate"]
        result_payload["novelbench_breakdown"] = nb_breakdown
    return result_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified 5-Benchmark Dual-Precision StrataQ Evaluator")
    parser.add_argument("--config", required=True, help="Path to StrataQConfig JSON (FP8 or BF16)")
    parser.add_argument("--weights-dir", required=True, help="Local directory with Qwen4-35B-A3B weights")
    parser.add_argument("--adapter-path", required=True, help="Path to adapter .safetensors")
    parser.add_argument("--benchmarks-dir", required=True, help="Directory with staged *_eval.jsonl files")
    parser.add_argument("--output-dir", required=True, help="Directory to write eval reports")
    parser.add_argument("--benchmarks", default=",".join(EXTERNAL_BENCHMARK_NAMES))
    parser.add_argument("--max-cases-per-benchmark", type=int, default=0, help="0 = full benchmark")
    parser.add_argument("--thinking-mode", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--deepseek-key-file", default="")
    parser.add_argument("--judge-workers", type=int, default=8)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()

    import torch

    cfg = StrataQConfig.from_json_file(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _log(
        f"Loading {cfg.backbone_repo_id} ({cfg.backbone_precision}, arch={cfg.strataq.memory_architecture}) "
        f"with adapter {args.adapter_path}..."
    )
    tokenizer = s2.build_stage2_tokenizer(cfg, Path(args.weights_dir), dry_run=False)
    model, _plan, load_stats = s2.load_real_qwen4_fp8_model(
        weights_dir=Path(args.weights_dir),
        cfg=cfg,
        resume_adapter_path=Path(args.adapter_path),
        enable_gradient_checkpointing=False,
    )
    model.eval()
    _log(
        f"Loaded model cleanly: precision={cfg.backbone_precision}, "
        f"gpu={load_stats.get('gpu_name')}, params={load_stats.get('trainable_params')}"
    )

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

    full_report: dict[str, Any] = {
        "backbone_repo_id": cfg.backbone_repo_id,
        "backbone_precision": cfg.backbone_precision,
        "memory_architecture": cfg.strataq.memory_architecture,
        "adapter_path": str(args.adapter_path),
        "thinking_mode": args.thinking_mode,
        "gpu": load_stats.get("gpu_name"),
        "benchmarks": {},
    }
    for bname in selected:
        fp = resolve_benchmark_path(bench_dir, bname)
        if fp is None or isinstance(fp, list) or not fp.is_file():
            _log(f"Skipping {bname}: missing benchmark file under {bench_dir}")
            full_report["benchmarks"][bname] = {"error": f"missing {bname}_eval.jsonl(.gz)"}
            continue
        res = evaluate_benchmark_file(
            model,
            cfg,
            tokenizer,
            bname,
            fp,
            judge=judge,
            max_cases=max_c,
            thinking_mode=args.thinking_mode,
            max_new_tokens=args.max_new_tokens,
            chunk_tokens=cfg.strataq.chunk_tokens,
            judge_workers=args.judge_workers,
            torch_mod=torch,
        )
        # Write per-benchmark detailed cases separately to keep master summary concise
        (out_dir / f"cases_{bname}_{cfg.backbone_precision}.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        summary_only = {k: v for k, v in res.items() if k != "cases"}
        full_report["benchmarks"][bname] = summary_only
        _log(
            f"DONE [{bname}] ({cfg.backbone_precision}): "
            f"judge={summary_only.get('judge_accuracy_pct')}% "
            f"(non_adv={summary_only.get('judge_non_adversarial_pct')}%, "
            f"halluc={summary_only.get('judge_hallucination_pct')}%, "
            f"det={summary_only.get('det_contains_pct')}%)"
        )

    if judge is not None:
        full_report["judge_usage"] = judge.usage_stats()

    summary_path = out_dir / f"external_5bench_summary_{cfg.backbone_precision}.json"
    summary_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"Saved master summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
