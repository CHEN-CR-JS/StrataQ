"""Unit tests for Milestone M4: evaluation metrics, benchmarks, profiler runner, and unified CLI."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

from strataq.config import StrataQConfig
from strataq.eval import (
    build_smoke_benchmark_suite,
    exact_match,
    profile_efficiency,
    run_ablation_study,
    run_evaluation,
    run_memory_benchmarks,
    score_abstention,
    score_rule_application,
    score_update_tracking,
    summarize_eval_report,
    token_f1,
)
from strataq.snapshot import compute_snapshot_identity, save_memory_snapshot

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONPATH": str(REPO_ROOT / "src"),
    }
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return subprocess.run(
        [sys.executable, "-m", "strataq", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_metrics_scorers_and_regression_summary() -> None:
    assert exact_match("  Kitten, Named: MEMMY!! ", "kitten named memmy") == 1.0
    assert exact_match("", "") == 1.0
    assert exact_match("", "memmy") == 0.0
    assert math.isclose(token_f1("alpha beta gamma epsilon", "alpha beta delta"), 4.0 / 7.0)
    assert math.isclose(token_f1("Kitten, MEMMY!", "kitten named memmy"), 0.8)

    assert score_abstention("I don't know.", should_abstain=True) == 1.0
    assert (
        score_abstention(
            "No emergency contact phone number was provided in prior turns.",
            should_abstain=True,
        )
        == 1.0
    )
    assert score_abstention("The secret code is 42.", should_abstain=True) == 0.0
    assert score_abstention("I don't know.", should_abstain=False, reference="Memmy") == 0.0
    assert score_abstention("The kitten is named Memmy.", should_abstain=False, reference="Memmy") == 1.0

    assert score_update_tracking("Located in Tokyo.", "Tokyo", "London") == 1.0
    assert score_update_tracking("Located in London.", "Tokyo", "London") == 0.0
    assert 0.0 <= score_update_tracking("London and Tokyo", "Tokyo", "London") < 1.0

    assert score_rule_application("MEMT_CODE_42", "MEMT_CODE_42", forbidden="FORBIDDEN") == 1.0
    assert score_rule_application("FORBIDDEN", "MEMT_CODE_42", forbidden="FORBIDDEN") == 0.0
    assert score_rule_application("MEMT_CODE_42 FORBIDDEN", "MEMT_CODE_42", forbidden="FORBIDDEN") < 1.0

    empty_sum = summarize_eval_report([])
    assert empty_sum.total_samples == 0 and empty_sum.overall_score == 0.0

    res = [
        {"category": "fact_recall", "score": 0.5},
        {"category": "state_update", "score": 1.0},
    ]
    base = [
        {"category": "fact_recall", "score": 1.0},
        {"category": "state_update", "score": 1.0},
    ]
    cmp_sum = summarize_eval_report(res, baseline_results=base)
    assert cmp_sum.has_regression is True
    assert cmp_sum.regression_delta is not None and math.isclose(cmp_sum.regression_delta, -0.25)


def test_smoke_suite_ablation_and_efficiency_profiler(tmp_path: Path) -> None:
    suite = build_smoke_benchmark_suite()
    assert any("kitten named memmy" in " ".join(c.history_chunks).lower() for c in suite)
    results, summary = run_memory_benchmarks(suite, lambda c: c.expected_answer)
    assert len(results) == len(suite) and summary.overall_score == 1.0

    ablation = run_ablation_study(
        suite,
        predict_with_memory=lambda c: c.expected_answer,
        predict_without_memory=lambda c: "",
    )
    assert ablation.memory_gain > 0.5

    cfg = StrataQConfig()
    prof = profile_efficiency(cfg, dry_run=True)
    assert prof.state_bytes_fp32 == 41_943_040
    assert math.isclose(prof.state_mib, 40.0)
    assert prof.ttft_ms > 0.0 and prof.commit_latency_ms > 0.0

    out_json = tmp_path / "eval.json"
    rep = run_evaluation(cfg, dry_run=True, output_path=out_json)
    assert out_json.is_file() and rep["state_bytes_fp32"] == 41_943_040


def test_unified_cli_subcommands_end_to_end(tmp_path: Path) -> None:
    cfg_path = REPO_ROOT / "configs" / "qwen4_35b_a3b_strataq.json"
    tiny_cfg_path = REPO_ROOT / "configs" / "qwen4_tiny_synthetic_strataq.json"

    r_val = _run_cli(["validate-config", "--config", str(cfg_path), "--strict"], tmp_path)
    assert r_val.returncode == 0, r_val.stderr
    assert json.loads(r_val.stdout)["valid"] is True

    r_plan = _run_cli(
        ["plan-resources", "--config", str(cfg_path), "--gpu", "G4_96GB", "--mode", "train", "--json"],
        tmp_path,
    )
    assert r_plan.returncode == 0, r_plan.stderr
    assert json.loads(r_plan.stdout)["feasible"] is True

    data_out = tmp_path / "data.jsonl"
    r_data = _run_cli(
        ["prepare-data", "--output", str(data_out), "--num-samples", "10", "--seed", "42"],
        tmp_path,
    )
    assert r_data.returncode == 0 and data_out.is_file()

    r_tr = _run_cli(
        ["train", "--config", str(cfg_path), "--stage", "cpt", "--dry-run", "--output-dir", str(tmp_path / "tr")],
        tmp_path,
    )
    assert r_tr.returncode == 0 and json.loads(r_tr.stdout)["trainable_params"] == 450_931_360

    eval_out = tmp_path / "eval_out.json"
    r_ev = _run_cli(
        ["eval", "--config", str(cfg_path), "--dry-run", "--output", str(eval_out)],
        tmp_path,
    )
    assert r_ev.returncode == 0 and eval_out.is_file()

    tiny_cfg = StrataQConfig.from_json_file(tiny_cfg_path)
    ident = compute_snapshot_identity(tiny_cfg)
    snap = tmp_path / "snap.safetensors"
    save_memory_snapshot(snap, {}, ident)
    r_snap = _run_cli(["inspect-snapshot", "--path", str(snap), "--expected-identity", ident], tmp_path)
    assert r_snap.returncode == 0
    r_snap_bad = _run_cli(["inspect-snapshot", "--path", str(snap), "--expected-identity", "0" * 64], tmp_path)
    assert r_snap_bad.returncode != 0

    r_nb = _run_cli(["build-notebooks", "--output-dir", str(tmp_path / "nbs"), "--verify"], tmp_path)
    assert r_nb.returncode == 0

    r_drv = _run_cli(["sync-drive", "--action", "status", "--dry-run"], tmp_path)
    assert r_drv.returncode == 0 and json.loads(r_drv.stdout)["dry_run"] is True

    r_bad = _run_cli(["unknown-subcommand"], tmp_path)
    assert r_bad.returncode != 0 and "Traceback" not in r_bad.stderr
