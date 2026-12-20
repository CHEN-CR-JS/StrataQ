"""Clean-room MIT evaluation harness, memory benchmarks, and efficiency profiler.

Pure Python 3.12 stdlib at import time (zero eager ML imports).
"""

from __future__ import annotations

from strataq.eval.benchmarks import (
    SMOKE_BENCHMARK_CASES,
    AblationReport,
    BenchmarkCase,
    BenchmarkResult,
    build_smoke_benchmark_suite,
    run_ablation_study,
    run_memory_benchmarks,
)
from strataq.eval.metrics import (
    ABSTENTION_CUES,
    EvalSummary,
    exact_match,
    normalize_text,
    score_abstention,
    score_rule_application,
    score_update_tracking,
    summarize_eval_report,
    token_f1,
)
from strataq.eval.runner import (
    EfficiencyProfile,
    EvalRunner,
    profile_efficiency,
    run_evaluation,
)

__all__ = [
    "ABSTENTION_CUES",
    "SMOKE_BENCHMARK_CASES",
    "AblationReport",
    "BenchmarkCase",
    "BenchmarkResult",
    "EfficiencyProfile",
    "EvalRunner",
    "EvalSummary",
    "build_smoke_benchmark_suite",
    "exact_match",
    "normalize_text",
    "profile_efficiency",
    "run_ablation_study",
    "run_evaluation",
    "run_memory_benchmarks",
    "score_abstention",
    "score_rule_application",
    "score_update_tracking",
    "summarize_eval_report",
    "token_f1",
]
