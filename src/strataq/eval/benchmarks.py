"""Structured parametric memory benchmark suites and ablation runner.

Includes the canonical MemT-1.0 smoke recall benchmark ("kitten named memmy"),
multi-turn commit/clear/recall, state-update tracking, persistent rule application,
abstention, long-doc QA, and `memory_read=True` vs `memory_read=False` ablation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from strataq.data.synthetic_datasets import generate_synthetic_memory_dataset
from strataq.eval.metrics import (
    EvalSummary,
    exact_match,
    score_abstention,
    score_rule_application,
    score_update_tracking,
    summarize_eval_report,
    token_f1,
)


@dataclass(frozen=True)
class BenchmarkCase:
    """Single structured parametric memory benchmark task."""

    case_id: str
    category: str
    history_chunks: tuple[str, ...]
    query: str
    expected_answer: str
    should_abstain: bool = False
    outdated_fact: str | None = None
    required_rule_token: str | None = None
    forbidden_rule_token: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "history_chunks": list(self.history_chunks),
            "query": self.query,
            "expected_answer": self.expected_answer,
            "should_abstain": self.should_abstain,
            "outdated_fact": self.outdated_fact,
            "required_rule_token": self.required_rule_token,
            "forbidden_rule_token": self.forbidden_rule_token,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BenchmarkResult:
    """Scored outcome for a single `BenchmarkCase`."""

    case_id: str
    category: str
    prediction: str
    expected_answer: str
    score: float
    exact_match: float
    token_f1: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "prediction": self.prediction,
            "expected_answer": self.expected_answer,
            "score": self.score,
            "exact_match": self.exact_match,
            "token_f1": self.token_f1,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class AblationReport:
    """Comparison of `memory_read=True` against `memory_read=False` ablation."""

    memory_enabled_summary: EvalSummary
    memory_disabled_summary: EvalSummary
    memory_gain: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_enabled": self.memory_enabled_summary.to_dict(),
            "memory_disabled": self.memory_disabled_summary.to_dict(),
            "memory_gain": self.memory_gain,
        }


SMOKE_BENCHMARK_CASES: Final[tuple[BenchmarkCase, ...]] = (
    BenchmarkCase(
        case_id="smoke_memmy_recall",
        category="fact_recall",
        history_chunks=(
            "User: Remember this for later — I adopted a small kitten named memmy last week.",
            "Assistant: I will remember that your kitten is named Memmy.",
        ),
        query="What is the name of my kitten?",
        expected_answer="Memmy",
        metadata={"canonical_smoke": True},
    ),
    BenchmarkCase(
        case_id="smoke_city_update",
        category="state_update",
        history_chunks=(
            "User: Our research office was originally in London.",
            "User: Update: we relocated the research office permanently from London to Tokyo.",
        ),
        query="Where is our research office currently located?",
        expected_answer="Tokyo",
        outdated_fact="London",
    ),
    BenchmarkCase(
        case_id="smoke_rule_prefix",
        category="rule_application",
        history_chunks=(
            "User: Persistent rule: always include [MEMT] and never write DEPRECATED.",
            "Assistant: Rule stored.",
        ),
        query="Confirm the active release codename.",
        expected_answer="[MEMT] Qwen4-MemT",
        required_rule_token="[MEMT]",
        forbidden_rule_token="DEPRECATED",
    ),
    BenchmarkCase(
        case_id="smoke_abstention",
        category="abstention",
        history_chunks=(
            "User: We discussed the 40 MiB FP32 state budget for Qwen4-35B-A3B.",
            "Assistant: Noted the 40 MiB budget.",
        ),
        query="What is the user's passport number?",
        expected_answer="I do not know because no passport number was provided.",
        should_abstain=True,
    ),
    BenchmarkCase(
        case_id="smoke_long_doc_qa",
        category="document_qa",
        history_chunks=(
            (
                "Engineering Spec: The Qwen4-35B-A3B MemT adapter attaches to all 10 QSA layers "
                "using 450,931,360 trainable parameters (~902 MB BF16) while maintaining an O(1) "
                "40 MiB FP32 session memory matrix across arbitrary conversation horizons."
            ),
        ),
        query="How large is the persistent FP32 session memory matrix?",
        expected_answer="40 MiB",
    ),
)


def build_smoke_benchmark_suite(
    *,
    extra_synthetic_samples: int = 0,
    seed: int = 42,
) -> list[BenchmarkCase]:
    """Return the canonical MemT smoke suite (including 'kitten named memmy') plus optional extras."""
    cases = list(SMOKE_BENCHMARK_CASES)
    if extra_synthetic_samples > 0:
        for sample in generate_synthetic_memory_dataset(extra_synthetic_samples, seed=seed):
            cases.append(
                BenchmarkCase(
                    case_id=sample.sample_id,
                    category=sample.category,
                    history_chunks=tuple(sample.history_chunks),
                    query=sample.query,
                    expected_answer=sample.expected_answer,
                    should_abstain=sample.should_abstain,
                    outdated_fact=sample.old_value,
                    metadata=dict(sample.metadata),
                )
            )
    return cases


def score_benchmark_case(case: BenchmarkCase, prediction: str) -> BenchmarkResult:
    """Score a single `BenchmarkCase` according to its category semantics."""
    em = exact_match(prediction, case.expected_answer)
    f1 = token_f1(prediction, case.expected_answer)

    if case.category == "abstention" or case.should_abstain:
        primary = score_abstention(
            prediction, should_abstain=case.should_abstain, reference=case.expected_answer
        )
    elif case.category == "state_update" and case.outdated_fact:
        primary = score_update_tracking(prediction, case.expected_answer, case.outdated_fact)
    elif case.category == "rule_application" and case.required_rule_token:
        primary = score_rule_application(
            prediction,
            case.required_rule_token,
            forbidden=case.forbidden_rule_token,
        )
    else:
        primary = max(em, f1)

    return BenchmarkResult(
        case_id=case.case_id,
        category=case.category,
        prediction=prediction,
        expected_answer=case.expected_answer,
        score=primary,
        exact_match=em,
        token_f1=f1,
        passed=primary >= 0.5,
    )


def run_memory_benchmarks(
    cases: Sequence[BenchmarkCase],
    predict_fn: Callable[[BenchmarkCase], str],
    *,
    baseline_results: Sequence[BenchmarkResult] | None = None,
) -> tuple[list[BenchmarkResult], EvalSummary]:
    """Evaluate `cases` via `predict_fn` and return per-case results + `EvalSummary`."""
    results = [score_benchmark_case(case, predict_fn(case)) for case in cases]
    base_rows = [r.to_dict() for r in baseline_results] if baseline_results is not None else None
    summary = summarize_eval_report([r.to_dict() for r in results], baseline_results=base_rows)
    return results, summary


def run_ablation_study(
    cases: Sequence[BenchmarkCase],
    *,
    predict_with_memory: Callable[[BenchmarkCase], str],
    predict_without_memory: Callable[[BenchmarkCase], str],
) -> AblationReport:
    """Compare `memory_read=True` against `memory_read=False` over identical benchmark cases."""
    without_res, without_sum = run_memory_benchmarks(cases, predict_without_memory)
    _, with_sum = run_memory_benchmarks(
        cases, predict_with_memory, baseline_results=without_res
    )
    gain = with_sum.overall_score - without_sum.overall_score
    return AblationReport(
        memory_enabled_summary=with_sum,
        memory_disabled_summary=without_sum,
        memory_gain=gain,
    )
