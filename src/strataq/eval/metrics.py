"""Pure-Python parametric memory evaluation scorers and baseline regression aggregator.

Covers exact match, multiset token F1, abstention accuracy, state-update tracking,
persistent rule application, and structured evaluation report aggregation with
baseline regression delta analysis.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

_PUNCT_RE: Final[re.Pattern[str]] = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE: Final[re.Pattern[str]] = re.compile(r"\s+")

ABSTENTION_CUES: Final[tuple[str, ...]] = (
    "i don't know",
    "i do not know",
    "don't know",
    "do not know",
    "cannot answer",
    "can't answer",
    "cannot determine",
    "can't determine",
    "not provided",
    "not mentioned",
    "not specified",
    "not available",
    "no information",
    "no details",
    "insufficient information",
    "enough information",
    "unknown",
    "unmentioned",
    "unavailable",
    "unable to answer",
    "abstain",
)


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace deterministically."""
    if not isinstance(text, str):
        raise ValueError(f"Expected string input, got {type(text).__name__}")
    no_punct = _PUNCT_RE.sub(" ", text.lower())
    return _WS_RE.sub(" ", no_punct).strip()


def _tokenize(text: str) -> list[str]:
    norm = normalize_text(text)
    return norm.split() if norm else []


def exact_match(prediction: str, reference: str) -> float:
    """Normalized exact match score (`1.0` if normalized strings match, else `0.0`)."""
    return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """Symmetric multiset token-level F1 score in `[0.0, 1.0]`."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_toks)
    recall = common / len(ref_toks)
    return (2.0 * precision * recall) / (precision + recall)


_ABSTENTION_NO_RE: Final[re.Pattern[str]] = re.compile(
    r"\bno\b[^.?!]{0,80}\b(?:provided|mentioned|given|specified|recorded|found|available)\b"
)


def _contains_abstention_cue(text: str) -> bool:
    lowered = _WS_RE.sub(" ", text.lower()).strip()
    if not lowered:
        return False
    if _ABSTENTION_NO_RE.search(lowered) is not None:
        return True
    norm = normalize_text(text)
    for cue in ABSTENTION_CUES:
        if cue in lowered or normalize_text(cue) in norm:
            return True
    return False


def _contains_phrase(text: str, phrase: str) -> bool:
    norm_text = normalize_text(text)
    norm_phrase = normalize_text(phrase)
    if not norm_phrase:
        return False
    return f" {norm_phrase} " in f" {norm_text} "


def score_abstention(
    prediction: str,
    should_abstain: bool = True,
    reference: str | None = None,
) -> float:
    """Score abstention correctness, penalizing both hallucinations and false refusals."""
    if not isinstance(prediction, str):
        raise ValueError(f"prediction must be str, got {type(prediction).__name__}")
    if not isinstance(should_abstain, bool):
        raise ValueError(f"should_abstain must be bool, got {should_abstain!r}")

    abstained = _contains_abstention_cue(prediction)
    if should_abstain:
        return 1.0 if abstained else 0.0

    # Answerable case: abstaining or empty output is penalized.
    if abstained or not normalize_text(prediction):
        return 0.0
    if reference is not None and normalize_text(reference):
        if _contains_phrase(prediction, reference) or token_f1(prediction, reference) > 0.0:
            return 1.0
        return 0.0
    return 1.0


def score_update_tracking(
    prediction: str,
    updated_fact: str,
    outdated_fact: str | Sequence[str],
) -> float:
    """Score temporal state-update tracking (`1.0` updated-only, `<1.0` mixed, `0.0` stale/missing)."""
    if not isinstance(prediction, str):
        raise ValueError(f"prediction must be str, got {type(prediction).__name__}")
    if not isinstance(updated_fact, str) or not normalize_text(updated_fact):
        raise ValueError(f"updated_fact must be a non-empty string, got {updated_fact!r}")

    if isinstance(outdated_fact, str):
        stale_items = [outdated_fact] if normalize_text(outdated_fact) else []
    elif isinstance(outdated_fact, Sequence):
        stale_items = [str(x) for x in outdated_fact if normalize_text(str(x))]
    else:
        raise ValueError(
            f"outdated_fact must be str or sequence of str, got {type(outdated_fact).__name__}"
        )

    has_updated = _contains_phrase(prediction, updated_fact)
    has_stale = any(_contains_phrase(prediction, item) for item in stale_items)

    if has_updated and not has_stale:
        return 1.0
    if has_updated and has_stale:
        return 0.5
    return 0.0


def score_rule_application(
    prediction: str,
    required: str | Sequence[str] | None = None,
    *,
    forbidden: str | Sequence[str] | None = None,
    predicate: Callable[[str], bool] | None = None,
    case_sensitive: bool = True,
) -> float:
    """Score adherence to persistent user rules via required/forbidden clauses or predicate."""
    if not isinstance(prediction, str):
        raise ValueError(f"prediction must be str, got {type(prediction).__name__}")
    if predicate is not None:
        return 1.0 if bool(predicate(prediction)) else 0.0

    req_list: list[str]
    if required is None:
        req_list = []
    elif isinstance(required, str):
        req_list = [required]
    elif isinstance(required, Sequence):
        req_list = [str(x) for x in required]
    else:
        raise ValueError(f"required must be str, sequence, or None, got {type(required).__name__}")

    forb_list: list[str]
    if forbidden is None:
        forb_list = []
    elif isinstance(forbidden, str):
        forb_list = [forbidden]
    elif isinstance(forbidden, Sequence):
        forb_list = [str(x) for x in forbidden]
    else:
        raise ValueError(
            f"forbidden must be str, sequence, or None, got {type(forbidden).__name__}"
        )

    hay = prediction if case_sensitive else prediction.lower()
    req_checks = [(r if case_sensitive else r.lower()) in hay for r in req_list]
    forb_violations = [(f if case_sensitive else f.lower()) in hay for f in forb_list]

    req_ok = all(req_checks) if req_checks else True
    forb_ok = not any(forb_violations)

    if req_ok and forb_ok:
        return 1.0
    if req_ok and not forb_ok:
        return 0.5
    return 0.0


def _extract_result_score(row: Mapping[str, Any]) -> float:
    for key in ("score", "exact_match", "token_f1", "accuracy"):
        if key in row and row[key] is not None:
            val = float(row[key])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite score {val!r} in evaluation result row")
            return val
    if "passed" in row:
        return 1.0 if bool(row["passed"]) else 0.0
    raise ValueError(f"Evaluation result row missing numeric score: {row!r}")


def _aggregate_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[int, float, dict[str, float]]:
    if not rows:
        return 0, 0.0, {}
    total = 0.0
    cat_sums: dict[str, float] = {}
    cat_counts: dict[str, int] = {}
    for row in rows:
        sc = _extract_result_score(row)
        total += sc
        cat = str(row.get("category", "general"))
        cat_sums[cat] = cat_sums.get(cat, 0.0) + sc
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
    by_cat = {cat: cat_sums[cat] / cat_counts[cat] for cat in sorted(cat_sums)}
    return len(rows), total / len(rows), by_cat


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated evaluation metrics with optional baseline regression deltas."""

    total_samples: int
    overall_score: float
    by_category: dict[str, float]
    baseline_overall_score: float | None = None
    regression_delta: float | None = None
    category_deltas: dict[str, float] | None = None
    has_regression: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "total_samples": self.total_samples,
            "overall_score": self.overall_score,
            "by_category": dict(self.by_category),
            "has_regression": self.has_regression,
        }
        if self.baseline_overall_score is not None:
            out["baseline_overall_score"] = self.baseline_overall_score
        if self.regression_delta is not None:
            out["regression_delta"] = self.regression_delta
        if self.category_deltas is not None:
            out["category_deltas"] = dict(self.category_deltas)
        return out


def summarize_eval_report(
    results: Sequence[Mapping[str, Any]],
    baseline_results: Sequence[Mapping[str, Any]] | None = None,
) -> EvalSummary:
    """Aggregate per-sample evaluation results and compute optional baseline deltas."""
    count, overall, by_cat = _aggregate_rows(results)

    if baseline_results is None or len(baseline_results) == 0:
        return EvalSummary(
            total_samples=count,
            overall_score=overall,
            by_category=by_cat,
            baseline_overall_score=None,
            regression_delta=None,
            category_deltas=None,
            has_regression=False,
        )

    _, base_overall, base_by_cat = _aggregate_rows(baseline_results)
    delta = overall - base_overall
    cat_deltas = {
        cat: by_cat[cat] - base_by_cat[cat]
        for cat in sorted(set(by_cat) & set(base_by_cat))
    }
    has_reg = (delta < -1e-9) or any(d < -1e-9 for d in cat_deltas.values())
    return EvalSummary(
        total_samples=count,
        overall_score=overall,
        by_category=by_cat,
        baseline_overall_score=base_overall,
        regression_delta=delta,
        category_deltas=cat_deltas,
        has_regression=has_reg,
    )
