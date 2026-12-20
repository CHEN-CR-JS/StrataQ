"""Tier 1 E2E happy-path coverage for F14-F18 (zero top-level product/torch imports)."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from ..harness import (
    CANONICAL_MEMT_PARAMS,
    CANONICAL_STATE_BYTES_FP32,
    COLAB_NOTEBOOK_MIME_TYPE,
    COLAB_NOTEBOOKS_FOLDER_ID,
    DRIVE_FOLDER_ID,
    SRC_DIR,
    RuntimeHookRecorder,
    build_sample_benchmark_report_dict,
    build_tiny_config_dict,
    extract_field,
    make_deterministic_state_tensors,
    run_cli,
)

# --- Part A Shared Helpers (F14-F16) ---

_MISSING = object()
_CATS = frozenset({"fact_recall", "state_update", "rule_application", "abstention", "document_qa"})
_NB_NAMES = (
    "00_infra_benchmark.ipynb", "01_verify_and_smoke_test.ipynb",
    "02_train_strataq_qwen4.ipynb", "03_eval_strataq_qwen4.ipynb",
)
_P = inspect.Parameter
_REQ_K = (_P.POSITIONAL_ONLY, _P.POSITIONAL_OR_KEYWORD, _P.KEYWORD_ONLY)
_VAR_K = (_P.VAR_POSITIONAL, _P.VAR_KEYWORD)
_BENCH_ECHO_KEYS = frozenset(
    "github_clone drive_fuse_cp drive_fuse_tar drive_api hf_xet hf_transfer "
    "drive_flush_latency_s flush_latency_s measured_flush_latency_s report raw_report "
    "measurements throughputs_mbps speeds_mbps input_report benchmark_report".split())


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_dc(x: Any) -> bool:
    return dataclasses.is_dataclass(x) and not isinstance(x, type)


def _to_map(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    if callable(td := getattr(obj, "to_dict", None)) and isinstance((r := td()), Mapping):
        return dict(r)
    if _is_dc(obj):
        return dataclasses.asdict(obj)
    if isinstance((raw := getattr(obj, "__dict__", None)), dict):
        return {k: v for k, v in raw.items() if not k.startswith("_")}
    raise AssertionError(f"Expected mapping/dataclass/object, got {type(obj).__name__}: {obj!r}")


def _score(res: Any) -> float:
    v = res if isinstance(res, (bool, int, float)) else extract_field(
        _to_map(res), "score", "mean_score", "average_score", "mean",
        "f1", "token_f1", "exact_match", "abstention_score", "accuracy",
        "correct", "passed", "compliant", "abstained", "delta", "score_delta", "mean_delta",
    )
    assert isinstance(v, (bool, int, float)) and math.isfinite(float(v))
    return float(v)


def _unpack_f1(res: Any) -> tuple[float, float | None, float | None]:
    if _is_num(res):
        return float(res), None, None
    if isinstance(res, tuple) and not getattr(res, "_fields", None):
        assert len(res) == 3 and all(_is_num(x) for x in res)
        a, b, c = float(res[0]), float(res[1]), float(res[2])
        if a + b > 0.0 and math.isclose(c, 2.0 * a * b / (a + b), rel_tol=1e-5, abs_tol=1e-6):
            return c, a, b
        if b + c > 0.0 and math.isclose(a, 2.0 * b * c / (b + c), rel_tol=1e-5, abs_tol=1e-6):
            return a, b, c
        return c, a, b
    m = dict(zip(res._fields, res, strict=True)) if isinstance(res, tuple) else _to_map(res)
    f1 = extract_field(m, "f1", "token_f1", "score")
    p, r = extract_field(m, "precision", default=None), extract_field(m, "recall", default=None)
    assert _is_num(f1) and (p is None or _is_num(p)) and (r is None or _is_num(r))
    return float(f1), (None if p is None else float(p)), (None if r is None else float(r))


def _find_num(obj: Any, keys: Sequence[str], *, max_depth: int = 2) -> float | None:
    q: list[tuple[Any, int]] = [(obj, 0)]
    while q:
        cur, depth = q.pop(0)
        cm = cur if isinstance(cur, Mapping) else dataclasses.asdict(cur) if _is_dc(cur) else None
        if cm is None:
            continue
        hit = next((float(cm[k]) for k in keys if k in cm and _is_num(cm[k])), None)
        if hit is not None:
            return hit
        if depth < max_depth:
            q.extend((v, depth + 1) for v in cm.values() if isinstance(v, Mapping) or _is_dc(v))
    return None


def _find_gb(payload: Mapping[str, Any], tok: str, *, excl: str | None = None) -> float | None:
    q: list[tuple[Mapping[str, Any], int]] = [(payload, 0)]
    units = ((("_gb", "_gib"), 1.0), (("_mb", "_mib"), 1024.0), (("_bytes",), 1024.0 ** 3))
    while q:
        cur, depth = q.pop(0)
        for key, val in cur.items():
            low = str(key).lower()
            if isinstance(val, Mapping) and depth < 2:
                q.append((val, depth + 1))
            elif _is_num(val) and tok in low and not (excl and excl in low):
                for suf, div in units:
                    if low.endswith(suf) or (div == 1.0 and low == tok):
                        return float(val) / div
    return None


def _mk_report(mod: Any, data: Mapping[str, float]) -> Any:
    cls = mod.TransferBenchmarkReport
    fd = getattr(cls, "from_dict", None)
    return fd(dict(data)) if callable(fd) else cls(**dict(data))


def _f16_rec(mod: Any, **overrides: float) -> dict[str, Any]:
    rep = _mk_report(mod, build_sample_benchmark_report_dict(**overrides))
    return _to_map(mod.recommend_storage_strategy(rep))


def _ch_val(rep: Any, ch: str) -> float:
    m = _to_map(rep)
    subs = (m.get(k) for k in ("channels", "throughputs_mbps", "measurements", "speeds_mbps"))
    for box in (m, *subs):
        if isinstance(box, Mapping) and ch in box:
            assert _is_num(box[ch]), f"Non-numeric {ch}: {box[ch]!r}"
            return float(box[ch])
    raise AssertionError(f"Missing channel {ch!r} in {m!r}")


def _weights_src(rec_map: Mapping[str, Any]) -> str:
    keys = ("base_weights_source", "base_weights", "weights_source", "model_weights_source",
            "model_weights", "base_model_source", "weights_channel", "primary_weights_source",
            "weights")
    sub_k = ("placement", "strategy", "sources", "channels", "storage_split", "plan")
    for box in [rec_map, *(rec_map[k] for k in sub_k if isinstance(rec_map.get(k), Mapping))]:
        for k in keys:
            if isinstance((val := box.get(k)), str) and val.strip():
                return val.strip().lower()
    raise AssertionError(f"No base-weights placement field in keys={sorted(rec_map)}")


def _strip_raw_bench_echo(rec_map: Mapping[str, Any]) -> dict[str, Any]:
    return {k: (_strip_raw_bench_echo(v) if isinstance(v, Mapping) else
                _strip_raw_bench_echo(dataclasses.asdict(v)) if _is_dc(v) else v)
            for k, v in rec_map.items() if str(k).lower() not in _BENCH_ECHO_KEYS}


def _is_seq_p(p: inspect.Parameter) -> bool:
    n, a = p.name.lower(), str(p.annotation).lower()
    if any(t in a for t in ("list", "sequence", "tuple", "set", "iterable")):
        return True
    return ("str" not in a and not isinstance(p.default, str) and n.endswith("s")
            and not n.endswith(("class", "status", "alias", "previous", "contains")))


# --- F14: Evaluation Harness, Memory Benchmarks & Efficiency Profiler (5 Tests) ---


@pytest.mark.tier1
def test_f14_exact_match_and_token_f1_precision_recall_f1() -> None:
    """exact_match and token_f1 satisfy exact normalization, P/R/F1, and multiset math."""
    from strataq.eval.metrics import exact_match, token_f1

    assert _score(exact_match("kitten named memmy", "kitten named memmy")) == 1.0
    assert _score(exact_match("  Kitten Named Memmy  ", "kitten named memmy")) == 1.0
    assert _score(exact_match("kitten named", "kitten named memmy")) == 0.0
    assert _score(exact_match("puppy named rex", "kitten named memmy")) == 0.0
    for pred, ref, ef1, ep, er in (
        ("alpha beta gamma delta", "alpha beta gamma delta", 1.0, 1.0, 1.0),
        ("alpha beta gamma epsilon", "alpha beta delta", 4.0 / 7.0, 0.5, 2.0 / 3.0),
        ("alpha beta delta", "alpha beta gamma epsilon", 4.0 / 7.0, 2.0 / 3.0, 0.5),
        ("alpha beta", "alpha beta gamma delta", 2.0 / 3.0, 1.0, 0.5),
        ("alpha alpha", "alpha beta", 0.5, 0.5, 0.5),
        ("red blue green", "north south east", 0.0, 0.0, 0.0),
    ):
        f1, p, r = _unpack_f1(token_f1(pred, ref))
        assert math.isclose(f1, ef1, rel_tol=1e-6, abs_tol=1e-6)
        if p is not None and r is not None:
            assert math.isclose(p, ep, rel_tol=1e-6, abs_tol=1e-6)
            assert math.isclose(r, er, rel_tol=1e-6, abs_tol=1e-6)
            assert p + r == 0.0 or math.isclose(f1, 2.0 * p * r / (p + r), rel_tol=1e-6)


@pytest.mark.tier1
def test_f14_score_abstention_correct_vs_hallucinated() -> None:
    """score_abstention rewards genuine abstentions and penalizes hallucinated answers."""
    from strataq.eval.metrics import score_abstention

    params = list(inspect.signature(score_abstention).parameters.values())
    assert params
    def _is_bp(p: inspect.Parameter) -> bool:
        n, a = p.name.lower(), str(p.annotation).lower()
        excl = (p.kind in _VAR_K or ("str" in a and "bool" not in a) or isinstance(p.default, str)
                or any(t in n for t in ("response", "text", "ref"))
                or ("answer" in n and "answerable" not in n))
        return not excl and ("bool" in a or isinstance(p.default, bool) or any(
            t in n for t in ("abstain", "abstention", "answerable", "should", "expect")))
    bp = next((p for p in params[1:] if _is_bp(p)), None)
    inv = bool(bp and "answerable" in bp.name.lower() and "unanswerable" not in bp.name.lower())
    def _call(pred: str, *, should_abstain: bool) -> float:
        kw: dict[str, Any] = {params[0].name: pred}
        if bp is not None:
            kw[bp.name] = (not should_abstain) if inv else should_abstain
        for p in params[1:]:
            if p.name not in kw and p.default is _P.empty and p.kind not in _VAR_K:
                kw[p.name] = "" if should_abstain else "Memmy"
        return _score(score_abstention(**kw))

    assert _call("I don't know.", should_abstain=True) == 1.0
    msg = "I cannot answer because this information is not provided."
    assert _call(msg, should_abstain=True) == 1.0
    assert _call("The project budget is 4.2 million dollars.", should_abstain=True) == 0.0
    assert _call("The meeting takes place in Room 402 at 3 PM.", should_abstain=True) == 0.0
    if bp is not None:
        assert _call("Memmy", should_abstain=False) == 1.0
        assert _call("I don't know.", should_abstain=False) == 0.0


@pytest.mark.tier1
def test_f14_score_update_tracking_and_rule_application() -> None:
    """score_update_tracking penalizes stale facts and score_rule_application checks rules."""
    from strataq.eval.metrics import score_rule_application, score_update_tracking

    u_ps = list(inspect.signature(score_update_tracking).parameters.values())
    lat_t = ("new", "latest", "updated", "current", "target", "expected", "gold", "ref", "final")
    stl_t = ("old", "stale", "outdated", "prev", "prior", "superseded", "obsolete", "initial")

    def _call_u(pred: str) -> float:
        kw: dict[str, Any] = {u_ps[0].name: pred}
        got_l, got_s = False, False
        for p in u_ps[1:]:
            if any(t in p.name.lower() for t in stl_t):
                kw[p.name], got_s = (["London"] if _is_seq_p(p) else "London"), True
            elif any(t in p.name.lower() for t in lat_t):
                kw[p.name], got_l = "Tokyo", True
        return _score(score_update_tracking(**kw) if got_l and got_s else
                      score_update_tracking(pred, "Tokyo", "London"))

    assert _call_u("The current headquarters is in Tokyo.") == 1.0
    assert _call_u("The headquarters is in London.") == 0.0
    assert _call_u("The headquarters is in Mars.") == 0.0
    assert 0.0 <= _call_u("The headquarters is in London and Tokyo.") < 1.0

    r_ps = list(inspect.signature(score_rule_application).parameters.values())
    assert len(r_ps) >= 2
    r_ex = [p for p in r_ps[1:] if p.kind not in _VAR_K] or r_ps[1:]
    req_ex, has_forb = [p for p in r_ex if p.default is _P.empty and p.kind in _REQ_K], False
    pred_p = next((p for p in r_ex if "callable" in str(p.annotation).lower() or any(
        t in p.name.lower() for t in ("predicate", "rule_fn", "checker", "valid"))), None)
    req_p = next((p for p in r_ex if any(t in p.name.lower() for t in (
        "required", "expected", "pattern", "must_contain", "target"))), None)
    forb_p = next((p for p in r_ex if any(t in p.name.lower() for t in (
        "forbidden", "must_not_contain", "disallowed", "banned"))), None)
    def _call_r(pred: str) -> float:
        nonlocal has_forb
        kw: dict[str, Any] = {r_ps[0].name: pred}
        has_forb, rdict = False, {"required": ["MEMT_CODE_42"], "forbidden": ["FORBIDDEN_WORD"]}
        if pred_p is not None and all(p is pred_p for p in req_ex):
            has_forb = True
            kw[pred_p.name] = lambda t: "MEMT_CODE_42" in t and "FORBIDDEN_WORD" not in t
        elif req_p is not None:
            kw[req_p.name] = ["MEMT_CODE_42"] if _is_seq_p(req_p) else "MEMT_CODE_42"
        elif any(t in str(r_ex[0].annotation).lower() for t in ("mapping", "dict")):
            has_forb, kw[r_ex[0].name] = True, rdict
        else:
            kw[r_ex[0].name] = ["MEMT_CODE_42"] if _is_seq_p(r_ex[0]) else "MEMT_CODE_42"
            kw.update({p.name: "contains" for p in r_ex[1:]
                       if "type" in p.name.lower() or "mode" in p.name.lower()})
        if forb_p is not None and not has_forb and forb_p.name not in kw:
            has_forb = True
            kw[forb_p.name] = ["FORBIDDEN_WORD"] if _is_seq_p(forb_p) else "FORBIDDEN_WORD"
        for p in (x for x in req_ex if x.name not in kw):
            low, ann = p.name.lower(), str(p.annotation).lower()
            if p is pred_p or "callable" in ann:
                has_forb = True
                kw[p.name] = lambda t: "MEMT_CODE_42" in t and "FORBIDDEN_WORD" not in t
            elif any(t in ann for t in ("mapping", "dict")):
                has_forb, kw[p.name] = True, rdict
            else:
                kw[p.name] = ("contains" if any(t in low for t in ("type", "mode", "rule", "kind"))
                              else True if "bool" in ann else
                              ["MEMT_CODE_42"] if _is_seq_p(p) else "MEMT_CODE_42")
        return _score(score_rule_application(**kw))

    assert _call_r("MEMT_CODE_42") == 1.0 and _call_r("FORBIDDEN_WORD plain response") == 0.0
    assert not has_forb or (0.0 <= _call_r("MEMT_CODE_42 FORBIDDEN_WORD") < 1.0)


@pytest.mark.tier1
def test_f14_summarize_eval_report_aggregates_and_baseline_regression() -> None:
    """summarize_eval_report computes exact overall, per-category, and baseline deltas."""
    from strataq.eval.metrics import summarize_eval_report

    def _rows(vals: Sequence[tuple[str, float]]) -> list[dict[str, Any]]:
        return [{"id": f"s{i}", "category": c, "score": v, "exact_match": v, "token_f1": v}
                for i, (c, v) in enumerate(vals)]

    res = _rows([("fact_recall", 1.0), ("fact_recall", 0.0), ("state_update", 1.0),
                 ("state_update", 1.0), ("abstention", 0.0)])
    base = _rows([("fact_recall", 0.0), ("fact_recall", 0.0), ("state_update", 1.0),
                  ("state_update", 0.0), ("abstention", 1.0)])
    s_only = _to_map(summarize_eval_report(res))
    s_cmp = _to_map(summarize_eval_report(res, baseline_results=base))
    mkeys = ("overall_score", "mean_score", "score", "average_score",
             "aggregate_score", "exact_match", "token_f1")
    for sm in (s_only, s_cmp):
        ov = _find_num(sm, mkeys, max_depth=1)
        assert ov is not None and math.isclose(ov, 0.60, abs_tol=1e-6)
        cnt = _find_num(sm, ("num_samples", "total_samples", "count", "total"), max_depth=1)
        assert cnt is None or int(cnt) == 5
    cmap = extract_field(s_cmp, "by_category", "per_category", "category_scores",
                         "category_breakdown", "categories")
    assert isinstance(cmap, Mapping) and set(cmap) == {"fact_recall", "state_update", "abstention"}
    for cat, ev in (("fact_recall", 0.50), ("state_update", 1.00), ("abstention", 0.00)):
        assert math.isclose(_score(cmap[cat]), ev, abs_tol=1e-6)
    dkeys = ("regression_delta", "baseline_delta", "deltas", "delta",
             "vs_baseline", "metric_deltas", "score_delta")
    dobj = extract_field(s_cmp, *dkeys)
    if _is_num(dobj):
        assert math.isclose(float(dobj), 0.20, abs_tol=1e-6)
    else:
        dmap = _to_map(dobj)
        ov_d = _find_num(dmap, (*mkeys, "overall", "delta"), max_depth=1)
        assert ov_d is not None and math.isclose(ov_d, 0.20, abs_tol=1e-6)
        pcat = extract_field(dmap, "by_category", "per_category", "categories", default=dmap)
        if isinstance(pcat, Mapping) and "abstention" in pcat:
            for cat, dv in (("fact_recall", 0.50), ("state_update", 0.50), ("abstention", -1.00)):
                assert math.isclose(_score(pcat[cat]), dv, abs_tol=1e-6)
    assert extract_field(s_only, *dkeys, default=None) in (None, {}, [])


@pytest.mark.tier1
def test_f14_benchmark_smoke_suite_and_efficiency_profiler_40mib() -> None:
    """Smoke suite includes 'kitten named memmy' and profiler verifies 40 MiB + latencies."""
    from strataq.eval import benchmarks

    def _is_builder(n: str, obj: Any) -> bool:
        low = n.lower()
        if (not callable(obj) or isinstance(obj, type)
                or getattr(obj, "__module__", "") != benchmarks.__name__
                or low.startswith(("run_", "eval_", "execute_")) or "ablat" in low
                or not (low.startswith(("get_", "build_", "default_", "make_"))
                        or any(t in low for t in ("smoke", "suite", "cases")))):
            return False
        ps = list(inspect.signature(obj).parameters.values())
        return not (ps and all(p.kind in _VAR_K for p in ps)) and not any(
            p.default is _P.empty and p.kind in _REQ_K for p in ps)
    exp_k = ("expected", "expected_answer", "answer", "reference",
             "target", "expected_substring", "expected_keywords")
    prm_k = ("query", "prompt", "question", "history", "history_chunks",
             "context", "turns", "messages")
    def _has_memmy(root: Any) -> bool:
        q: list[tuple[Any, int]] = [(root, 0)]
        while q:
            node, d = q.pop(0)
            if d <= 4 and isinstance(node, (list, tuple)):
                q.extend((e, d + 1) for e in node)
            elif d <= 4 and (isinstance(node, Mapping) or _is_dc(node)):
                m = _to_map(node)
                if ("kitten named memmy" in json.dumps(m, default=str).lower()
                        and (exp := extract_field(m, *exp_k, default=None)) is not None
                        and "memmy" in json.dumps(exp, default=str).lower()
                        and bool(extract_field(m, *prm_k, default=None))):
                    return True
                q.extend((v, d + 1) for v in m.values()
                         if isinstance(v, (list, tuple, Mapping)) or _is_dc(v))
        return False
    pub = sorted(((n, v) for n, v in vars(benchmarks).items() if not n.startswith("_")),
                 key=lambda kv: ("smoke" not in kv[0].lower(),
                                 not any(t in kv[0].lower() for t in ("bench", "suite", "case"))))
    assert (any(_has_memmy(v) for _, v in pub
                if isinstance(v, (list, tuple, Mapping)) or _is_dc(v))
            or any(_has_memmy(fn()) for n, fn in pub if _is_builder(n, fn))), (
        "No valid smoke benchmark case containing 'kitten named memmy' found")

    from strataq.config import StrataQConfig

    cfg = StrataQConfig()
    assert cfg.state_bytes_fp32() == CANONICAL_STATE_BYTES_FP32

    from strataq.eval import runner

    def _bind(fn: Any) -> dict[str, Any] | None:
        kw: dict[str, Any] = {}
        for p in inspect.signature(fn).parameters.values():
            if p.name.lower() in ("config", "strataq_config", "memt_config", "model_config"):
                kw[p.name] = cfg
            elif p.name.lower() == "dry_run":
                kw[p.name] = True
            elif p.default is _P.empty and p.kind in _REQ_K:
                return None
        return kw

    prof_raw: Any = _MISSING
    for fn_name in ("profile_efficiency", "build_efficiency_profile", "run_eval",
                    "run_evaluation", "evaluate"):
        if callable(fn := getattr(runner, fn_name, None)) and (kw := _bind(fn)) is not None:
            prof_raw = fn(**kw)
            break
    if prof_raw is _MISSING:
        for cn in ("EvalRunner", "EvaluationRunner", "EfficiencyProfiler"):
            cls = getattr(runner, cn, None)
            if isinstance(cls, type) and (ikw := _bind(cls)) is not None:
                inst = cls(**ikw)
                for mn in ("dry_run", "profile", "profile_efficiency", "run"):
                    if callable(m := getattr(inst, mn, None)) and (mkw := _bind(m)) is not None:
                        prof_raw = m(**mkw)
                        break
                if prof_raw is not _MISSING:
                    break
    assert prof_raw is not _MISSING, "No CPU-safe evaluation/profiler entrypoint found"
    prof = _to_map(prof_raw)
    sb = _find_num(prof, ("state_bytes_fp32", "memory_state_bytes", "state_bytes"))
    smib = _find_num(prof, ("state_mib", "memory_state_mib", "state_size_mib"))
    assert ((sb is not None and int(round(sb)) == CANONICAL_STATE_BYTES_FP32)
            or (smib is not None and math.isclose(smib, 40.0, rel_tol=1e-3)))
    ttft = _find_num(prof, ("ttft_ms", "ttft_s", "ttft", "mean_ttft_ms", "ttft_seconds"))
    clat = _find_num(prof, ("commit_latency_ms", "commit_latency_s", "commit_ms",
                            "commit_latency", "mean_commit_latency_ms", "commit_seconds"))
    assert ttft is not None and ttft >= 0.0 and clat is not None and clat >= 0.0


# --- F15: Unified CLI & Project Documentation (6 CPU Tests) ---


@pytest.mark.tier1
def test_f15_cli_validate_config_strict(configs_dir: Path, e2e_workspace: Path) -> None:
    """CLI validate-config --strict succeeds cleanly on canonical Qwen4 config."""
    cfg_path = configs_dir / "qwen4_35b_a3b_strataq.json"
    assert cfg_path.is_file()
    res = run_cli(["validate-config", "--config", str(cfg_path), "--strict"], cwd=e2e_workspace)
    assert res.returncode == 0, f"stdout={res.stdout!r}\nstderr={res.stderr!r}"
    combined = (res.stdout + "\n" + res.stderr).strip()
    assert combined and "traceback" not in combined.lower()
    assert not any(ln.strip().lower().startswith("error:") for ln in combined.splitlines())
    if res.stdout.strip().startswith("{"):
        parsed = json.loads(res.stdout.strip())
        flag = extract_field(parsed, "valid", "ok", "is_valid", "passed", default=_MISSING)
        assert isinstance(parsed, dict) and (flag is _MISSING or flag is True)
    else:
        assert any(t in combined.lower() for t in ("valid", "ok", "pass", "verified", "qwen4"))


@pytest.mark.tier1
def test_f15_cli_plan_resources_g4_96gb_json(configs_dir: Path, e2e_workspace: Path) -> None:
    """CLI plan-resources --json confirms G4_96GB BF16 feasibility and resource estimates."""
    from strataq.config import StrataQConfig

    cfg_path = configs_dir / "qwen4_35b_a3b_strataq.json"
    res = run_cli(["plan-resources", "--config", str(cfg_path), "--gpu", "G4_96GB",
                   "--mode", "train", "--json"], cwd=e2e_workspace)
    assert res.returncode == 0, f"stderr={res.stderr!r}"
    p = res.json_output()
    assert isinstance(p, dict)
    assert extract_field(p, "feasible", "is_feasible", "fits", "supported") is True
    vram, ram = _find_gb(p, "vram"), _find_gb(p, "ram", excl="vram")
    disk = _find_gb(p, "disk") or _find_gb(p, "storage")
    assert vram is not None and 0.0 < vram <= 96.0 and ram is not None and ram > 0.0
    assert disk is not None and disk > 0.0
    cfg = StrataQConfig.from_json_file(cfg_path)
    assert (cfg.memory_param_count(), cfg.state_bytes_fp32()) == (
        CANONICAL_MEMT_PARAMS, CANONICAL_STATE_BYTES_FP32
    )
    pc = _find_num(p, ("memory_param_count", "strataq_params", "memt_params", "trainable_params", "adapter_params"))
    sb = _find_num(p, ("state_bytes_fp32", "memory_state_bytes", "state_bytes"))
    sm = _find_num(p, ("state_mib", "memory_state_mib"))
    assert (pc is None or int(round(pc)) == CANONICAL_MEMT_PARAMS)
    assert (sb is None or int(round(sb)) == CANONICAL_STATE_BYTES_FP32)
    assert sm is None or math.isclose(sm, 40.0, rel_tol=1e-2)


@pytest.mark.tier1
def test_f15_cli_prepare_data_deterministic_20_samples(e2e_workspace: Path) -> None:
    """CLI prepare-data emits seed-sensitive, deterministic 20-sample datasets across 5 cats."""
    o1, o2, o3 = (e2e_workspace / f"dataset_{i}.jsonl" for i in (1, 2, 3))
    for out, seed in ((o1, "42"), (o2, "42"), (o3, "99")):
        r = run_cli(["prepare-data", "--output", str(out), "--num-samples", "20", "--seed", seed],
                    cwd=e2e_workspace)
        assert r.returncode == 0, f"stderr={r.stderr!r}"
    assert o1.is_file() and o1.stat().st_size > 0 and o3.is_file() and o3.stat().st_size > 0
    raw1, raw3 = o1.read_text("utf-8"), o3.read_text("utf-8")
    assert raw1 == o2.read_text("utf-8") and raw1 != raw3
    recs, recs3 = [json.loads(s) if (s := raw.strip()).startswith("[")
                   else [json.loads(ln) for ln in s.splitlines() if ln.strip()]
                   for raw in (raw1, raw3)]
    assert all(isinstance(d, list) and len(d) == 20 and all(isinstance(r, dict) for r in d)
               for d in (recs, recs3))
    assert _CATS.issubset({extract_field(r, "category", "task", "sample_type") for r in recs})
    for r in recs:
        q = extract_field(r, "query", "prompt", "question")
        resp = extract_field(r, "teacher_response", "response", "answer", "target")
        assert isinstance(q, str) and q.strip() and isinstance(resp, str) and resp.strip()


@pytest.mark.tier1
def test_f15_cli_train_and_eval_dry_run_cpu(configs_dir: Path, e2e_workspace: Path) -> None:
    """CLI train --dry-run and eval --dry-run execute cleanly on CPU without torch."""
    cfg_path = configs_dir / "qwen4_35b_a3b_strataq.json"
    tdir, eout = e2e_workspace / "train_dry_out", e2e_workspace / "eval_dry_out.json"
    tres = run_cli(["train", "--config", str(cfg_path), "--stage", "cpt", "--dry-run",
                    "--output-dir", str(tdir)], cwd=e2e_workspace)
    assert tres.returncode == 0, f"stderr={tres.stderr!r}"
    tout = (tres.stdout + "\n" + tres.stderr).strip()
    assert tout and "traceback" not in tout.lower()
    assert any(t in tout.lower() for t in ("cpt", "dry", "450931360", "450,931,360"))
    eres = run_cli(["eval", "--config", str(cfg_path), "--dry-run", "--output", str(eout)],
                   cwd=e2e_workspace)
    assert eres.returncode == 0 and eout.is_file() and eout.stat().st_size > 0
    payload = json.loads(eout.read_text("utf-8"))
    dkeys = {"dry_run", "mode", "summary", "metrics", "state_bytes_fp32",
             "state_mib", "benchmarks", "results", "config", "status"}
    assert isinstance(payload, dict) and dkeys.intersection(payload)
    sb = _find_num(payload, ("state_bytes_fp32",))
    assert sb is None or int(round(sb)) == CANONICAL_STATE_BYTES_FP32


@pytest.mark.tier1
def test_f15_cli_inspect_snapshot_analyze_benchmark_build_notebooks(
    e2e_workspace: Path, sample_benchmark_json: Path
) -> None:
    """CLI inspect-snapshot, analyze-benchmark, and build-notebooks --verify succeed."""
    from strataq.config import StrataQConfig
    from strataq.snapshot import compute_snapshot_identity, save_memory_snapshot

    tiny = StrataQConfig.from_dict(build_tiny_config_dict())
    ident = compute_snapshot_identity(tiny)
    snap = e2e_workspace / "cli_state.safetensors"
    save_memory_snapshot(snap, make_deterministic_state_tensors(
        tiny.strataq.memory_layer_indices, num_heads=tiny.strataq.num_heads,
        head_dim=tiny.strataq.head_dim, seed=42,
    ), ident)
    sres = run_cli(["inspect-snapshot", "--path", str(snap), "--expected-identity", ident],
                   cwd=e2e_workspace)
    assert sres.returncode == 0, f"stderr={sres.stderr!r}"
    assert "strataq-memory-v1" in (sres.stdout + sres.stderr) or ident[:16] in sres.stdout
    if sres.stdout.strip().startswith("{"):
        fid = extract_field(sres.json_output(), "identity", "snapshot_identity", default=None)
        assert fid is None or fid == ident
    plan_p = e2e_workspace / "storage_plan.json"
    bres = run_cli(["analyze-benchmark", "--input", str(sample_benchmark_json),
                    "--output", str(plan_p)], cwd=e2e_workspace)
    assert bres.returncode == 0 and plan_p.is_file()
    pdata = json.loads(plan_p.read_text("utf-8"))
    ptxt = json.dumps(pdata, default=str).lower()
    assert isinstance(pdata, dict) and pdata and ("hf" in ptxt or "huggingface" in ptxt)
    assert "drive" in ptxt and "github" in ptxt
    nb_dir = e2e_workspace / "cli_notebooks"
    nres = run_cli(["build-notebooks", "--output-dir", str(nb_dir), "--verify"], cwd=e2e_workspace)
    assert nres.returncode == 0, f"stderr={nres.stderr!r}"
    for name in _NB_NAMES:
        nb = json.loads((nb_dir / name).read_text("utf-8"))
        assert nb["nbformat"] == 4 and isinstance(nb["cells"], list) and nb["cells"]


@pytest.mark.tier1
def test_f15_readme_operational_docs_and_colab_urls(repo_root: Path) -> None:
    """README.md documents Qwen4-35B-A3B, CLI usage, Option 2 setup, and 4 Colab URLs."""
    text = (repo_root / "README.md").read_text("utf-8")
    assert len(text.strip()) >= 500 and "Qwen4-35B-A3B" in text
    assert "CHEN-CR-JS/StrataQ" in text
    for name in _NB_NAMES:
        pat = (r"https://colab\.research\.google\.com/github/"
               r"CHEN-CR-JS/StrataQ/blob/[^/\s)]+/notebooks/" + re.escape(name))
        assert re.search(pat, text) is not None
    assert "strataq" in text or "memt_qwen4" in text or "memt-qwen4" in text
    assert any(s in text for s in ("validate-config", "plan-resources", "prepare-data",
                                   "train", "eval"))
    assert any(t in text.lower() for t in ("colab_auto_setup", "colab_headless_run",
               "colaboratory.googleapis.com/mcp", "google-colab-cli", "colab mcp"))


# --- F16: Drive <-> GitHub <-> HF Transfer Speed Benchmark Framework (5 Tests) ---


@pytest.mark.tier1
def test_f16_benchmark_report_roundtrip_all_7_channels(e2e_workspace: Path) -> None:
    """TransferBenchmarkReport preserves all 7 measured channels through JSON round-trip."""
    from strataq.colab import benchmark

    exp = {"github_clone": 48.5, "drive_fuse_cp": 62.25, "drive_fuse_tar": 115.75,
           "drive_api": 132.5, "hf_xet": 445.0, "hf_transfer": 290.5,
           "drive_flush_latency_s": 3.75}
    rep = _mk_report(benchmark, exp)
    assert all(math.isclose(_ch_val(rep, c), v, rel_tol=1e-9, abs_tol=1e-9) for c, v in exp.items())
    jp = e2e_workspace / "transfer_report.json"
    if callable(tj := getattr(rep, "to_json_file", None)):
        tj(jp)
    elif callable(sf := getattr(benchmark, "save_benchmark_report", None)):
        sf(rep, jp)
    else:
        jp.write_text(json.dumps(_to_map(rep), indent=2), encoding="utf-8")
    if callable(fj := getattr(benchmark.TransferBenchmarkReport, "from_json_file", None)):
        rel = fj(jp)
    elif callable(lf := getattr(benchmark, "load_benchmark_report", None)):
        rel = lf(jp)
    else:
        rel = _mk_report(benchmark, json.loads(jp.read_text("utf-8")))
    assert all(math.isclose(_ch_val(rel, c), v, rel_tol=1e-9, abs_tol=1e-9) for c, v in exp.items())
    sample = build_sample_benchmark_report_dict()
    srep = _mk_report(benchmark, sample)
    assert all(math.isclose(_ch_val(srep, c), float(v), rel_tol=1e-9, abs_tol=1e-9)
               for c, v in sample.items())


@pytest.mark.tier1
def test_f16_recommend_strategy_hf_hub_beats_drive_fuse() -> None:
    """Fast HF Hub (hf_xet) wins base-weight placement while GitHub/Drive keep code/ckpts."""
    from strataq.colab import benchmark

    rec = _f16_rec(benchmark, hf_xet=450.0, hf_transfer=310.0, drive_fuse_cp=65.0,
                   drive_fuse_tar=95.0, drive_api=110.0, github_clone=50.0,
                   drive_flush_latency_s=4.0)
    w = _weights_src(rec)
    assert any(t in w for t in ("hf", "huggingface", "xet")) and "drive" not in w
    rtxt = json.dumps(rec, default=str).lower()
    code_v = extract_field(rec, "code_source", "code", "repo_source", "source_code", default=None)
    ckpt_v = extract_field(rec, "checkpoint_target", "checkpoints_target", "checkpoint_storage",
                           "checkpoints_storage", "checkpoints", "adapter_storage", default=None)
    assert (not isinstance(code_v, str) or "github" in code_v.lower()) and "github" in rtxt
    assert (not isinstance(ckpt_v, str) or "drive" in ckpt_v.lower()) and "drive" in rtxt


@pytest.mark.tier1
def test_f16_recommend_strategy_drive_beats_throttled_hf_hub() -> None:
    """Throttled HF Hub flips base-weight placement recommendation to Google Drive."""
    from strataq.colab import benchmark

    w_hf = _weights_src(_f16_rec(benchmark, hf_xet=450.0, hf_transfer=300.0, drive_api=110.0,
                                 drive_fuse_tar=95.0, drive_fuse_cp=65.0, github_clone=50.0,
                                 drive_flush_latency_s=3.5))
    w_dr = _weights_src(_f16_rec(benchmark, hf_xet=12.0, hf_transfer=15.0, drive_api=140.0,
                                 drive_fuse_tar=140.0, drive_fuse_cp=90.0, github_clone=50.0,
                                 drive_flush_latency_s=3.5))
    assert "drive" in w_dr and "hf" not in w_dr and "xet" not in w_dr and w_dr != w_hf


@pytest.mark.tier1
def test_f16_recommend_strategy_small_file_fuse_penalty_recommends_tar() -> None:
    """Severe small-file Drive FUSE penalty triggers .tar archiving recommendation."""
    from strataq.colab import benchmark

    base = dict(drive_fuse_tar=110.0, drive_api=115.0, hf_xet=400.0,
                hf_transfer=260.0, github_clone=50.0, drive_flush_latency_s=4.0)
    clean_pen = _strip_raw_bench_echo(_f16_rec(benchmark, drive_fuse_cp=12.0, **base))
    clean_ok = _strip_raw_bench_echo(_f16_rec(benchmark, drive_fuse_cp=110.0, **base))
    assert "tar" in json.dumps(clean_pen, default=str).lower() and clean_pen != clean_ok
    sfields = ("use_tar_staging", "recommend_tar", "tar_recommended", "small_file_fuse_penalty",
               "dataset_strategy", "datasets", "staging_strategy", "small_files_strategy")
    explicit = any(clean_pen.get(k) is True or (isinstance(clean_pen.get(k), str)
                   and "tar" in clean_pen[k].lower()) for k in sfields)
    advs = extract_field(clean_pen, "warnings", "notes", "advisories", "reasons",
                         "recommendations", default=[])
    assert explicit or (bool(advs) and any(
        t in json.dumps(advs, default=str).lower() for t in ("tar", "fuse", "small")))


@pytest.mark.tier1
def test_f16_drive_flush_latency_preserved_and_high_latency_advisory() -> None:
    """Measured drive_flush_latency_s is preserved and elevated latency triggers advisory."""
    from strataq.colab import benchmark

    rl = _mk_report(benchmark, build_sample_benchmark_report_dict(drive_flush_latency_s=3.25))
    rh = _mk_report(benchmark, build_sample_benchmark_report_dict(drive_flush_latency_s=45.0))
    assert math.isclose(_ch_val(rl, "drive_flush_latency_s"), 3.25, abs_tol=1e-9)
    assert math.isclose(_ch_val(rh, "drive_flush_latency_s"), 45.0, abs_tol=1e-9)
    rec_l = _to_map(benchmark.recommend_storage_strategy(rl))
    rec_h = _to_map(benchmark.recommend_storage_strategy(rh))
    lkeys = ("drive_flush_latency_s", "flush_latency_s", "measured_flush_latency_s")
    assert (ll := _find_num(rec_l, lkeys)) is None or math.isclose(ll, 3.25, abs_tol=1e-6)
    assert (hl := _find_num(rec_h, lkeys)) is None or math.isclose(hl, 45.0, abs_tol=1e-6)
    clean_l, clean_h = _strip_raw_bench_echo(rec_l), _strip_raw_bench_echo(rec_h)
    assert clean_h != clean_l
    gkeys = ("use_drive_api_commit", "prefer_drive_api_commit",
             "require_explicit_flush", "high_flush_latency")
    ch = json.dumps({k: v for k, v in clean_h.items() if k not in gkeys and bool(v)
                     and clean_l.get(k, _MISSING) != v}, default=str).lower()
    assert any(rec_h.get(k) is True and rec_l.get(k) is not True for k in gkeys) or (
        json.dumps(clean_h, default=str).lower() != json.dumps(clean_l, default=str).lower()
        and any(t in ch for t in ("drive_api", "rest", "flush", "latency")))


# --- Part B Shared Helpers (F17-F18) ---

_F17_OK = frozenset({"completed", "succeeded", "success", "ok", "done", "finished"})
_F17_FAIL = frozenset({"failed", "error", "killed", "timed_out", "timeout", "stalled", "crashed"})
_SHA256_RE = re.compile(r"\b[0-9a-fA-F]{64}\b")


class _F17DualRecord(dict[str, Any]):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}") from exc


def _f17_assert_ok(result: Any, drive_dir: Path) -> dict[str, Any]:
    sp, dp = drive_dir / "status.json", drive_dir / "DONE.sha256"
    assert sp.is_file() and dp.is_file()
    payload = json.loads(sp.read_text("utf-8"))
    assert isinstance(payload, dict) and payload
    assert _SHA256_RE.search(dp.read_text("utf-8").strip()) is not None
    rc = extract_field(result, "returncode", "exit_code", "return_code")
    assert isinstance(rc, int) and not isinstance(rc, bool) and rc == 0
    for obj in (result, payload):
        st = extract_field(obj, "status", "state", default=_MISSING)
        c = extract_field(obj, "returncode", "exit_code", "return_code", default=_MISSING)
        assert (extract_field(obj, "ok", "success", "succeeded", default=_MISSING) is True
                or (isinstance(st, str) and st.strip().lower() in _F17_OK)
                or (isinstance(c, int) and not isinstance(c, bool) and c == 0))
    return payload


def _f17_reap_pg(pid: int | None) -> None:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0 or pid == os.getpid():
        return

    def _dead() -> bool:
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        try:
            os.kill(pid, 0)
            return False
        except (ProcessLookupError, PermissionError):
            return True

    for sig, wait in ((signal.SIGTERM, 1.5), (signal.SIGKILL, 0.0)):
        if _dead():
            return
        try:
            pgid = os.getpgid(pid)
            fn, tgt = (os.killpg, pgid) if pgid > 0 and pgid != os.getpgrp() else (os.kill, pid)
            fn(tgt, sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                return
        end = time.monotonic() + wait
        while time.monotonic() < end and not _dead():
            time.sleep(0.05)


def _f17_mk_rec(cls_obj: Any, values: Mapping[str, Any]) -> Any:
    if cls_obj is None or not dataclasses.is_dataclass(cls_obj):
        return _F17DualRecord(values)
    flds = dataclasses.fields(cls_obj)
    if any(f.name not in values and f.default is dataclasses.MISSING
           and f.default_factory is dataclasses.MISSING for f in flds):
        return _F17DualRecord(values)
    return cls_obj(**{f.name: values[f.name] for f in flds if f.name in values})


def _f18_src(cell: Mapping[str, Any]) -> str:
    src = cell.get("source", "")
    assert isinstance(src, str) or (isinstance(src, list) and all(isinstance(x, str) for x in src))
    return "".join(src) if isinstance(src, list) else src


def _f18_unassign_in_finally(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Try, ast.TryStar)):
            for sub in (s for st in node.finalbody for s in ast.walk(st)):
                if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "unassign"):
                    rv = sub.func.value
                    if (isinstance(rv, ast.Name) and "runtime" in rv.id.lower()) or (
                        isinstance(rv, ast.Attribute) and rv.attr == "runtime"
                    ):
                        return True
    return False


def _f18_has_os_sync(tree: ast.AST) -> bool:
    os_a, sync_a = {"os"}, set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            os_a.update(a.asname or "os" for a in n.names if a.name == "os")
        elif isinstance(n, ast.ImportFrom) and n.module == "os":
            sync_a.update(a.asname or "sync" for a in n.names if a.name == "sync")
    return any(isinstance(n, ast.Call) and (
        (isinstance(n.func, ast.Attribute) and n.func.attr == "sync"
         and isinstance(n.func.value, ast.Name) and n.func.value.id in os_a)
        or (isinstance(n.func, ast.Name) and n.func.id in sync_a)
    ) for n in ast.walk(tree))


def _f18_has_long_sleep(tree: ast.AST, limit: int = 300) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and (
            (isinstance(n.func, ast.Attribute) and n.func.attr == "sleep")
            or (isinstance(n.func, ast.Name) and n.func.id == "sleep")
        ):
            arg = n.args[0] if n.args else next(
                (k.value for k in n.keywords if k.arg in ("secs", "seconds")), None
            )
            if isinstance(arg, ast.Constant) and _is_num(arg.value) and float(arg.value) >= limit:
                return True
    return False


def _f18_fake_gdrive(bin_dir: Path, log_path: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    shb = f"#!{sys.executable}\n" if len(sys.executable) <= 100 else "#!/usr/bin/env python3\n"
    script = (
        shb + "import json, os, sys\nfrom pathlib import Path\nargs = sys.argv[1:]\n"
        f"lf = Path(os.environ.get('MEMT_FAKE_GDRIVE_LOG', {str(log_path)!r}))\n"
        "with lf.open('a', encoding='utf-8') as fh:\n    fh.write(json.dumps(args) + '\\n')\n"
        "low = [a.lower() for a in args]\n"
        "if any(t in low for t in ('info', 'stat', 'get')):\n"
        "    out = {'id': 'fake-folder', 'name': 'StrataQ', "
        "'capabilities': {'canAddChildren': True, 'canEdit': True, 'canListChildren': True}, "
        "'canAddChildren': True, 'canEdit': True, 'canListChildren': True}\n"
        "elif any(t in low for t in ('ls', 'list')):\n    out = {'files': []}\n"
        "else:\n    out = {'id': 'fake-drive-id-001', 'status': 'ok'}\nprint(json.dumps(out))\n"
    )
    exe = bin_dir / "gdrive"
    exe.write_text(script, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return exe


def _f18_has_kv(obj: Any, key: str, val: str) -> bool:
    if isinstance(obj, Mapping):
        return obj.get(key) == val or any(_f18_has_kv(v, key, val) for v in obj.values())
    return isinstance(obj, list) and any(_f18_has_kv(x, key, val) for x in obj)


# --- F17: Double-Layer Quota-Safe Controller & 300s-Safe Headless Runner (7 Tests) ---


@pytest.mark.tier1
def test_f17_inner_controller_normal_completion_and_hook_order(
    e2e_workspace: Path, hook_recorder: RuntimeHookRecorder
) -> None:
    """run_quota_safe_job completes, writes status/DONE.sha256, and flushes before unassign."""
    from strataq.colab.controller import ColabRunConfig, run_quota_safe_job

    defs = ColabRunConfig(
        command=[sys.executable, "-c", "print('ok')"],
        drive_output_dir=e2e_workspace / "defaults_probe",
        max_wall_minutes=10, stall_timeout_minutes=5,
    )
    assert defs.auto_unassign is True and defs.flush_sleep_seconds == 5
    assert defs.use_drive_api_commit is False
    ddir = e2e_workspace / "f17_normal_drive"
    cfg = ColabRunConfig(
        command=[sys.executable, "-c", "print('MEMT_F17_NORMAL_OK')"], drive_output_dir=ddir,
        max_wall_minutes=5, stall_timeout_minutes=2, auto_unassign=True, flush_sleep_seconds=0,
    )
    _f17_assert_ok(run_quota_safe_job(cfg, runtime_hooks=hook_recorder.as_hooks()), ddir)
    assert hook_recorder.flush_called is True and hook_recorder.unassign_called is True
    assert hook_recorder.unassign_count == 1 and hook_recorder.flush_preceded_unassign is True


@pytest.mark.tier1
def test_f17_inner_controller_auto_unassign_false_flushes_without_unassign(
    e2e_workspace: Path, hook_recorder: RuntimeHookRecorder
) -> None:
    """auto_unassign=False still flushes Drive artifacts while skipping runtime.unassign()."""
    from strataq.colab.controller import ColabRunConfig, run_quota_safe_job

    ddir = e2e_workspace / "f17_no_unassign_drive"
    cfg = ColabRunConfig(
        command=[sys.executable, "-c", "print('MEMT_F17_NO_UNASSIGN')"], drive_output_dir=ddir,
        max_wall_minutes=5, stall_timeout_minutes=2, auto_unassign=False, flush_sleep_seconds=0,
    )
    _f17_assert_ok(run_quota_safe_job(cfg, runtime_hooks=hook_recorder.as_hooks()), ddir)
    assert hook_recorder.flush_called is True
    assert hook_recorder.unassign_called is False and hook_recorder.unassign_count == 0


@pytest.mark.tier1
def test_f17_inner_controller_log_capture_and_drive_api_commit_option(
    e2e_workspace: Path, hook_recorder: RuntimeHookRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Controller captures child stdout/stderr markers and honors use_drive_api_commit=True."""
    from strataq.colab.controller import ColabRunConfig, run_quota_safe_job

    fbin, flog = e2e_workspace / "fake_bin_f17", e2e_workspace / "f17_gdrive.jsonl"
    _f18_fake_gdrive(fbin, flog)
    monkeypatch.setenv("PATH", f"{fbin}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("MEMT_FAKE_GDRIVE_LOG", str(flog))
    ddir = e2e_workspace / "f17_logs_api_drive"
    cmd = [sys.executable, "-c",
           "import sys; print('MEMT_STDOUT_MARKER_F17', flush=True); "
           "print('MEMT_STDERR_MARKER_F17', file=sys.stderr, flush=True)"]
    cfg = ColabRunConfig(
        command=cmd, drive_output_dir=ddir, max_wall_minutes=5, stall_timeout_minutes=2,
        auto_unassign=True, flush_sleep_seconds=0, use_drive_api_commit=True,
    )
    assert cfg.use_drive_api_commit is True
    res = run_quota_safe_job(cfg, runtime_hooks=hook_recorder.as_hooks())
    _f17_assert_ok(res, ddir)
    captured = "\n".join(
        ["\n".join(str(x) for x in v) if isinstance(v, list) else str(v)
         for f in ("stdout", "stderr", "output", "log_tail", "logs", "combined_output")
         if (v := extract_field(res, f, default=None)) is not None]
        + [p.read_text("utf-8", errors="replace") for p in sorted(ddir.rglob("*"))
           if p.is_file() and (p.suffix in {".log", ".txt", ".jsonl"} or p.name == "status.json")]
    )
    assert "MEMT_STDOUT_MARKER_F17" in captured and "MEMT_STDERR_MARKER_F17" in captured
    assert hook_recorder.flush_preceded_unassign is True


@pytest.mark.tier1
def test_f17_option2_mcp_constants_and_headless_job_spec_defaults(e2e_workspace: Path) -> None:
    """Option 2 headless runner exports exact MCP endpoint, 300s limit, and safe defaults."""
    import strataq.colab.headless_runner as hr

    assert hr.COLAB_MCP_ENDPOINT == "https://colaboratory.googleapis.com/mcp"
    assert type(hr.MCP_EXECUTE_CODE_TIMEOUT_SECONDS) is int
    assert hr.MCP_EXECUTE_CODE_TIMEOUT_SECONDS == 300
    spec = hr.HeadlessJobSpec(
        job_id="f17-spec-defaults", command=[sys.executable, "-c", "print('ok')"],
        work_dir=e2e_workspace / "w", drive_output_dir=e2e_workspace / "d",
        gpu_sku="A100_80GB", max_wall_minutes=60, stall_timeout_minutes=10,
    )
    assert spec.mcp_poll_interval_seconds == 20 and spec.mcp_call_budget_seconds == 240
    assert 0 < spec.mcp_call_budget_seconds < hr.MCP_EXECUTE_CODE_TIMEOUT_SECONDS
    assert spec.auto_unassign is True and spec.outer_delete_runtime is True
    cust = hr.HeadlessJobSpec(
        job_id="f17-spec-custom", command=[sys.executable, "-c", "print('ok')"],
        work_dir=e2e_workspace / "w2", drive_output_dir=e2e_workspace / "d2",
        gpu_sku="CPU", max_wall_minutes=10, stall_timeout_minutes=2,
        mcp_poll_interval_seconds=10, mcp_call_budget_seconds=180,
        auto_unassign=False, outer_delete_runtime=False,
    )
    assert (cust.mcp_poll_interval_seconds, cust.mcp_call_budget_seconds,
            cust.auto_unassign, cust.outer_delete_runtime) == (10, 180, False, False)


@pytest.mark.tier1
def test_f17_option2_launch_async_job_and_poll_async_job_lifecycle(e2e_workspace: Path) -> None:
    """launch_async_job returns <5s and poll_async_job tracks detached job to completion."""
    from strataq.colab.headless_runner import HeadlessJobSpec, launch_async_job, poll_async_job

    cmd = [sys.executable, "-c",
           "import time; print('MEMT_ASYNC_START', flush=True); "
           "time.sleep(0.35); print('MEMT_ASYNC_DONE', flush=True)"]
    spec = HeadlessJobSpec(
        job_id="f17-async-smoke", command=cmd, work_dir=e2e_workspace / "async_work",
        drive_output_dir=e2e_workspace / "async_drive", gpu_sku="CPU",
        max_wall_minutes=5, stall_timeout_minutes=2, mcp_poll_interval_seconds=1,
        mcp_call_budget_seconds=60, auto_unassign=False, outer_delete_runtime=False,
    )
    pid, jdir = None, None
    try:
        t0 = time.monotonic()
        handle = launch_async_job(spec)
        assert time.monotonic() - t0 < 5.0
        pid = extract_field(handle, "pid", "process_id", default=None)
        exp = extract_field(handle, "job_dir", "run_dir", "state_dir", "work_dir", default=None)
        marks = ("status.json", "stdout.log", "events.jsonl", "pid")
        cands = (Path(spec.work_dir) / spec.job_id, Path(spec.work_dir),
                 Path(spec.drive_output_dir) / spec.job_id, Path(spec.drive_output_dir))
        jdir = Path(exp) if exp is not None and Path(exp).is_dir() else next(
            (c for c in cands if c.is_dir() and any((c / m).exists() for m in marks)),
            Path(spec.work_dir),
        )
        assert isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
        try:
            child_pgid: int | None = os.getpgid(pid)
        except ProcessLookupError:
            child_pgid = None
        assert child_pgid is None or child_pgid != os.getpgrp(), "Async job not detached"
        final_st, deadline = None, time.monotonic() + 20.0
        while time.monotonic() < deadline:
            st = poll_async_job(handle, tail_lines=40)
            st_s = str(extract_field(st, "state", "status", default="")).strip().lower()
            run_f = extract_field(st, "running", "is_running", "alive", "pid_alive", default=None)
            assert st_s not in _F17_FAIL, f"Async job failed: {st!r}"
            rc = extract_field(st, "returncode", "exit_code", default=None)
            if (st_s in _F17_OK and run_f is not True) or (run_f is False and rc == 0):
                final_st = st
                break
            time.sleep(0.1)
        assert final_st is not None and extract_field(
            final_st, "running", "is_running", "alive", "pid_alive", default=False
        ) is not True
        for st_obj in (final_st, poll_async_job(jdir, tail_lines=40)):
            raw = extract_field(st_obj, "log_tail", "stdout_tail", "tail", "logs")
            tail = "\n".join(str(x) for x in raw) if isinstance(raw, list) else str(raw)
            assert "MEMT_ASYNC_DONE" in tail
        pid_p = Path(extract_field(handle, "pid_path", default=jdir / "pid"))
        st_p = Path(extract_field(handle, "status_path", default=jdir / "status.json"))
        ev_p = Path(extract_field(handle, "events_path", default=jdir / "events.jsonl"))
        out_p = Path(extract_field(handle, "stdout_path", default=jdir / "stdout.log"))
        assert pid_p.is_file() and int(pid_p.read_text("utf-8").strip()) == pid
        assert st_p.is_file() and isinstance(json.loads(st_p.read_text("utf-8")), dict)
        evs = [ln for ln in ev_p.read_text("utf-8").splitlines() if ln]
        assert evs and all(isinstance(json.loads(ln), dict) for ln in evs)
        out_txt = out_p.read_text("utf-8")
        assert "MEMT_ASYNC_START" in out_txt and "MEMT_ASYNC_DONE" in out_txt
    finally:
        if pid is None and jdir is not None and (jdir / "pid").is_file():
            raw_p = (jdir / "pid").read_text("utf-8").strip()
            pid = int(raw_p) if raw_p.isdigit() else None
        _f17_reap_pg(pid)


@pytest.mark.tier1
def test_f17_option2_run_with_outer_teardown_ordered_lifecycle(e2e_workspace: Path) -> None:
    """run_with_outer_teardown enforces create -> launch -> poll -> delete_runtime order."""
    import strataq.colab.headless_runner as hr

    spec = hr.HeadlessJobSpec(
        job_id="f17-outer-teardown",
        command=[sys.executable, "-m", "strataq", "eval", "--dry-run"],
        work_dir=e2e_workspace / "outer_work", drive_output_dir=e2e_workspace / "outer_drive",
        gpu_sku="A100_80GB", max_wall_minutes=30, stall_timeout_minutes=5,
        mcp_poll_interval_seconds=15, mcp_call_budget_seconds=240,
        auto_unassign=True, outer_delete_runtime=True,
    )
    rt_id, events, polls = "colab-rt-a100-001", [], 0

    def launch_cb(*a: Any, **k: Any) -> Any:
        events.append(("launch", rt_id))
        wd = spec.work_dir
        return _f17_mk_rec(getattr(hr, "AsyncJobHandle", None), {
            "job_id": spec.job_id, "pid": 42424, "job_dir": wd, "work_dir": wd,
            "drive_output_dir": spec.drive_output_dir, "status_path": wd / "status.json",
            "stdout_path": wd / "stdout.log", "events_path": wd / "events.jsonl",
            "pid_path": wd / "pid", "runtime_id": rt_id, "started_at": 0.0,
            "command": list(spec.command),
        })

    def poll_cb(*a: Any, **k: Any) -> Any:
        nonlocal polls
        polls += 1
        assert polls <= 10
        events.append(("poll", polls))
        r, st = polls == 1, "running" if polls == 1 else "completed"
        return _f17_mk_rec(getattr(hr, "AsyncJobStatus", None), {
            "job_id": spec.job_id, "pid": 42424, "state": st, "status": st, "running": r,
            "is_running": r, "alive": r, "is_alive": r, "pid_alive": r, "done": not r,
            "finished": not r, "is_terminal": not r, "terminal": not r, "succeeded": not r,
            "success": not r, "ok": not r, "stalled": False, "returncode": None if r else 0,
            "exit_code": None if r else 0, "started_at": 0.0, "command": list(spec.command),
            "elapsed_seconds": 1.0 if r else 2.5, "log_tail": "step 1" if r else "MEMT_OUTER_DONE",
        })

    outer = hr.run_with_outer_teardown(
        spec, launch_fn=launch_cb, poll_fn=poll_cb,
        create_runtime_fn=lambda *a, **k: (events.append(("create_runtime", rt_id)) or rt_id),
        delete_runtime_fn=lambda *a, **k: events.append(
            ("delete_runtime", a[0] if a else k["runtime_id"])
        ),
        sleep_fn=lambda sec: events.append(("sleep", float(sec))),
    )
    names = [n for n, _ in events]
    assert names.count("create_runtime") == 1 and names.count("launch") == 1
    assert names.count("poll") >= 2 and names.count("delete_runtime") == 1
    assert (names.index("create_runtime") < names.index("launch")
            < names.index("poll") < names.index("delete_runtime"))
    assert names[-1] == "delete_runtime"
    assert [v for n, v in events if n == "delete_runtime"] == [rt_id]
    sleeps = [v for n, v in events if n == "sleep"]
    assert sleeps and all(d > 0.0 for d in sleeps)
    ok_f = extract_field(outer, "ok", "success", "succeeded", default=_MISSING)
    st_v = extract_field(outer, "status", "state", default=_MISSING)
    rc_v = extract_field(outer, "returncode", "exit_code", default=_MISSING)
    assert (ok_f is True or (isinstance(st_v, str) and st_v.strip().lower() in _F17_OK)
            or (isinstance(rc_v, int) and not isinstance(rc_v, bool) and rc_v == 0))
    rt_o = extract_field(outer, "runtime_id", default=_MISSING)
    assert rt_o is _MISSING or rt_o == rt_id
    d_o = extract_field(outer, "runtime_deleted", "deleted", "teardown_completed", default=_MISSING)
    assert d_o is _MISSING or d_o is True


@pytest.mark.tier1
def test_f17_option2_renderers_mcp_snippets_and_cli_commands(e2e_workspace: Path) -> None:
    """MCP launch/poll renderers emit AST-valid 300s-safe code; CLI commands cover agy/CLI."""
    import strataq.colab.headless_runner as hr

    spec = hr.HeadlessJobSpec(
        job_id="f17-render-g4",
        command=[sys.executable, "-m", "strataq", "train", "--stage", "cpt", "--dry-run"],
        work_dir=e2e_workspace / "render_work", drive_output_dir=e2e_workspace / "render_drive",
        gpu_sku="G4_96GB", max_wall_minutes=120, stall_timeout_minutes=15,
    )
    lsnip, psnip = hr.render_mcp_launch_snippet(spec), hr.render_mcp_poll_snippet(spec.work_dir)
    assert isinstance(lsnip, str) and len(lsnip.strip()) > 20
    assert "launch_async_job" in lsnip and spec.job_id in lsnip
    assert not _f18_has_long_sleep(ast.parse(lsnip), limit=300)
    assert isinstance(psnip, str) and len(psnip.strip()) > 20 and "poll_async_job" in psnip
    assert str(spec.work_dir) in psnip or spec.work_dir.name in psnip
    assert not _f18_has_long_sleep(ast.parse(psnip), limit=300)
    cmds = hr.render_cli_commands(spec)
    assert isinstance(cmds, dict) and len(cmds) >= 2
    assert all(isinstance(k, str) and k.strip() and isinstance(v, list) and v
               and all(isinstance(t, str) and t.strip() for t in v) for k, v in cmds.items())
    comb = " ".join(f"{k} {' '.join(v)}" for k, v in cmds.items()).lower()
    assert "google-colab-cli" in comb and re.search(r"\bagy\b", comb) is not None
    assert any(t in comb for t in ("delete_runtime", "delete-runtime", "delete", "unassign"))


# --- F18: Dual-Folder Drive Sync, Turnkey Notebooks & Local Handoff Kit (6 Tests) ---


@pytest.mark.tier1
def test_f18_colab_constants_and_build_all_notebooks_nbformat_v4(e2e_workspace: Path) -> None:
    """Colab exports dual Drive folder constants and builds all 4 nbformat v4 notebooks."""
    import strataq.colab as colab_pkg
    from strataq.colab.notebook_builder import build_all_notebooks

    assert colab_pkg.DEFAULT_DRIVE_PROJECT_FOLDER_ID == DRIVE_FOLDER_ID
    assert colab_pkg.DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID == COLAB_NOTEBOOKS_FOLDER_ID
    assert colab_pkg.COLAB_NOTEBOOK_MIME_TYPE == COLAB_NOTEBOOK_MIME_TYPE
    out_dir = e2e_workspace / "generated_notebooks"
    built = build_all_notebooks(out_dir, drive_folder_id=DRIVE_FOLDER_ID,
                                colab_notebooks_folder_id=COLAB_NOTEBOOKS_FOLDER_ID)
    assert not isinstance(built, (list, tuple, dict)) or len(built) == 4
    for name in _NB_NAMES:
        nb = json.loads((out_dir / name).read_text("utf-8"))
        minor, cells = nb.get("nbformat_minor"), nb.get("cells")
        assert isinstance(nb, dict) and nb.get("nbformat") == 4
        assert isinstance(minor, int) and not isinstance(minor, bool) and minor >= 0
        assert isinstance(nb.get("metadata"), dict) and isinstance(cells, list) and len(cells) >= 2
        assert all(c.get("cell_type") in {"code", "markdown", "raw"}
                   and isinstance(c.get("metadata"), dict) for c in cells)
        assert any(c["cell_type"] == "code" and _f18_src(c).strip() for c in cells)


@pytest.mark.tier1
def test_f18_validate_notebook_and_ast_quota_safety_generated_and_repo(
    e2e_workspace: Path, notebooks_dir: Path
) -> None:
    """All 4 generated & 4 repo notebooks pass validate_notebook and AST safety audits."""
    from strataq.colab.notebook_builder import build_all_notebooks, validate_notebook

    gen_dir = e2e_workspace / "validated_notebooks"
    build_all_notebooks(gen_dir, drive_folder_id=DRIVE_FOLDER_ID,
                        colab_notebooks_folder_id=COLAB_NOTEBOOKS_FOLDER_ID)
    assert all((notebooks_dir / n).is_file() for n in _NB_NAMES)
    for nb_p in [gen_dir / n for n in _NB_NAMES] + [notebooks_dir / n for n in _NB_NAMES]:
        res = validate_notebook(nb_p)
        if isinstance(res, (bool, list)):
            assert res is True if isinstance(res, bool) else not res
        elif res is not None:
            flg = extract_field(res, "valid", "is_valid", "ok", "passed", default=_MISSING)
            errs = extract_field(res, "errors", "violations", "issues", default=_MISSING)
            assert flg is not _MISSING or errs is not _MISSING
            assert (flg is _MISSING or flg is True) and (
                errs is _MISSING or (isinstance(errs, (list, tuple, set)) and not errs)
            )
        code_cells = [c for c in json.loads(nb_p.read_text("utf-8"))["cells"]
                      if c.get("cell_type") == "code"]
        assert code_cells
        has_flush, has_unassign = False, False
        for idx, cell in enumerate(code_cells):
            tree = ast.parse(_f18_src(cell), filename=f"{nb_p.name}:cell{idx}")
            assert not _f18_has_os_sync(tree), f"Unsafe os.sync() in {nb_p.name}:{idx}"
            has_flush |= any(
                (isinstance(n, ast.Attribute) and n.attr == "flush_and_unmount")
                or (isinstance(n, ast.Name) and n.id == "flush_and_unmount")
                for n in ast.walk(tree)
            )
            has_unassign |= _f18_unassign_in_finally(tree)
        assert has_flush is True and has_unassign is True


@pytest.mark.tier1
def test_f18_notebooks_reference_dual_drive_folders_qwen4_and_repo(
    e2e_workspace: Path, notebooks_dir: Path
) -> None:
    """Generated & committed notebooks reference both Drive IDs, repo slug, and Qwen4-35B."""
    from strataq.colab.notebook_builder import build_all_notebooks

    gen_dir = e2e_workspace / "target_check_notebooks"
    build_all_notebooks(gen_dir, drive_folder_id=DRIVE_FOLDER_ID,
                        colab_notebooks_folder_id=COLAB_NOTEBOOKS_FOLDER_ID)
    cues = {"00_infra_benchmark.ipynb": ("benchmark",),
            "01_verify_and_smoke_test.ipynb": ("smoke", "verify"),
            "02_train_strataq_qwen4.ipynb": ("train",), "03_eval_strataq_qwen4.ipynb": ("eval",)}
    for _, bdir in (("generated", gen_dir), ("repo", notebooks_dir)):
        parts: list[str] = []
        for name in _NB_NAMES:
            nb = json.loads((bdir / name).read_text("utf-8"))
            full = "\n".join(_f18_src(c) for c in nb["cells"])
            code = "\n".join(_f18_src(c) for c in nb["cells"] if c.get("cell_type") == "code")
            parts.append(full)
            assert DRIVE_FOLDER_ID in full and "CHEN-CR-JS/StrataQ" in full
            assert "qwen4" in full.lower() and "qwen3.6" not in code.lower()
            assert "qwen3_5_moe" not in code.lower() and any(c in full.lower() for c in cues[name])
            assert name == "00_infra_benchmark.ipynb" or "Qwen4-35B-A3B" in full
        suite = "\n".join(parts)
        assert COLAB_NOTEBOOKS_FOLDER_ID in suite and "Qwen4-35B-A3B" in suite


@pytest.mark.tier1
def test_f18_offline_drive_sync_dual_folders_and_colab_mime(
    e2e_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline sync-drive status/push/push-notebooks targets both Drive IDs + Colab MIME."""
    import strataq.colab.drive_sync as drive_sync_mod
    from strataq.colab.notebook_builder import build_all_notebooks

    assert any(not k.startswith("_") and callable(v) for k, v in vars(drive_sync_mod).items())
    fake_bin, call_log = e2e_workspace / "fake_bin", e2e_workspace / "fake_gdrive_calls.jsonl"
    _f18_fake_gdrive(fake_bin, call_log)
    fake_path = f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    monkeypatch.setenv("PATH", fake_path)
    monkeypatch.setenv("MEMT_FAKE_GDRIVE_LOG", str(call_log))
    env = {"PATH": fake_path, "MEMT_FAKE_GDRIVE_LOG": str(call_log)}
    art_dir, nb_dir = e2e_workspace / "push_artifacts", e2e_workspace / "push_notebooks"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "adapter_meta.json").write_text(json.dumps({"model": "Qwen4-35B-A3B"}), "utf-8")
    build_all_notebooks(nb_dir, drive_folder_id=DRIVE_FOLDER_ID,
                        colab_notebooks_folder_id=COLAB_NOTEBOOKS_FOLDER_ID)

    def _run_sync(args: list[str]) -> list[list[str]]:
        before = (len([ln for ln in call_log.read_text("utf-8").splitlines() if ln.strip()])
                  if call_log.is_file() else 0)
        res = run_cli(["sync-drive", *args], cwd=e2e_workspace, env=env)
        assert res.returncode == 0, f"stderr={res.stderr!r}"
        calls = [json.loads(ln) for ln in call_log.read_text("utf-8").splitlines()
                 if ln.strip()][before:]
        assert calls and all(isinstance(c, list) for c in calls)
        return calls

    calls_st = _run_sync(["--action", "status", "--folder-id", DRIVE_FOLDER_ID,
                          "--notebooks-folder-id", COLAB_NOTEBOOKS_FOLDER_ID])
    assert any(DRIVE_FOLDER_ID in " ".join(c) for c in calls_st)
    calls_p = _run_sync(["--action", "push", "--folder-id", DRIVE_FOLDER_ID,
                         "--local-dir", str(art_dir)])
    assert any(DRIVE_FOLDER_ID in s and (
        "adapter_meta.json" in s or str(art_dir) in s or art_dir.name in s
    ) for s in (" ".join(c) for c in calls_p))
    calls_nb = _run_sync(["--action", "push-notebooks", "--folder-id", DRIVE_FOLDER_ID,
                          "--notebooks-folder-id", COLAB_NOTEBOOKS_FOLDER_ID,
                          "--local-dir", str(nb_dir)])
    nb_s = [" ".join(c) for c in calls_nb]
    assert all(any(n in s and COLAB_NOTEBOOKS_FOLDER_ID in s and COLAB_NOTEBOOK_MIME_TYPE in s
                   for s in nb_s) for n in _NB_NAMES)


@pytest.mark.tier1
def test_f18_colab_bootstrap_shell_and_headless_run_script(scripts_dir: Path) -> None:
    """colab_bootstrap.sh passes bash -n and colab_headless_run.py passes AST + --help."""
    bsh, hpy = scripts_dir / "colab_bootstrap.sh", scripts_dir / "colab_headless_run.py"
    assert bsh.is_file() and hpy.is_file()
    sh_txt, py_txt = bsh.read_text("utf-8"), hpy.read_text("utf-8")
    assert len(sh_txt.strip()) > 100 and sh_txt.startswith("#!") and len(py_txt.strip()) > 100
    sh_p = subprocess.run(["bash", "-n", str(bsh)], capture_output=True, text=True,
                          check=False, timeout=15.0)
    assert sh_p.returncode == 0, f"bash -n failed: {sh_p.stderr!r}"
    assert re.search(r"\buv\b", sh_txt) is not None and "HF_XET_HIGH_PERFORMANCE" in sh_txt
    assert ("wheel" in sh_txt.lower() or "cache" in sh_txt.lower())
    assert DRIVE_FOLDER_ID in sh_txt or "drive" in sh_txt.lower()
    assert any(isinstance(n, ast.FunctionDef) for n in ast.walk(ast.parse(py_txt, str(hpy))))
    assert "headless_runner" in py_txt or any(
        t in py_txt for t in ("launch_async_job", "poll_async_job", "run_with_outer_teardown")
    )
    env = os.environ.copy()
    ex = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{ex}" if ex else str(SRC_DIR)
    hp = subprocess.run([sys.executable, str(hpy), "--help"], capture_output=True, text=True,
                        env=env, check=False, timeout=15.0)
    assert hp.returncode == 0 and "usage" in (hp.stdout + hp.stderr).lower()


@pytest.mark.tier1
def test_f18_validate_handoff_kit_and_checked_in_artifacts(repo_root: Path) -> None:
    """validate_handoff_kit and Method 2A checked-in local handoff artifacts pass audit."""
    from strataq.colab.headless_runner import COLAB_MCP_ENDPOINT, validate_handoff_kit

    report = validate_handoff_kit(repo_root)
    assert isinstance(report, dict) and report
    fired = 0
    vf = extract_field(report, "valid", "ok", "is_valid", "passed", "ready", default=_MISSING)
    if vf is not _MISSING:
        assert vf is True
        fired += 1
    for ek in ("errors", "missing", "missing_files", "failures", "issues"):
        if ek in report:
            assert not report[ek]
            fired += 1
    ok_st = {"ok", "valid", "passed", "pass", "ready"}
    for ck in ("checks", "files", "artifacts"):
        if isinstance((sub := report.get(ck)), Mapping):
            assert sub
            for v in sub.values():
                if not isinstance(v, Mapping):
                    is_f = ck in ("files", "artifacts") and isinstance(v, (str, Path))
                    ok_v = (v is True
                            or (isinstance(v, str) and v.strip().lower() in ok_st)
                            or (is_f and (Path(v).is_file() or (repo_root / v).is_file())))
                    assert ok_v, f"Invalid check value: {v!r}"
                    continue
                bvs = [v[k] for k in ("ok", "exists", "valid", "passed", "present") if k in v]
                sv = extract_field(v, "status", "state", default=_MISSING)
                s = sv.strip().lower() if isinstance(sv, str) else ""
                assert (all(x is True for x in bvs) and s not in _F17_FAIL) if bvs else s in ok_st
                assert not any(v.get(ek) for ek in ("error", "errors", "missing"))
            fired += 1
    assert fired >= 1, f"Vacuous validate_handoff_kit report: {report!r}"
    docs = (repo_root / "docs" / "COLAB_AUTO_SETUP.md").read_text("utf-8")
    assert len(docs.strip()) >= 200 and re.search(r"\bagy\b", docs, re.IGNORECASE) is not None
    toks = (COLAB_MCP_ENDPOINT, DRIVE_FOLDER_ID, COLAB_NOTEBOOKS_FOLDER_ID, "google-colab-cli",
            "serverUrl", "colaboratory.googleapis.com", "300",
            "create_runtime", "delete_runtime", "unassign")
    assert all(tok in docs for tok in toks)
    skill = (repo_root / ".agents/skills/colab-autonomous-gpu/SKILL.md").read_text("utf-8")
    slow = skill.strip().lower()
    assert len(slow) >= 100 and "colaboratory" in slow and ("300" in skill or "async" in slow)
    assert any(t in skill for t in ("serverUrl", COLAB_MCP_ENDPOINT, "google-colab-cli"))
    assert "delete_runtime" in slow and ("unassign" in slow or "flush_and_unmount" in slow)
    mcp_cfg = json.loads((repo_root / "configs/colab_mcp_config.example.json").read_text("utf-8"))
    assert isinstance(mcp_cfg, dict) and _f18_has_kv(mcp_cfg, "serverUrl", COLAB_MCP_ENDPOINT)
    assert (repo_root / "scripts" / "colab_headless_run.py").is_file()
    assert all((repo_root / "notebooks" / n).is_file()
               and (repo_root / "notebooks" / n).stat().st_size > 0 for n in _NB_NAMES)
