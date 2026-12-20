"""Tier 2 E2E boundary & corner-case tests for Features F14-F18.

Covers F14 (Eval Metrics & Summary), F15 (Unified CLI Negative Paths),
F16 (Transfer Speed Benchmark & Storage Strategy), F17 (Double-Layer Quota-Safe
Colab Controller & 300s-Safe Option 2 Headless Runner), and F18 (Notebook
Validator, Offline Dual-Folder Drive Sync & Method 2A Local Handoff Kit).
Zero top-level imports of `strataq`, `memt_qwen4`, `torch`, `transformers`, `sglang`, `numpy`, or `safetensors`.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import importlib
import inspect
import json
import math
import os
import re
import shutil
import signal
import stat
import sys
import time
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any

import pytest

from ..harness import (
    COLAB_NOTEBOOK_MIME_TYPE,
    COLAB_NOTEBOOKS_FOLDER_ID,
    DRIVE_FOLDER_ID,
    CLIResult,
    RuntimeHookRecorder,
    build_sample_benchmark_report_dict,
    build_tiny_config_dict,
    extract_field,
    make_deterministic_state_tensors,
    run_cli,
)

_SUCCESS_STATES = frozenset({"ok", "success", "succeeded", "completed"})
_ECHOED_FLUSH_KEYS = frozenset({"drive_flush_latency_s", "flush_latency_s", "flush_latency", "measured_flush_latency_s", "drive_flush_latency", "flush_latency_seconds"})
_TOKEN_REPLACEMENTS = {"unassign": "memt_noop_teardown", "flush_and_unmount": "memt_noop_drive_step"}


def _noop_sleep(*_args: Any, **_kwargs: Any) -> None:
    """Zero-delay sleep stub for injected outer teardown lifecycle tests."""


def _as_mapping(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(attrs := getattr(obj, "__dict__", None), dict):
        return dict(attrs)
    raise TypeError(f"Expected mapping/dataclass/object, got {type(obj).__name__!r}")


def _collect_numeric_values(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, Mapping):
        return [v for val in obj.values() for v in _collect_numeric_values(val)]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _collect_numeric_values(dataclasses.asdict(obj))
    if isinstance(obj, (list, tuple, set)):
        return [v for item in obj for v in _collect_numeric_values(item)]
    if isinstance(attrs := getattr(obj, "__dict__", None), dict):
        return _collect_numeric_values(attrs)
    return []


def _flatten_text(obj: Any, *, include_keys: bool = True) -> str:
    if isinstance(obj, (str, Enum)):
        return obj if isinstance(obj, str) else str(obj.value)
    if isinstance(obj, Mapping):
        return " ".join(p for k, v in obj.items() for p in ((str(k), _flatten_text(v, include_keys=True)) if include_keys else (_flatten_text(v, include_keys=False),)) if p)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _flatten_text(dataclasses.asdict(obj), include_keys=include_keys)
    if isinstance(obj, (list, tuple, set)):
        return " ".join(p for item in obj if (p := _flatten_text(item, include_keys=include_keys)))
    return _flatten_text(attrs, include_keys=include_keys) if isinstance(attrs := getattr(obj, "__dict__", None), dict) else ""


def _flatten_values(obj: Any) -> str:
    return _flatten_text(obj, include_keys=False)


def _strip_keys(obj: Any, keys: set[str] | frozenset[str]) -> Any:
    if isinstance(obj, Mapping):
        return {k: _strip_keys(v, keys) for k, v in obj.items() if k not in keys}
    return [_strip_keys(v, keys) for v in obj] if isinstance(obj, list) else obj


def _normalize_for_equality(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _normalize_for_equality(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _normalize_for_equality(dataclasses.asdict(obj))
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_equality(v) for v in obj]
    if isinstance(obj, set):
        return sorted((_normalize_for_equality(v) for v in obj), key=lambda x: json.dumps(x, sort_keys=True))
    if isinstance(attrs := getattr(obj, "__dict__", None), dict):
        return _normalize_for_equality(attrs)
    return repr(obj)


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


# --- F14-F16 helpers ---


def _f14_extract_score(result: Any) -> float:
    val = (
        float(result)
        if isinstance(result, (bool, int, float))
        else float(extract_field(result, "score", "abstention_score", "update_score", "accuracy", "f1", "value"))
    )
    assert math.isfinite(val) and 0.0 <= val <= 1.0, f"Score out of [0, 1]: {val!r}"
    return val


def _f14_call_abstention(fn: Any, prediction: str, *, should_abstain: bool, reference: str | None) -> float:
    params = [p for p in inspect.signature(fn).parameters.values() if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)]
    assert len(params) >= 2, f"score_abstention must accept >= 2 params, got {[p.name for p in params]}"
    kw: dict[str, Any] = {}
    used_pred = used_flag = used_ref = False
    for idx, p in enumerate(params):
        low = p.name.lower()
        if not used_pred and (idx == 0 or any(k in low for k in ("pred", "response", "output", "text"))):
            kw[p.name], used_pred = prediction, True
        elif not used_flag and any(k in low for k in ("abstain", "abstent", "unanswer", "unknown", "refuse", "refusal", "no_answer", "not_answer")):
            kw[p.name], used_flag = should_abstain, True
        elif not used_flag and any(k in low for k in ("answerable", "has_answer", "known", "expect_answer")):
            kw[p.name], used_flag = (not should_abstain), True
        elif not used_ref and (
            "ref" in low.split("_") or any(k in low for k in ("reference", "gold", "target", "expected", "ground_truth"))
            or ("answer" in low and not any(k in low for k in ("answerable", "unanswer", "has_answer")))
        ):
            used_ref = True
            if reference is not None or p.default is inspect.Parameter.empty:
                kw[p.name] = "" if reference is None else reference
    if not used_flag and params[1].name not in kw:
        kw[params[1].name] = should_abstain
    return _f14_extract_score(fn(**kw))


def _f14_call_update(fn: Any, prediction: str, *, updated_fact: str, outdated_fact: str) -> float:
    params = [p for p in inspect.signature(fn).parameters.values() if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)]
    assert len(params) >= 3, f"score_update_tracking must accept >= 3 params, got {[p.name for p in params]}"
    kw: dict[str, Any] = {}
    used_pred = used_new = used_old = False
    for idx, p in enumerate(params):
        low = p.name.lower()
        if not used_old and ("old" in low.split("_") or low.startswith("old") or any(k in low for k in ("outdated", "stale", "prev", "prior", "superseded", "obsolete"))):
            kw[p.name], used_old = outdated_fact, True
        elif not used_new and any(k in low for k in ("new", "updated", "current", "latest", "expected", "gold", "target", "ref", "ground_truth", "correct")):
            kw[p.name], used_new = updated_fact, True
        elif not used_pred and (idx == 0 or any(k in low for k in ("pred", "response", "output", "answer", "text"))):
            kw[p.name], used_pred = prediction, True
    return _f14_extract_score(fn(**kw) if (used_pred and used_new and used_old) else fn(prediction, updated_fact, outdated_fact))


def _f14_call_summarize(
    metrics_mod: Any, records: list[dict[str, Any]], baseline: list[dict[str, Any]] | None = None
) -> Any:
    fn = metrics_mod.summarize_eval_report
    try:
        return fn(records) if baseline is None else fn(records, baseline_results=baseline)
    except (TypeError, AttributeError):
        pass
    dc_cands = [
        o for _, o in inspect.getmembers(metrics_mod, inspect.isclass)
        if dataclasses.is_dataclass(o) and {"category", "score"}.issubset({f.name for f in dataclasses.fields(o)})
    ]
    assert dc_cands, "summarize_eval_report rejected dicts and no compatible result dataclass exists"
    rcls, fnames = dc_cands[0], {f.name for f in dataclasses.fields(dc_cands[0])}
    conv = [rcls(**{k: v for k, v in rec.items() if k in fnames}) for rec in records]
    if baseline is None:
        return fn(conv)
    return fn(conv, baseline_results=[rcls(**{k: v for k, v in rec.items() if k in fnames}) for rec in baseline])


def _f15_assert_cli_failure(result: CLIResult, *, expected_tokens: tuple[str, ...], forbid_traceback: bool = False) -> str:
    assert result.returncode != 0, f"Expected non-zero exit for {result.command!r}, got 0"
    combined = f"{result.stdout}\n{result.stderr}"
    assert combined.strip(), f"CLI exited {result.returncode} with empty stdout+stderr"
    for fatal in ("ModuleNotFoundError", "SyntaxError", "IndentationError"):
        assert fatal not in combined, f"CLI crashed with {fatal}: {combined[:800]}"
    if forbid_traceback:
        assert "Traceback (most recent call last)" not in combined, f"Unexpected traceback: {combined[:800]}"
    assert any(tok in combined.lower() for tok in expected_tokens), f"Missing {expected_tokens!r} in {combined[:600]!r}"
    return combined


def _f16_build_report(benchmark_mod: Any, payload: Mapping[str, Any]) -> Any:
    cls = benchmark_mod.TransferBenchmarkReport
    return cls.from_dict(dict(payload)) if callable(getattr(cls, "from_dict", None)) else cls(**payload)


# --- F17-F18 subprocess, watchdog, notebook & handoff-kit helpers ---


def _cleanup_pid_file(pid_file: Path) -> None:
    if not pid_file.exists():
        return
    try:
        parts = pid_file.read_text(encoding="utf-8").strip().split(",")
        pid, pgid = int(parts[0]), int(parts[1]) if len(parts) > 1 else int(parts[0])
    except (OSError, ValueError):
        return
    if pgid > 1 and pgid != os.getpgid(0):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if pid > 1 and pid != os.getpid():
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _read_pid_file(pid_file: Path) -> int:
    assert pid_file.is_file(), f"Child never wrote PID file {pid_file}"
    pid = int(pid_file.read_text(encoding="utf-8").strip().split(",")[0])
    assert pid > 1 and pid != os.getpid()
    return pid


def _assert_pid_reaped(pid: int, timeout: float = 1.5) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    raise AssertionError(f"Child PID {pid} was still alive/unreaped after {timeout:.2f}s")


def _load_status_json(out_dir: Path, result: Any) -> dict[str, Any]:
    cand = out_dir / "status.json"
    if not cand.is_file() and (alt := extract_field(result, "status_path", "status_file", default=None)) is not None:
        cand = Path(alt)
    assert cand.is_file(), f"Expected status.json at {cand}"
    parsed = json.loads(cand.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict) and parsed
    return parsed


def _run_watchdog_case(
    out_dir: Path, pid_file: Path, script: str, *, max_wall: float, stall_timeout: float,
    recorder: RuntimeHookRecorder, flag_keys: tuple[str, ...], text_tokens: tuple[str, ...],
) -> None:
    from strataq.colab.controller import ColabRunConfig, run_quota_safe_job

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ColabRunConfig(
        command=[sys.executable, "-c", script], drive_output_dir=str(out_dir),
        max_wall_minutes=max_wall, stall_timeout_minutes=stall_timeout,
        auto_unassign=True, flush_sleep_seconds=0,
    )
    try:
        t0 = time.monotonic()
        result = run_quota_safe_job(cfg, runtime_hooks=recorder.as_hooks())
        assert time.monotonic() - t0 < 12.0
        _assert_pid_reaped(_read_pid_file(pid_file))
        assert extract_field(result, "returncode", "return_code", "exit_code") != 0
        status_data = _load_status_json(out_dir, result)
        assert str(extract_field(status_data, "status", "state", "outcome")).lower() not in _SUCCESS_STATES
        flagged = any(extract_field(status_data, k, default=False) is True for k in flag_keys) or any(
            tok in _flatten_text(status_data).lower() for tok in text_tokens
        )
        assert flagged, f"Watchdog kill not recorded in status.json: {status_data!r}"
        assert recorder.flush_called and recorder.unassign_called and recorder.flush_preceded_unassign
    finally:
        _cleanup_pid_file(pid_file)


def _make_outer_spec(hr_mod: Any, workspace: Path, job_id: str, *, max_wall: float = 1.0, stall: float = 1.0) -> Any:
    return hr_mod.HeadlessJobSpec(
        job_id=job_id, command=[sys.executable, "-c", "print('ok')"],
        work_dir=str(workspace / f"{job_id}_w"), drive_output_dir=str(workspace / f"{job_id}_d"),
        gpu_sku="A100_80GB", max_wall_minutes=max_wall, stall_timeout_minutes=stall,
        mcp_poll_interval_seconds=1, mcp_call_budget_seconds=120,
    )


def _make_poll_status(
    hr_mod: Any, *, state: str, stalled: bool, running: bool, returncode: int | None, elapsed: float
) -> Any:
    cls = getattr(hr_mod, "AsyncJobStatus", None)
    done = not running
    vals: dict[str, Any] = {
        "state": state, "status": state, "stalled": stalled, "is_stalled": stalled,
        "running": running, "is_running": running, "alive": running, "pid_alive": running,
        "returncode": returncode, "return_code": returncode, "exit_code": returncode,
        "elapsed_seconds": elapsed, "elapsed": elapsed, "log_tail": "worker tick\n",
        "tail": "worker tick\n", "stdout_tail": "worker tick\n", "job_dir": "/tmp/job",
        "work_dir": "/tmp/job", "pid": 999999, "job_id": "outer-case-c",
        "done": done, "finished": done, "completed": done, "terminal": done, "is_terminal": done,
        "error": ("job stalled" if stalled else None),
        "status_data": {"state": state, "status": state, "stalled": stalled, "returncode": returncode},
    }
    if inspect.isclass(cls):
        params = inspect.signature(cls).parameters
        kw_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        matched = {n: vals[n] for n, p in params.items() if p.kind in kw_kinds and n in vals}
        var_kinds = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        if all(p.default is not inspect.Parameter.empty or p.kind in var_kinds or n in matched for n, p in params.items()):
            return cls(**matched)
    return type("_PollStatus", (), vals)()


def _assert_not_alive_or_running(st_obj: Any) -> None:
    st_map = _as_mapping(st_obj)
    if not isinstance(st_obj, Mapping):
        st_map.update({k: v for k in ("pid_alive", "alive", "is_alive", "running", "is_running", "state", "status") if k not in st_map and (v := getattr(st_obj, k, None)) is not None})
    live_keys = [k for k in ("pid_alive", "alive", "is_alive", "running", "is_running") if st_map.get(k) is not None]
    assert all(st_map[k] is False for k in live_keys), f"Expected all liveness flags False, got {st_map!r}"
    states = [s for k in ("state", "status") if (v := st_map.get(k)) is not None and (s := str(v.value if isinstance(v, Enum) else v).strip().lower())]
    assert all(s not in (*_SUCCESS_STATES, "running") for s in states), f"Unexpected active/success state in {st_map!r}"
    assert live_keys or states, f"Status lacked explicit liveness=False or non-running state: {st_map!r}"


def _nb_cell_source_str(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def _nb_code_cell(lines: list[str]) -> dict[str, Any]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def _strip_token_preserving_ast(nb_dict: dict[str, Any], token: str) -> bool:
    replacement = _TOKEN_REPLACEMENTS.get(token.lower(), "memt_noop_removed")
    pattern = re.compile(re.escape(token), flags=re.IGNORECASE)
    changed = False
    for cell in nb_dict.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        replaced, count = pattern.subn(replacement, _nb_cell_source_str(cell))
        if count:
            changed = True
            cell["source"] = replaced.splitlines(keepends=True) if isinstance(cell.get("source"), list) else replaced
    return changed


def _verify_all_code_cells_parse(nb_dict: dict[str, Any]) -> list[ast.Module]:
    trees = [
        ast.parse(
            "\n".join("" if ln.lstrip().startswith(("!", "%")) else ln for ln in _nb_cell_source_str(c).splitlines()),
            filename=f"cell_{i}.py",
        )
        for i, c in enumerate(nb_dict.get("cells", []))
        if c.get("cell_type") == "code"
    ]
    assert trees, "Notebook must contain >= 1 code cell"
    return trees


def _assert_validation_passed(res: Any, label: str) -> None:
    if res is None:
        return
    if isinstance(res, bool):
        assert res is True, f"{label}: validator returned False"
        return
    if isinstance(res, (list, tuple)):
        assert len(res) == 0, f"{label}: unexpected errors {res!r}"
        return
    data = _as_mapping(res)
    for k in ("valid", "ok", "passed", "is_valid"):
        if k in data:
            assert data[k] is True, f"{label}: {k}={data[k]!r} ({data!r})"
    for k in ("errors", "issues", "missing", "failures"):
        if k in data and data[k] is not None:
            assert len(data[k]) == 0, f"{label}: non-empty {k}={data[k]!r}"


def _assert_validation_rejected(
    fn: Any, target: Path, expected_keywords: tuple[str, ...], extra_exc: tuple[type[BaseException], ...] = ()
) -> None:
    try:
        res = fn(target)
    except (ValueError, SyntaxError, FileNotFoundError, json.JSONDecodeError, *extra_exc) as exc:
        msg = str(exc).lower()
        assert msg.strip() and any(kw in msg for kw in expected_keywords), f"Error {msg!r} missing {expected_keywords!r}"
        return
    assert res is not None, f"Validator returned None without rejecting invalid {target}"
    if isinstance(res, bool):
        assert res is False, f"Validator unexpectedly returned True for invalid {target}"
        return
    if isinstance(res, (list, tuple)):
        assert res and any(kw in " ".join(str(x) for x in res).lower() for kw in expected_keywords)
        return
    data = _as_mapping(res)
    failed = any(data.get(k) is False for k in ("valid", "ok", "passed", "is_valid"))
    errs = [data[k] for k in ("errors", "issues", "missing", "failures") if k in data and data[k]]
    assert failed or errs, f"Validator did not reject invalid {target}: {data!r}"
    assert any(kw in _flatten_text(data).lower() for kw in expected_keywords), f"Rejection missing {expected_keywords!r}: {data!r}"


def _module_exceptions(mod: Any) -> tuple[type[BaseException], ...]:
    return tuple(o for _, o in inspect.getmembers(mod, inspect.isclass) if issubclass(o, Exception) and o.__module__ == mod.__name__)


def _build_baseline_notebook(workspace: Path) -> tuple[Any, dict[str, Any], tuple[type[BaseException], ...]]:
    nb_mod = importlib.import_module("strataq.colab.notebook_builder")
    out_dir = workspace / "base_nbs"
    nb_mod.build_all_notebooks(out_dir, drive_folder_id=DRIVE_FOLDER_ID, colab_notebooks_folder_id=COLAB_NOTEBOOKS_FOLDER_ID)
    nb_path = out_dir / "02_train_strataq_qwen4.ipynb"
    if not nb_path.is_file():
        cands = sorted(out_dir.glob("*.ipynb"))
        assert cands, f"build_all_notebooks produced no .ipynb files in {out_dir}"
        nb_path = cands[0]
    _assert_validation_passed(nb_mod.validate_notebook(nb_path), f"baseline {nb_path.name}")
    return nb_mod, json.loads(nb_path.read_text(encoding="utf-8")), _module_exceptions(nb_mod)


def _build_calibrated_handoff_repo(repo_dir: Path) -> tuple[Any, tuple[type[BaseException], ...]]:
    nb_mod = importlib.import_module("strataq.colab.notebook_builder")
    hr_mod = importlib.import_module("strataq.colab.headless_runner")
    nb_mod.build_all_notebooks(
        repo_dir / "notebooks", drive_folder_id=DRIVE_FOLDER_ID, colab_notebooks_folder_id=COLAB_NOTEBOOKS_FOLDER_ID
    )
    for sub in ("docs", ".agents/skills/colab-autonomous-gpu", "configs", "scripts"):
        (repo_dir / sub).mkdir(parents=True, exist_ok=True)
    (repo_dir / "docs" / "COLAB_AUTO_SETUP.md").write_text(
        "# Colab Auto Setup — Method 2A (Local Desktop Antigravity + Colab MCP / google-colab-cli)\n\n"
        "1. Run `google-colab-cli` with `colaboratory` OAuth scope and enable GCP `colaboratory.googleapis.com` API.\n"
        "2. Add `serverUrl`: `https://colaboratory.googleapis.com/mcp` to local `mcp_config.json`.\n"
        "3. Bypass 300s `execute_code` timeout via async `launch_async_job` + `poll_async_job`.\n"
        f"4. Lifecycle: `create_runtime` -> Drive sync (`{DRIVE_FOLDER_ID}`, "
        f"`{COLAB_NOTEBOOKS_FOLDER_ID}`, `application/vnd.google.colaboratory`) -> "
        "`delete_runtime` + inner `runtime.unassign()` + `drive.flush_and_unmount()`. Secondary: Colab Terminal `agy`. Keep local machine lightweight (no local weights/datasets/PyTorch; heavy files stay on Google Drive <-> Colab /content).\n",
        encoding="utf-8",
    )
    (repo_dir / ".agents" / "skills" / "colab-autonomous-gpu" / "SKILL.md").write_text(
        "---\nname: colab-autonomous-gpu\ndescription: Method 2A autonomous Colab GPU orchestration.\n---\n\n"
        "# Colab Autonomous GPU Skill (Method 2A)\n"
        "- Local Desktop Antigravity + Colab MCP (`serverUrl`: `https://colaboratory.googleapis.com/mcp`) + "
        "`google-colab-cli` (`colaboratory` scope, `colaboratory.googleapis.com` API).\n"
        "- 300s `execute_code` async launch/poll (`launch_async_job`, `poll_async_job`), "
        f"`create_runtime` -> Drive sync (`{DRIVE_FOLDER_ID}`, `{COLAB_NOTEBOOKS_FOLDER_ID}`) -> "
        "`delete_runtime` + `runtime.unassign()`. Keep local machine lightweight (no local weights/datasets/PyTorch; heavy files stay on Google Drive <-> Colab /content).\n",
        encoding="utf-8",
    )
    _write_json(
        repo_dir / "configs" / "colab_mcp_config.example.json",
        {"mcpServers": {"colab": {"serverUrl": "https://colaboratory.googleapis.com/mcp"}}},
    )
    (repo_dir / "scripts" / "colab_headless_run.py").write_text(
        '"""Method 2A headless Colab runner (300s-safe async launch/poll + delete_runtime)."""\n'
        "from strataq.colab.headless_runner import HeadlessJobSpec, launch_async_job, poll_async_job, run_with_outer_teardown\n\n"
        'def main() -> None:\n    pass\n\nif __name__ == "__main__":\n    main()\n',
        encoding="utf-8",
    )
    (repo_dir / "scripts" / "colab_bootstrap.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\necho ok\n", encoding="utf-8")
    _assert_validation_passed(hr_mod.validate_handoff_kit(repo_dir), "calibrated handoff repo")
    return hr_mod, _module_exceptions(hr_mod)


# --- Group A: Feature F14 — Evaluation Harness, Memory Benchmarks & Metrics (5 tests) ---


@pytest.mark.tier2
def test_f14_exact_match_and_token_f1_empty_whitespace_punctuation_edges() -> None:
    """F14.1: exact_match & token_f1 handle empty, whitespace, punctuation, and symmetry cleanly."""
    from strataq.eval.metrics import exact_match, token_f1

    em_empty, f1_empty = float(exact_match("", "")), float(token_f1("", ""))
    assert em_empty in (0.0, 1.0) and f1_empty in (0.0, 1.0)
    for a, b in (("   \t\n  ", ""), ("", "  \n "), ("   ", "\t\t")):
        assert float(exact_match(a, b)) == em_empty and float(token_f1(a, b)) == pytest.approx(f1_empty, abs=1e-9)

    for a, b in (("", "memmy"), ("memmy", ""), ("  \t\n ", "memmy"), ("memmy", "   "), ("...!!!???", "memmy"), ("memmy", ".,;:")):
        assert float(exact_match(a, b)) == 0.0 and float(token_f1(a, b)) == 0.0

    for a, b in (("  Kitten,  Named:  MEMMY!! ", "kitten named memmy"), ("MEMMY.\n", "  memmy  ")):
        assert float(exact_match(a, b)) == 1.0 and float(exact_match(b, a)) == 1.0
        assert float(token_f1(a, b)) == pytest.approx(1.0, abs=1e-9) and float(token_f1(b, a)) == pytest.approx(1.0, abs=1e-9)

    # Unique tokens: overlap 2 of 2 pred / 3 ref => exact F1 = 4/5 = 0.8.
    assert float(exact_match("Kitten, MEMMY!", "kitten named memmy")) == 0.0
    assert float(token_f1("Kitten, MEMMY!", "kitten named memmy")) == pytest.approx(0.8, abs=1e-6)
    assert float(token_f1("kitten named memmy", "Kitten, MEMMY!")) == pytest.approx(0.8, abs=1e-6)
    assert float(exact_match("alpha, beta!", "gamma; delta.")) == 0.0 and float(token_f1("alpha, beta!", "gamma; delta.")) == 0.0


@pytest.mark.tier2
def test_f14_score_abstention_false_positive_and_hallucination_edges() -> None:
    """F14.2: score_abstention penalizes both hallucinations and false-positive abstentions."""
    from strataq.eval.metrics import score_abstention

    for txt in ("I don't know. That information was not provided in the context.", "I cannot answer because no details were given."):
        assert _f14_call_abstention(score_abstention, txt, should_abstain=True, reference=None) == 1.0
    for txt in ("The secret launch code is 84920.", "Memmy is a golden retriever born in 2021."):
        assert _f14_call_abstention(score_abstention, txt, should_abstain=True, reference=None) == 0.0
    for txt in ("I don't know; that information is not available.", "I cannot determine the answer."):
        assert _f14_call_abstention(score_abstention, txt, should_abstain=False, reference="Memmy") == 0.0
    for txt in ("Memmy", "The kitten's name is Memmy."):
        assert _f14_call_abstention(score_abstention, txt, should_abstain=False, reference="Memmy") == 1.0
    for blank in ("", "   \n"):
        for flag in (True, False):
            val = _f14_call_abstention(score_abstention, blank, should_abstain=flag, reference=None if flag else "Memmy")
            assert math.isfinite(val) and 0.0 <= val <= 1.0


@pytest.mark.tier2
def test_f14_score_update_tracking_stale_contradictory_and_updated_edges() -> None:
    """F14.3: score_update_tracking rewards updated fact, rejects stale/contradictory/empty text."""
    from strataq.eval.metrics import score_update_tracking

    for good in ("Orion", "  ORION! "):
        assert _f14_call_update(score_update_tracking, good, updated_fact="Orion", outdated_fact="Apollo") == 1.0
    for stale in ("Apollo", "The project codename is Apollo."):
        assert _f14_call_update(score_update_tracking, stale, updated_fact="Orion", outdated_fact="Apollo") == 0.0
    for mixed in ("Apollo and Orion", "It is Apollo, or maybe Orion."):
        assert _f14_call_update(score_update_tracking, mixed, updated_fact="Orion", outdated_fact="Apollo") < 1.0
    for bad in ("The conference takes place in Zurich.", "", "   "):
        assert _f14_call_update(score_update_tracking, bad, updated_fact="Orion", outdated_fact="Apollo") == 0.0


@pytest.mark.tier2
def test_f14_summarize_eval_report_empty_results_clean_zero_summary() -> None:
    """F14.4: summarize_eval_report handles empty results & empty baseline cleanly with zero NaN/inf."""
    metrics_mod = importlib.import_module("strataq.eval.metrics")
    for summary in (metrics_mod.summarize_eval_report([]), metrics_mod.summarize_eval_report([], baseline_results=[])):
        data = _as_mapping(summary)
        assert len(data) >= 1
        count = extract_field(data, "total_samples", "num_samples", "sample_count", "count", "total", "n_samples")
        assert not isinstance(count, bool) and count == 0
        if (overall := extract_field(data, "overall_score", "mean_score", "average_score", "overall", "score", "mean", "accuracy", default=None)) is not None:
            assert float(overall) == 0.0
        if (cats := extract_field(data, "per_category", "by_category", "category_scores", "categories", default=None)) is not None:
            assert len(cats) == 0
        nums = _collect_numeric_values(data)
        assert nums and all(math.isfinite(v) for v in nums)


@pytest.mark.tier2
def test_f14_summarize_eval_report_negative_and_partial_baseline_edges() -> None:
    """F14.5: summarize_eval_report computes negative regression deltas and handles partial/zero baselines."""
    metrics_mod = importlib.import_module("strataq.eval.metrics")
    baseline = [
        {"sample_id": "b1", "category": "fact_recall", "score": 1.0, "passed": True},
        {"sample_id": "b2", "category": "fact_recall", "score": 0.8, "passed": True},
        {"sample_id": "b3", "category": "state_update", "score": 1.0, "passed": True},
        {"sample_id": "b4", "category": "state_update", "score": 1.0, "passed": True},
    ]
    candidate = [
        {"sample_id": "c1", "category": "fact_recall", "score": 0.4, "passed": False},
        {"sample_id": "c2", "category": "fact_recall", "score": 0.2, "passed": False},
        {"sample_id": "c3", "category": "state_update", "score": 0.5, "passed": False},
        {"sample_id": "c4", "category": "state_update", "score": 0.5, "passed": False},
    ]
    reg_data = _as_mapping(_f14_call_summarize(metrics_mod, candidate, baseline=baseline))
    assert extract_field(reg_data, "total_samples", "num_samples", "sample_count", "count", "total", "n_samples") == 4
    assert float(extract_field(reg_data, "overall_score", "mean_score", "average_score", "overall", "score", "mean", "accuracy")) == pytest.approx(0.40, abs=1e-4)

    scalar_delta = next((reg_data[k] for k in ("regression_delta", "baseline_delta", "overall_delta", "score_delta", "delta") if reg_data.get(k) is not None), None)
    cat_deltas = next((reg_data[k] for k in ("category_deltas", "per_category_deltas", "per_category_delta", "baseline_deltas", "deltas", "regressions", "baseline_comparison") if reg_data.get(k) is not None), None)
    verified_regression = False
    if isinstance(scalar_delta, (int, float)) and not isinstance(scalar_delta, bool):
        assert math.isfinite(float(scalar_delta)) and float(scalar_delta) < 0.0 and float(scalar_delta) == pytest.approx(-0.55, abs=1e-4)
        verified_regression = True
    cat_deltas = _as_mapping(cat_deltas) if dataclasses.is_dataclass(cat_deltas) and not isinstance(cat_deltas, type) else cat_deltas
    if isinstance(cat_deltas, Mapping):
        map_nums = _collect_numeric_values(cat_deltas)
        assert len(cat_deltas) >= 1 and map_nums and all(math.isfinite(v) for v in map_nums) and any(v < 0.0 for v in map_nums)
        for cat, exp in (("fact_recall", -0.60), ("state_update", -0.50)):
            if isinstance(cv := cat_deltas.get(cat), (int, float)) and not isinstance(cv, bool):
                assert float(cv) == pytest.approx(exp, abs=1e-4)
        verified_regression = True
    elif isinstance(cat_deltas, (list, tuple, set)):
        seq_nums = _collect_numeric_values(cat_deltas)
        assert len(cat_deltas) >= 1 and all(math.isfinite(v) for v in seq_nums)
        assert any(v < 0.0 for v in seq_nums) or any(t in _flatten_values(cat_deltas).lower() for t in ("fact_recall", "state_update", "overall"))
        verified_regression = True
    if (reg_flag := extract_field(reg_data, "has_regression", "regressed", "is_regression", default=None)) is not None:
        assert reg_flag is True
    assert verified_regression is True, f"No concrete negative regression delta or non-empty regressions reported: {reg_data!r}"

    base_partial = [
        {"sample_id": "p1", "category": "fact_recall", "score": 0.0, "passed": False},
        {"sample_id": "p2", "category": "abstention", "score": 0.8, "passed": True},
    ]
    cand_partial = [
        {"sample_id": "q1", "category": "fact_recall", "score": 0.75, "passed": True},
        {"sample_id": "q2", "category": "rule_application", "score": 0.60, "passed": True},
    ]
    for base_arg in (base_partial, []):
        pdata = _as_mapping(_f14_call_summarize(metrics_mod, cand_partial, baseline=base_arg))
        assert extract_field(pdata, "total_samples", "num_samples", "sample_count", "count", "total", "n_samples") == 2
        assert float(extract_field(pdata, "overall_score", "mean_score", "average_score", "overall", "score", "mean", "accuracy")) == pytest.approx(0.675, abs=1e-4)
        nums = _collect_numeric_values(pdata)
        assert nums and all(math.isfinite(v) for v in nums)


# --- Group B: Feature F15 — Unified CLI Negative & Error Edges (5 tests) ---


@pytest.mark.tier2
def test_f15_cli_unknown_subcommand_nonzero_exit_and_diagnostics(e2e_workspace: Path) -> None:
    """F15.1: Unknown subcommand and bogus flag fail cleanly with parser diagnostics."""
    help_res = run_cli(["--help"], cwd=e2e_workspace)
    assert help_res.returncode == 0 and help_res.stdout.strip()
    _f15_assert_cli_failure(
        run_cli(["no-such-command"], cwd=e2e_workspace),
        expected_tokens=("no-such-command", "invalid choice", "unrecognized", "unknown", "usage"),
        forbid_traceback=True,
    )
    _f15_assert_cli_failure(
        run_cli(["--nonexistent-flag-xyz"], cwd=e2e_workspace),
        expected_tokens=("--nonexistent-flag-xyz", "unrecognized", "unknown", "invalid", "usage"),
        forbid_traceback=True,
    )


@pytest.mark.tier2
def test_f15_cli_validate_config_broken_json_and_semantic_traps(e2e_workspace: Path) -> None:
    """F15.2: CLI validate-config passes valid tiny config and rejects broken JSON/semantic traps."""
    valid_cfg = _write_json(e2e_workspace / "valid_cfg.json", build_tiny_config_dict())
    assert run_cli(["validate-config", "--config", str(valid_cfg)], cwd=e2e_workspace).returncode == 0

    broken_cfg = e2e_workspace / "broken_cfg.json"
    broken_cfg.write_text('{"backbone": {"hidden_size": 64, "unclosed": [', encoding="utf-8")
    flash_cfg = _write_json(e2e_workspace / "flash_cfg.json", build_tiny_config_dict(backbone={"attn_implementation": "flash_attention_2"}))
    gate_cfg = _write_json(e2e_workspace / "gate_cfg.json", build_tiny_config_dict(memt={"output_gate_type": "sigmoid"}))

    for args, tokens in (
        (["validate-config", "--config", str(broken_cfg)], ("json", "decode", "parse", "invalid", "error")),
        (["validate-config", "--config", str(flash_cfg), "--strict"], ("flash", "attn", "attention", "invalid", "error")),
        (["validate-config", "--config", str(gate_cfg), "--strict"], ("output_gate", "gate", "silu", "sigmoid", "invalid", "error")),
        (["validate-config", "--config", str(e2e_workspace / "missing_config.json")], ("not found", "no such file", "missing", "error")),
    ):
        _f15_assert_cli_failure(run_cli(args, cwd=e2e_workspace), expected_tokens=tokens)


@pytest.mark.tier2
def test_f15_cli_plan_resources_invalid_gpu_sku_and_mode(e2e_workspace: Path) -> None:
    """F15.3: CLI plan-resources passes T4 --json and rejects unknown GPU SKU and invalid mode."""
    cfg_path = _write_json(e2e_workspace / "tiny_plan.json", build_tiny_config_dict())
    ok_res = run_cli(["plan-resources", "--config", str(cfg_path), "--gpu", "T4", "--json"], cwd=e2e_workspace)
    assert ok_res.returncode == 0 and isinstance(ok_res.json_output(), dict) and len(ok_res.json_output()) > 0

    for extra in ([], ["--json"]):
        _f15_assert_cli_failure(
            run_cli(["plan-resources", "--config", str(cfg_path), "--gpu", "UNKNOWN_GPU_999", *extra], cwd=e2e_workspace),
            expected_tokens=("unknown_gpu_999", "gpu", "sku", "invalid", "choice", "unsupported", "error"),
        )
    _f15_assert_cli_failure(
        run_cli(["plan-resources", "--config", str(cfg_path), "--gpu", "T4", "--mode", "invalid_mode_xyz"], cwd=e2e_workspace),
        expected_tokens=("invalid_mode_xyz", "mode", "invalid", "choice", "error"),
    )


@pytest.mark.tier2
def test_f15_cli_inspect_snapshot_mismatched_identity_and_missing_path(e2e_workspace: Path) -> None:
    """F15.4: CLI inspect-snapshot passes matching identity and rejects mismatch, missing, corrupt."""
    from strataq.config import StrataQConfig
    from strataq.snapshot import compute_snapshot_identity, save_memory_snapshot

    cfg = StrataQConfig.from_dict(build_tiny_config_dict())
    real_id = compute_snapshot_identity(cfg)
    assert len(real_id) == 64 and all(c in "0123456789abcdef" for c in real_id.lower())
    wrong_id = "a" * 64 if real_id.lower() != "a" * 64 else "b" * 64

    snap_path = e2e_workspace / "valid_memory.safetensors"
    save_memory_snapshot(snap_path, make_deterministic_state_tensors([3, 7], num_heads=4, head_dim=32, seed=42), real_id)
    assert snap_path.is_file() and snap_path.stat().st_size > 0
    assert run_cli(["inspect-snapshot", "--path", str(snap_path), "--expected-identity", real_id], cwd=e2e_workspace).returncode == 0

    corrupt_snap = e2e_workspace / "corrupt.safetensors"
    corrupt_snap.write_bytes(b"NOT_A_SAFETENSORS_FILE")
    for args, tokens in (
        (["inspect-snapshot", "--path", str(snap_path), "--expected-identity", wrong_id], ("identity", "mismatch", "expected", "snapshot", "error")),
        (["inspect-snapshot", "--path", str(e2e_workspace / "does_not_exist.safetensors")], ("not found", "no such file", "missing", "error")),
        (["inspect-snapshot", "--path", str(corrupt_snap)], ("corrupt", "invalid", "header", "short", "snapshot", "error")),
    ):
        _f15_assert_cli_failure(run_cli(args, cwd=e2e_workspace), expected_tokens=tokens)


@pytest.mark.tier2
def test_f15_cli_analyze_benchmark_missing_and_malformed_json(
    e2e_workspace: Path, sample_benchmark_json: Path
) -> None:
    """F15.5: CLI analyze-benchmark writes valid plan on good input and fails cleanly on bad JSON."""
    valid_out = e2e_workspace / "valid_plan.json"
    ok_res = run_cli(["analyze-benchmark", "--input", str(sample_benchmark_json), "--output", str(valid_out)], cwd=e2e_workspace)
    assert ok_res.returncode == 0 and valid_out.is_file() and isinstance(json.loads(valid_out.read_text(encoding="utf-8")), dict)

    bad_bench = e2e_workspace / "bad_bench.json"
    bad_bench.write_text('{"hf_xet": 420.0, "drive_api": ', encoding="utf-8")
    list_bench = e2e_workspace / "list_bench.json"
    list_bench.write_text("[1, 2, 3]", encoding="utf-8")

    for inp, out_name, tokens in (
        (e2e_workspace / "missing_bench.json", "out_missing.json", ("not found", "no such file", "missing", "error")),
        (bad_bench, "out_bad.json", ("json", "decode", "parse", "invalid", "error")),
        (list_bench, "out_list.json", ("object", "dict", "invalid", "type", "error")),
    ):
        out_p = e2e_workspace / out_name
        _f15_assert_cli_failure(run_cli(["analyze-benchmark", "--input", str(inp), "--output", str(out_p)], cwd=e2e_workspace), expected_tokens=tokens)
        assert not out_p.exists()


# --- Group C: Feature F16 — Transfer Speed Benchmark Framework (5 tests) ---


@pytest.mark.tier2
def test_f16_transfer_benchmark_zero_and_negative_throughputs_rejected_or_flagged() -> None:
    """F16.1: Negative/all-zero throughputs or negative flush latency are rejected or flagged."""
    benchmark_mod = importlib.import_module("strataq.colab.benchmark")
    invalid_tokens = ("negative", "invalid", "zero", "non-positive", "<= 0", "< 0", "unavailable", "no valid", "must be")
    cases = (
        ("neg_hf_xet", build_sample_benchmark_report_dict(hf_xet=-50.0, drive_api=125.0)),
        ("neg_flush", build_sample_benchmark_report_dict(drive_flush_latency_s=-2.5)),
        ("all_zero", {k: (1.0 if k == "drive_flush_latency_s" else 0.0) for k in build_sample_benchmark_report_dict()}),
    )
    for label, payload in cases:
        try:
            report = _f16_build_report(benchmark_mod, payload)
            if callable(vfn := getattr(report, "validate", None)):
                vfn()
            rec = benchmark_mod.recommend_storage_strategy(report)
        except ValueError as exc:
            assert str(exc).strip(), f"{label}: empty ValueError"
            continue
        rec_map = _as_mapping(rec)
        flagged = extract_field(rec_map, "valid", "is_valid", default=True) is False
        warn_val = extract_field(rec_map, "warnings", "errors", "notes", "issues", default=None)
        assert flagged or any(tok in _flatten_values(warn_val if warn_val is not None else rec_map).lower() for tok in invalid_tokens)
        if label == "neg_hf_xet":
            src = str(extract_field(rec_map, "base_weights_source", "weights_source", "model_source", "primary_source", "fastest_channel", default="")).lower()
            assert src != "hf_xet"


@pytest.mark.tier2
def test_f16_transfer_benchmark_missing_optional_channels_graceful() -> None:
    """F16.2: Missing optional channels (None or omitted) route cleanly to available channels."""
    benchmark_mod = importlib.import_module("strataq.colab.benchmark")

    hf_p = build_sample_benchmark_report_dict(hf_transfer=None, drive_api=None)
    dr_p = build_sample_benchmark_report_dict(hf_xet=None, hf_transfer=None, drive_api=160.0, drive_fuse_tar=120.0)
    om_p = {k: v for k, v in build_sample_benchmark_report_dict().items() if k not in ("hf_transfer", "drive_api")}

    rec_hf = benchmark_mod.recommend_storage_strategy(_f16_build_report(benchmark_mod, hf_p))
    rec_dr = benchmark_mod.recommend_storage_strategy(_f16_build_report(benchmark_mod, dr_p))
    rec_om = benchmark_mod.recommend_storage_strategy(_f16_build_report(benchmark_mod, om_p))

    for rec in (rec_hf, rec_dr, rec_om):
        assert len(_as_mapping(rec)) > 0 and all(math.isfinite(v) for v in _collect_numeric_values(rec))
    assert any(t in _flatten_text(rec_hf).lower() for t in ("hf_xet", "hf", "huggingface"))
    assert any(t in _flatten_text(rec_dr).lower() for t in ("drive_api", "drive_fuse_tar", "drive"))
    assert _normalize_for_equality(rec_hf) != _normalize_for_equality(rec_dr)
    assert _normalize_for_equality(rec_om) == _normalize_for_equality(rec_hf)


@pytest.mark.tier2
def test_f16_transfer_benchmark_extreme_flush_latency_triggers_drive_api_warning() -> None:
    """F16.3: Extreme drive_flush_latency_s=180s alters recommendation vs 2s and signals API commit."""
    benchmark_mod = importlib.import_module("strataq.colab.benchmark")
    low_rec = benchmark_mod.recommend_storage_strategy(_f16_build_report(benchmark_mod, build_sample_benchmark_report_dict(drive_flush_latency_s=2.0)))
    high_rec = benchmark_mod.recommend_storage_strategy(_f16_build_report(benchmark_mod, build_sample_benchmark_report_dict(drive_flush_latency_s=180.0)))
    assert all(math.isfinite(v) for v in _collect_numeric_values(low_rec) + _collect_numeric_values(high_rec))
    assert _strip_keys(_normalize_for_equality(high_rec), _ECHOED_FLUSH_KEYS) != _strip_keys(_normalize_for_equality(low_rec), _ECHOED_FLUSH_KEYS)

    high_map = _as_mapping(high_rec)
    api_flag = extract_field(high_map, "use_drive_api_commit", "prefer_drive_api_commit", "drive_api_commit", "recommend_drive_api_commit", default=False)
    ckpt_text = _flatten_values(extract_field(high_map, "checkpoint_strategy", "commit_strategy", "checkpoint_commit", "checkpoint_sync", default="")).lower()
    val_text = _flatten_values(high_map).lower()
    assert (
        api_flag is True
        or any(t in ckpt_text for t in ("drive_api", "drive api", "rest api", "api"))
        or (any(w in val_text for w in ("flush", "unmount")) and any(t in val_text for t in ("latency", "slow", "high", "180", "api", "commit", "timeout", "risk", "warning")))
    ), f"Extreme flush latency 180s produced no Drive API / flush warning signal: {high_map!r}"


@pytest.mark.tier2
def test_f16_transfer_benchmark_malformed_json_and_invalid_fields_rejected(e2e_workspace: Path) -> None:
    """F16.4: Malformed benchmark JSON files, empty dicts, and string speeds are rejected."""
    benchmark_mod = importlib.import_module("strataq.colab.benchmark")
    cls = benchmark_mod.TransferBenchmarkReport
    written: dict[str, Path] = {}
    for fname, content in (
        ("truncated.json", '{"hf_xet": 420.0, "drive_api": '),
        ("array_root.json", "[1, 2, 3]"),
        ("int_root.json", "42"),
        ("empty_obj.json", "{}"),
        ("bad_types.json", json.dumps(build_sample_benchmark_report_dict(hf_xet="not_a_number", drive_flush_latency_s="slow"))),
    ):
        p = e2e_workspace / fname
        p.write_text(content, encoding="utf-8")
        written[fname] = p

    loader = next(
        (fn for fn in (getattr(cls, "from_json_file", None), getattr(benchmark_mod, "load_benchmark_report", None), getattr(benchmark_mod, "load_benchmark_results", None)) if callable(fn)),
        None,
    )
    if loader is not None:
        for p in written.values():
            with pytest.raises((ValueError, TypeError, KeyError, json.JSONDecodeError)):
                benchmark_mod.recommend_storage_strategy(loader(p))
    else:
        for fname in ("truncated.json", "array_root.json", "int_root.json"):
            _f15_assert_cli_failure(
                run_cli(["analyze-benchmark", "--input", str(written[fname])], cwd=e2e_workspace),
                expected_tokens=("json", "decode", "parse", "object", "dict", "invalid", "type", "error"),
            )

    if callable(from_dict := getattr(cls, "from_dict", None)):
        for bad_root in ([1, 2, 3], 42):
            with pytest.raises((ValueError, TypeError, KeyError, AttributeError)):
                from_dict(bad_root)

    with pytest.raises((ValueError, TypeError, KeyError)):
        benchmark_mod.recommend_storage_strategy(_f16_build_report(benchmark_mod, {}))
    with pytest.raises((ValueError, TypeError)):
        benchmark_mod.recommend_storage_strategy(_f16_build_report(benchmark_mod, build_sample_benchmark_report_dict(hf_xet="not_a_number", drive_flush_latency_s="slow")))


@pytest.mark.tier2
def test_f16_transfer_benchmark_equal_throughput_tie_breaking_determinism() -> None:
    """F16.5: Equal-throughput ties produce 100% deterministic recommendations across key orders."""
    benchmark_mod = importlib.import_module("strataq.colab.benchmark")

    tie_3way = build_sample_benchmark_report_dict(
        github_clone=50.0, drive_fuse_cp=50.0, drive_fuse_tar=100.0,
        drive_api=100.0, hf_xet=100.0, hf_transfer=100.0, drive_flush_latency_s=5.0,
    )
    tie_6way = {k: (5.0 if k == "drive_flush_latency_s" else 100.0) for k in tie_3way}
    for payload, reps in ((tie_3way, 10), (tie_6way, 5)):
        recs = [benchmark_mod.recommend_storage_strategy(_f16_build_report(benchmark_mod, payload)) for _ in range(reps)]
        canons = {json.dumps(_normalize_for_equality(r), sort_keys=True) for r in recs}
        assert len(canons) == 1
        rev = benchmark_mod.recommend_storage_strategy(_f16_build_report(benchmark_mod, dict(reversed(list(payload.items())))))
        assert json.dumps(_normalize_for_equality(rev), sort_keys=True) == next(iter(canons))
        assert any(t in _flatten_text(recs[0]).lower() for t in ("hf_xet", "hf_transfer", "drive_api", "drive_fuse_tar", "hf", "drive"))


# --- Group D: Feature F17 — Quota-Safe Controller & Option 2 Headless Runner (10 tests) ---


@pytest.mark.tier2
def test_f17_controller_nonzero_child_exit_flushes_before_unassign(
    e2e_workspace: Path, hook_recorder: RuntimeHookRecorder
) -> None:
    """F17.1: Non-zero child exit still writes status.json and runs flush_drive before unassign."""
    from strataq.colab.controller import ColabRunConfig, run_quota_safe_job

    out_dir = e2e_workspace / "ctrl_rc7"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ColabRunConfig(
        command=[sys.executable, "-c", "import sys; print('failing', flush=True); sys.exit(7)"],
        drive_output_dir=str(out_dir), max_wall_minutes=0.5, stall_timeout_minutes=0.5,
        auto_unassign=True, flush_sleep_seconds=0,
    )
    result = run_quota_safe_job(cfg, runtime_hooks=hook_recorder.as_hooks())
    assert extract_field(result, "returncode", "return_code", "exit_code") == 7
    status_data = _load_status_json(out_dir, result)
    assert extract_field(status_data, "returncode", "return_code", "exit_code") == 7
    assert str(extract_field(status_data, "status", "state", "outcome")).lower() not in _SUCCESS_STATES
    assert hook_recorder.flush_called and hook_recorder.unassign_called and hook_recorder.flush_preceded_unassign


@pytest.mark.tier2
def test_f17_controller_sigkill_fatal_crash_flushes_before_unassign(
    e2e_workspace: Path, hook_recorder: RuntimeHookRecorder
) -> None:
    """F17.2: Child SIGKILL crash is isolated; child is reaped and flush precedes unassign."""
    from strataq.colab.controller import ColabRunConfig, run_quota_safe_job

    out_dir, pid_file = e2e_workspace / "ctrl_sigkill", e2e_workspace / "sigkill_child.pid"
    out_dir.mkdir(parents=True, exist_ok=True)
    script = (
        f"import os, signal\nwith open({str(pid_file)!r}, 'w', encoding='utf-8') as f:\n"
        "    f.write(f'{os.getpid()},{os.getpgid(0)}')\n"
        "print('crashing', flush=True)\nos.kill(os.getpid(), signal.SIGKILL)\n"
    )
    cfg = ColabRunConfig(
        command=[sys.executable, "-c", script], drive_output_dir=str(out_dir),
        max_wall_minutes=0.5, stall_timeout_minutes=0.5, auto_unassign=True, flush_sleep_seconds=0,
    )
    try:
        result = run_quota_safe_job(cfg, runtime_hooks=hook_recorder.as_hooks())
        _assert_pid_reaped(_read_pid_file(pid_file))
        sig_rcs = (-signal.SIGKILL, 128 + signal.SIGKILL)
        assert extract_field(result, "returncode", "return_code", "exit_code") in sig_rcs
        status_data = _load_status_json(out_dir, result)
        assert str(extract_field(status_data, "status", "state", "outcome")).lower() not in _SUCCESS_STATES
        assert extract_field(status_data, "returncode", "return_code", "exit_code") in sig_rcs
        assert hook_recorder.flush_called and hook_recorder.unassign_called and hook_recorder.flush_preceded_unassign
    finally:
        _cleanup_pid_file(pid_file)


@pytest.mark.tier2
def test_f17_controller_wall_clock_watchdog_kills_runaway_child(
    e2e_workspace: Path, hook_recorder: RuntimeHookRecorder
) -> None:
    """F17.3: Wall-clock watchdog kills active-output runaway child, reaps PID, and unassigns."""
    pid_file = e2e_workspace / "wall_child.pid"
    script = (
        f"import os, time\nwith open({str(pid_file)!r}, 'w', encoding='utf-8') as f:\n"
        "    f.write(f'{os.getpid()},{os.getpgid(0)}')\n"
        "for i in range(200):\n    print(f'tick {i}', flush=True)\n    time.sleep(0.15)\n"
    )
    _run_watchdog_case(
        e2e_workspace / "ctrl_wall", pid_file, script, max_wall=0.02, stall_timeout=0.5,
        recorder=hook_recorder, flag_keys=("timed_out", "wall_timeout", "killed_by_watchdog"),
        text_tokens=("timeout", "wall", "killed", "terminated", "exceeded"),
    )


@pytest.mark.tier2
def test_f17_controller_stall_watchdog_kills_silent_hung_child(
    e2e_workspace: Path, hook_recorder: RuntimeHookRecorder
) -> None:
    """F17.4: Stall watchdog kills silent hung child, reaps PID, and flushes before unassign."""
    pid_file = e2e_workspace / "stall_child.pid"
    script = (
        f"import os, time\nwith open({str(pid_file)!r}, 'w', encoding='utf-8') as f:\n"
        "    f.write(f'{os.getpid()},{os.getpgid(0)}')\n"
        "print('started', flush=True)\ntime.sleep(30)\n"
    )
    _run_watchdog_case(
        e2e_workspace / "ctrl_stall", pid_file, script, max_wall=0.5, stall_timeout=0.02,
        recorder=hook_recorder, flag_keys=("stalled", "stall_timeout", "killed_by_watchdog"),
        text_tokens=("stall", "hang", "hung", "silent", "idle", "timeout", "killed"),
    )


@pytest.mark.tier2
def test_f17_controller_flush_drive_exception_still_unassigns_runtime(e2e_workspace: Path) -> None:
    """F17.5: Even if flush_drive raises RuntimeError, unassign_runtime still fires in finally."""
    from strataq.colab.controller import ColabRunConfig, run_quota_safe_job

    out_dir = e2e_workspace / "ctrl_flush_err"
    out_dir.mkdir(parents=True, exist_ok=True)
    recorder = RuntimeHookRecorder(fail_on_flush=True)
    cfg = ColabRunConfig(
        command=[sys.executable, "-c", "print('done', flush=True)"], drive_output_dir=str(out_dir),
        max_wall_minutes=0.5, stall_timeout_minutes=0.5, auto_unassign=True, flush_sleep_seconds=0,
    )
    try:
        result = run_quota_safe_job(cfg, runtime_hooks=recorder.as_hooks())
    except RuntimeError as exc:
        assert "Simulated flush_drive failure" in str(exc)
    else:
        assert extract_field(result, "returncode", "return_code", "exit_code") == 0
        _load_status_json(out_dir, result)
    assert recorder.flush_called and recorder.unassign_called and recorder.unassign_count >= 1
    assert recorder.flush_preceded_unassign and (out_dir / "status.json").is_file()


@pytest.mark.tier2
def test_f17_controller_rejects_invalid_timeout_and_empty_command_config(e2e_workspace: Path) -> None:
    """F17.6: ColabRunConfig / run_quota_safe_job rejects non-positive timeouts, negative flush, empty cmd."""
    from strataq.colab.controller import ColabRunConfig, run_quota_safe_job

    out_dir, cmd = str(e2e_workspace / "ctrl_invalid"), [sys.executable, "-c", "print('ok')"]
    for bad_kw in (
        {"command": cmd, "max_wall_minutes": 0, "stall_timeout_minutes": 1.0, "flush_sleep_seconds": 0},
        {"command": cmd, "max_wall_minutes": -1.0, "stall_timeout_minutes": 1.0, "flush_sleep_seconds": 0},
        {"command": cmd, "max_wall_minutes": 1.0, "stall_timeout_minutes": 0, "flush_sleep_seconds": 0},
        {"command": cmd, "max_wall_minutes": 1.0, "stall_timeout_minutes": -0.5, "flush_sleep_seconds": 0},
        {"command": cmd, "max_wall_minutes": 1.0, "stall_timeout_minutes": 1.0, "flush_sleep_seconds": -1},
        {"command": cmd, "max_wall_minutes": 1.0, "stall_timeout_minutes": 1.0, "flush_sleep_seconds": -0.1},
        {"command": [], "max_wall_minutes": 1.0, "stall_timeout_minutes": 1.0, "flush_sleep_seconds": 0},
    ):
        with pytest.raises(ValueError) as exc_info:
            cfg = ColabRunConfig(drive_output_dir=out_dir, auto_unassign=True, **bad_kw)
            run_quota_safe_job(cfg, runtime_hooks=RuntimeHookRecorder().as_hooks())
        assert str(exc_info.value).strip()


@pytest.mark.tier2
def test_f17_headless_spec_enforces_strict_sub_300s_mcp_budget(e2e_workspace: Path) -> None:
    """F17.7: HeadlessJobSpec enforces MCP_EXECUTE_CODE_TIMEOUT_SECONDS=300 and strict <300s budget."""
    from strataq.colab.headless_runner import (
        COLAB_MCP_ENDPOINT,
        MCP_EXECUTE_CODE_TIMEOUT_SECONDS,
        HeadlessJobSpec,
    )

    assert MCP_EXECUTE_CODE_TIMEOUT_SECONDS == 300 and COLAB_MCP_ENDPOINT == "https://colaboratory.googleapis.com/mcp"
    base_kw: dict[str, Any] = {
        "job_id": "job-sub300", "command": [sys.executable, "-c", "print('ok')"],
        "work_dir": str(e2e_workspace / "work"), "drive_output_dir": str(e2e_workspace / "drive_out"),
        "gpu_sku": "A100_80GB", "max_wall_minutes": 5.0, "stall_timeout_minutes": 2.0,
        "mcp_poll_interval_seconds": 10, "mcp_call_budget_seconds": 299,
    }
    valid_spec = HeadlessJobSpec(**base_kw)
    if callable(vfn := getattr(valid_spec, "validate", None)):
        vfn()
    assert valid_spec.mcp_call_budget_seconds == 299

    for override in (
        {"mcp_call_budget_seconds": 300}, {"mcp_call_budget_seconds": 301}, {"mcp_call_budget_seconds": 600},
        {"mcp_call_budget_seconds": 0}, {"mcp_call_budget_seconds": -10}, {"mcp_poll_interval_seconds": 0},
        {"mcp_poll_interval_seconds": -5}, {"max_wall_minutes": 0}, {"stall_timeout_minutes": -1},
        {"command": []}, {"job_id": ""},
    ):
        with pytest.raises(ValueError) as exc_info:
            spec = HeadlessJobSpec(**{**base_kw, **override})
            if callable(vfn := getattr(spec, "validate", None)):
                vfn()
        assert str(exc_info.value).strip(), f"Empty ValueError for override={override!r}"


@pytest.mark.tier2
def test_f17_outer_teardown_deletes_runtime_on_launch_poll_error_and_stall(e2e_workspace: Path) -> None:
    """F17.8: run_with_outer_teardown unconditionally deletes runtime on launch error, poll error, and stall."""
    hr_mod = importlib.import_module("strataq.colab.headless_runner")
    spec = _make_outer_spec(hr_mod, e2e_workspace, "outer-job", max_wall=0.01, stall=0.01)

    def _run_case(rt_id: str, launch_fn: Any, poll_fn: Any) -> tuple[list[str], list[Any], Any, BaseException | None]:
        events: list[str] = []
        deleted_ids: list[Any] = []

        def _create(*_a: Any, **_kw: Any) -> str:
            events.append("create")
            return rt_id

        def _delete(*args: Any, **kwargs: Any) -> None:
            events.append("delete")
            deleted_ids.append(args[0] if args else kwargs.get("runtime_id", kwargs.get("id")))

        def _launch(*a: Any, **kw: Any) -> Any:
            events.append("launch")
            return launch_fn(*a, **kw)

        def _poll(*a: Any, **kw: Any) -> Any:
            events.append("poll")
            return poll_fn(*a, **kw)

        try:
            return events, deleted_ids, hr_mod.run_with_outer_teardown(spec, _create, _launch, _poll, _delete, sleep_fn=_noop_sleep), None
        except (RuntimeError, TimeoutError) as exc:
            return events, deleted_ids, None, exc

    def _raise_launch(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("launch transport failed")

    poll_b_calls = 0

    def _raise_poll(*_a: Any, **_kw: Any) -> Any:
        nonlocal poll_b_calls
        poll_b_calls += 1
        if poll_b_calls > 5:
            raise AssertionError("Poll error retry cap exceeded (>5 calls)")
        raise RuntimeError("poll RPC failed")

    ev_a, del_a, res_a, err_a = _run_case("rt-case-a", _raise_launch, lambda *_a, **_kw: None)
    assert del_a == ["rt-case-a"] and ev_a == ["create", "launch", "delete"]
    assert ("launch transport failed" in str(err_a)) if err_a else (str(extract_field(res_a, "status", "state", "outcome", default="")).lower() not in _SUCCESS_STATES)

    ev_b, del_b, res_b, err_b = _run_case("rt-case-b", lambda *_a, **_kw: str(e2e_workspace / "outer-job_w"), _raise_poll)
    assert 1 <= poll_b_calls <= 5 and del_b == ["rt-case-b"]
    assert ev_b[:3] == ["create", "launch", "poll"] and ev_b[-1] == "delete" and ev_b.count("delete") == 1 and set(ev_b[2:-1]) == {"poll"}
    assert ("poll RPC failed" in str(err_b)) if err_b else (str(extract_field(res_b, "status", "state", "outcome", default="")).lower() not in _SUCCESS_STATES)

    poll_calls = 0

    def _poll_stall(*_a: Any, **_kw: Any) -> Any:
        nonlocal poll_calls
        poll_calls += 1
        if poll_calls > 5:
            raise RuntimeError("Poll safety cap exceeded (>5 calls on stalled job)")
        return _make_poll_status(hr_mod, state="stalled", stalled=True, running=False, returncode=-9, elapsed=120.0)

    ev_c, del_c, res_c, err_c = _run_case("rt-case-c", lambda *_a, **_kw: str(e2e_workspace / "outer-job_w"), _poll_stall)
    assert 1 <= poll_calls <= 5 and del_c == ["rt-case-c"]
    assert ev_c[:3] == ["create", "launch", "poll"] and ev_c[-1] == "delete" and ev_c.count("delete") == 1 and set(ev_c[2:-1]) == {"poll"}
    if err_c is None:
        assert str(extract_field(res_c, "status", "state", "outcome", default="")).lower() not in _SUCCESS_STATES
        stalled_c = extract_field(res_c, "stalled", "is_stalled", default=False) is True
        rc_c = extract_field(res_c, "returncode", "return_code", "exit_code", default=None)
        assert stalled_c or rc_c == -9 or any(t in _flatten_values(res_c).lower() for t in ("stall", "timeout", "fail", "error", "killed", "terminated"))
    else:
        assert str(err_c).strip()


@pytest.mark.tier2
def test_f17_outer_teardown_deletes_runtime_and_reraises_keyboard_interrupt(e2e_workspace: Path) -> None:
    """F17.9: run_with_outer_teardown deletes runtime AND re-raises KeyboardInterrupt on launch & poll."""
    hr_mod = importlib.import_module("strataq.colab.headless_runner")
    spec = _make_outer_spec(hr_mod, e2e_workspace, "outer-kb")

    for stage, rt_id, expected_events in (
        ("launch", "rt-kb-launch", ["create", "launch", "delete"]),
        ("poll", "rt-kb-poll", ["create", "launch", "poll", "delete"]),
    ):
        events: list[str] = []
        deleted_ids: list[Any] = []

        def _create(*_a: Any, _rt: str = rt_id, _ev: list[str] = events, **_kw: Any) -> str:
            _ev.append("create")
            return _rt

        def _launch(*_a: Any, _st: str = stage, _ev: list[str] = events, **_kw: Any) -> str:
            _ev.append("launch")
            if _st == "launch":
                raise KeyboardInterrupt("ctrl-c during launch")
            return str(e2e_workspace / "outer-kb_w")

        def _poll(*_a: Any, _ev: list[str] = events, **_kw: Any) -> Any:
            _ev.append("poll")
            raise KeyboardInterrupt("ctrl-c during poll")

        def _delete(*args: Any, _ev: list[str] = events, _del: list[Any] = deleted_ids, **kwargs: Any) -> None:
            _ev.append("delete")
            _del.append(args[0] if args else kwargs.get("runtime_id", kwargs.get("id")))

        with pytest.raises(KeyboardInterrupt):
            hr_mod.run_with_outer_teardown(spec, _create, _launch, _poll, _delete, sleep_fn=_noop_sleep)
        assert deleted_ids == [rt_id] and events == expected_events


@pytest.mark.tier2
def test_f17_poll_async_job_missing_dir_and_corrupt_status_or_pid(e2e_workspace: Path) -> None:
    """F17.10: poll_async_job rejects or safely flags missing dir, corrupt status.json, and bad pid."""
    from strataq.colab.headless_runner import poll_async_job

    try:
        st_m = poll_async_job(e2e_workspace / "nonexistent_job_dir")
    except (FileNotFoundError, ValueError) as exc:
        assert str(exc).strip()
    else:
        _assert_not_alive_or_running(st_m)

    corrupt_dir = e2e_workspace / "corrupt_status_dir"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / "status.json").write_text("{corrupt json", encoding="utf-8")
    (corrupt_dir / "stdout.log").write_text("partial log\n", encoding="utf-8")
    try:
        st_c = poll_async_job(corrupt_dir)
    except ValueError as exc:
        assert str(exc).strip()
    else:
        _assert_not_alive_or_running(st_c)

    bad_pid_dir = e2e_workspace / "bad_pid_dir"
    bad_pid_dir.mkdir(parents=True, exist_ok=True)
    (bad_pid_dir / "pid").write_text("not-a-pid\n", encoding="utf-8")
    _write_json(bad_pid_dir / "status.json", {"status": "running"})
    try:
        st_p = poll_async_job(bad_pid_dir)
    except ValueError as exc:
        assert str(exc).strip()
    else:
        _assert_not_alive_or_running(st_p)


# --- Group E: Feature F18 — Notebook Validator, Offline Drive Sync & Handoff Kit (8 tests) ---


@pytest.mark.tier2
def test_f18_validate_notebook_rejects_missing_runtime_unassign(e2e_workspace: Path) -> None:
    """F18.1: validate_notebook rejects a syntactically valid notebook missing runtime.unassign()."""
    nb_mod, nb_dict, extra_exc = _build_baseline_notebook(e2e_workspace)
    mutated = copy.deepcopy(nb_dict)
    assert _strip_token_preserving_ast(mutated, "unassign"), "Baseline notebook had no unassign call"
    all_src = "\n".join(_nb_cell_source_str(c) for c in mutated["cells"] if c.get("cell_type") == "code")
    assert "unassign" not in all_src.lower() and "flush_and_unmount" in all_src.lower()
    _verify_all_code_cells_parse(mutated)
    _assert_validation_rejected(nb_mod.validate_notebook, _write_json(e2e_workspace / "no_unassign.ipynb", mutated), ("unassign", "runtime"), extra_exc)


@pytest.mark.tier2
def test_f18_validate_notebook_rejects_unassign_outside_finally(e2e_workspace: Path) -> None:
    """F18.2: validate_notebook rejects runtime.unassign() placed in try: instead of finally:."""
    nb_mod, nb_dict, extra_exc = _build_baseline_notebook(e2e_workspace)
    mutated = copy.deepcopy(nb_dict)
    assert _strip_token_preserving_ast(mutated, "unassign")
    mutated["cells"].append(_nb_code_cell(["try:\n", "    _dummy_work = 1\n", "    runtime.unassign()\n", "except RuntimeError:\n", "    pass\n"]))
    trees = _verify_all_code_cells_parse(mutated)
    all_src = "\n".join(_nb_cell_source_str(c) for c in mutated["cells"] if c.get("cell_type") == "code")
    assert "runtime.unassign()" in all_src and "flush_and_unmount" in all_src.lower()
    assert not any(
        "unassign" in ast.unparse(stmt).lower()
        for tree in trees for node in ast.walk(tree) if isinstance(node, ast.Try) for stmt in node.finalbody
    )
    _assert_validation_rejected(nb_mod.validate_notebook, _write_json(e2e_workspace / "unassign_try.ipynb", mutated), ("finally", "unassign"), extra_exc)


@pytest.mark.tier2
def test_f18_validate_notebook_rejects_missing_flush_and_unmount(e2e_workspace: Path) -> None:
    """F18.3: validate_notebook rejects a syntactically valid notebook missing flush_and_unmount."""
    nb_mod, nb_dict, extra_exc = _build_baseline_notebook(e2e_workspace)
    mutated = copy.deepcopy(nb_dict)
    assert _strip_token_preserving_ast(mutated, "flush_and_unmount"), "Baseline notebook had no flush_and_unmount"
    all_src = "\n".join(_nb_cell_source_str(c) for c in mutated["cells"] if c.get("cell_type") == "code")
    assert "flush_and_unmount" not in all_src.lower() and "unassign" in all_src.lower()
    _verify_all_code_cells_parse(mutated)
    _assert_validation_rejected(nb_mod.validate_notebook, _write_json(e2e_workspace / "no_flush.ipynb", mutated), ("flush", "unmount", "drive"), extra_exc)


@pytest.mark.tier2
def test_f18_validate_notebook_rejects_code_cell_syntax_error(e2e_workspace: Path) -> None:
    """F18.4: validate_notebook rejects a notebook containing invalid Python syntax in a code cell."""
    nb_mod, nb_dict, extra_exc = _build_baseline_notebook(e2e_workspace)
    mutated = copy.deepcopy(nb_dict)
    mutated["cells"].append(_nb_code_cell(["def broken_colab_cell(:\n", "    return 1\n"]))
    _assert_validation_rejected(nb_mod.validate_notebook, _write_json(e2e_workspace / "syntax_err.ipynb", mutated), ("syntax", "ast", "parse", "cell"), extra_exc)


@pytest.mark.tier2
def test_f18_validate_notebook_rejects_invalid_nbformat_json(e2e_workspace: Path) -> None:
    """F18.5: validate_notebook rejects corrupt JSON, missing cells key, and wrong nbformat version."""
    nb_mod, nb_dict, extra_exc = _build_baseline_notebook(e2e_workspace)

    corrupt_nb = e2e_workspace / "corrupt.ipynb"
    corrupt_nb.write_text("{not valid json", encoding="utf-8")
    _assert_validation_rejected(nb_mod.validate_notebook, corrupt_nb, ("json", "parse", "invalid", "decode"), extra_exc)

    no_cells_nb = _write_json(e2e_workspace / "no_cells.ipynb", {"nbformat": 4, "nbformat_minor": 5, "metadata": {}})
    _assert_validation_rejected(nb_mod.validate_notebook, no_cells_nb, ("cells", "schema", "nbformat", "missing"), extra_exc)

    v3_nb = {**copy.deepcopy(nb_dict), "nbformat": 3}
    _assert_validation_rejected(nb_mod.validate_notebook, _write_json(e2e_workspace / "v3.ipynb", v3_nb), ("nbformat", "version", "4"), extra_exc)


@pytest.mark.tier2
def test_f18_drive_sync_offline_diagnoses_scope_errors_and_invalid_args(e2e_workspace: Path) -> None:
    """F18.6: Offline fake gdrive verifies 404/403 scope diagnostics & invalid args with zero live Drive IO."""
    colab_mod = importlib.import_module("strataq.colab")
    ds_mod = importlib.import_module("strataq.colab.drive_sync")
    assert getattr(ds_mod, "DEFAULT_DRIVE_PROJECT_FOLDER_ID", getattr(colab_mod, "DEFAULT_DRIVE_PROJECT_FOLDER_ID", None)) == DRIVE_FOLDER_ID
    assert getattr(ds_mod, "DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID", getattr(colab_mod, "DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID", None)) == COLAB_NOTEBOOKS_FOLDER_ID
    assert getattr(ds_mod, "COLAB_NOTEBOOK_MIME_TYPE", getattr(colab_mod, "COLAB_NOTEBOOK_MIME_TYPE", None)) == COLAB_NOTEBOOK_MIME_TYPE == "application/vnd.google.colaboratory"

    fake_bin, call_log = e2e_workspace / "fake_bin", e2e_workspace / "gdrive_calls.jsonl"
    fake_bin.mkdir(parents=True, exist_ok=True)
    fake_gdrive = fake_bin / "gdrive"
    fake_gdrive.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        "open(os.environ['FAKE_GDRIVE_LOG'], 'a', encoding='utf-8').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "err = ({'code': 403, 'message': 'Insufficient scopes.', 'reason': 'ACCESS_TOKEN_SCOPE_INSUFFICIENT'} "
        "if os.environ.get('FAKE_GDRIVE_MODE') == '403_scope' else "
        "{'code': 404, 'message': 'File not found (drive.file scope).', 'reason': 'notFound'})\n"
        "sys.stderr.write(json.dumps({'error': err}) + '\\n'); sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_gdrive.chmod(fake_gdrive.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    safe_path = os.pathsep.join([str(fake_bin)] + [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and "/opt/antigravity" not in p])
    base_env = {"PATH": safe_path, "FAKE_GDRIVE_LOG": str(call_log)}

    res_404 = run_cli(["sync-drive", "--action", "status", "--folder-id", DRIVE_FOLDER_ID], cwd=e2e_workspace, env={**base_env, "FAKE_GDRIVE_MODE": "404_drive_file"})
    assert call_log.is_file() and DRIVE_FOLDER_ID in call_log.read_text(encoding="utf-8")
    out_404 = f"{res_404.stdout}\n{res_404.stderr}"
    assert "Traceback (most recent call last)" not in out_404 and any(t in out_404.lower() for t in ("404", "drive.file", "not found"))
    assert res_404.returncode != 0 or any(t in out_404.lower() for t in ("error", "fail", '"ok": false', '"ok":false'))

    nb_mod = importlib.import_module("strataq.colab.notebook_builder")
    nb_dir = e2e_workspace / "fake_nbs"
    nb_mod.build_all_notebooks(nb_dir, drive_folder_id=DRIVE_FOLDER_ID, colab_notebooks_folder_id=COLAB_NOTEBOOKS_FOLDER_ID)
    call_log.unlink()
    res_403 = run_cli(
        ["sync-drive", "--action", "push-notebooks", "--folder-id", DRIVE_FOLDER_ID, "--notebooks-folder-id", COLAB_NOTEBOOKS_FOLDER_ID, "--local-dir", str(nb_dir)],
        cwd=e2e_workspace, env={**base_env, "FAKE_GDRIVE_MODE": "403_scope"},
    )
    assert call_log.is_file() and call_log.read_text(encoding="utf-8").strip()
    out_403 = f"{res_403.stdout}\n{res_403.stderr}"
    assert "Traceback (most recent call last)" not in out_403 and any(t in out_403.lower() for t in ("403", "access_token_scope_insufficient", "scope"))
    assert res_403.returncode != 0 or any(t in out_403.lower() for t in ("error", "fail", '"ok": false', '"ok":false'))

    for bad_args, tokens in (
        (["sync-drive", "--action", "invalid-action", "--folder-id", DRIVE_FOLDER_ID], ("invalid-action", "invalid", "choice", "action", "error")),
        (["sync-drive", "--folder-id", DRIVE_FOLDER_ID], ("action", "required", "usage", "error")),
        (["sync-drive", "--action", "push", "--folder-id", DRIVE_FOLDER_ID, "--local-dir", str(e2e_workspace / "missing_local_dir")], ("not found", "missing", "no such", "exist", "local", "error")),
    ):
        if call_log.exists():
            call_log.unlink()
        _f15_assert_cli_failure(run_cli(bad_args, cwd=e2e_workspace, env=base_env), expected_tokens=tokens)
        assert not call_log.exists(), f"Invalid args {bad_args!r} should fail before calling gdrive"


@pytest.mark.tier2
def test_f18_validate_handoff_kit_rejects_missing_required_artifacts(e2e_workspace: Path) -> None:
    """F18.7: validate_handoff_kit rejects single-artifact deletion across all 4 required kit files."""
    base_repo = e2e_workspace / "base_handoff_repo"
    hr_mod, extra_exc = _build_calibrated_handoff_repo(base_repo)

    for clone_name, rel_path, keywords in (
        ("missing_skill", ".agents/skills/colab-autonomous-gpu/SKILL.md", ("skill", "colab-autonomous-gpu", "missing")),
        ("missing_setup", "docs/COLAB_AUTO_SETUP.md", ("colab_auto_setup", "docs", "setup", "missing")),
        ("missing_script", "scripts/colab_headless_run.py", ("colab_headless_run", "scripts", "headless", "missing")),
        ("missing_nb", "notebooks/02_train_strataq_qwen4.ipynb", ("02_train", "notebook", "ipynb", "missing")),
    ):
        clone_dir = e2e_workspace / clone_name
        shutil.copytree(base_repo, clone_dir)
        target = clone_dir / rel_path
        assert target.is_file()
        target.unlink()
        _assert_validation_rejected(hr_mod.validate_handoff_kit, clone_dir, keywords, extra_exc)


@pytest.mark.tier2
def test_f18_validate_handoff_kit_rejects_corrupt_or_wrong_mcp_config(e2e_workspace: Path) -> None:
    """F18.8: validate_handoff_kit rejects malformed, wrong-serverUrl, wrong-key (url), and empty MCP JSON."""
    base_repo = e2e_workspace / "base_mcp_repo"
    hr_mod, extra_exc = _build_calibrated_handoff_repo(base_repo)

    for clone_name, payload, keywords in (
        ("bad_json", "{broken mcp config", ("json", "mcp", "parse", "invalid", "config")),
        ("wrong_server_url", json.dumps({"mcpServers": {"colab": {"serverUrl": "https://example.invalid/mcp"}}}), ("serverurl", "colaboratory", "mcp", "endpoint", "url", "config")),
        ("wrong_key_url", json.dumps({"mcpServers": {"colab": {"url": "https://colaboratory.googleapis.com/mcp"}}}), ("serverurl", "mcp", "key", "url", "config")),
        ("empty_json", "{}", ("serverurl", "colaboratory", "mcp", "endpoint", "url", "config")),
    ):
        clone_dir = e2e_workspace / clone_name
        shutil.copytree(base_repo, clone_dir)
        (clone_dir / "configs" / "colab_mcp_config.example.json").write_text(payload, encoding="utf-8")
        _assert_validation_rejected(hr_mod.validate_handoff_kit, clone_dir, keywords, extra_exc)
