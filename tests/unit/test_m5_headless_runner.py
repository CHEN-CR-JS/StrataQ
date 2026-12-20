"""Unit tests for M5 Method 2A headless Colab runner, async launcher/poller, outer teardown & CLI."""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pytest

from strataq.colab.headless_runner import (
    COLAB_MCP_ENDPOINT,
    DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
    DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    MCP_EXECUTE_CODE_TIMEOUT_SECONDS,
    AsyncJobStatus,
    HeadlessJobSpec,
    launch_async_job,
    poll_async_job,
    render_cli_commands,
    render_mcp_launch_snippet,
    render_mcp_poll_snippet,
    run_with_outer_teardown,
    validate_handoff_kit,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_SCRIPT = REPO_ROOT / "scripts" / "colab_headless_run.py"


def _make_spec(
    tmp_path: Path,
    *,
    job_id: str = "job-01",
    command: list[str] | None = None,
    **overrides: Any,
) -> HeadlessJobSpec:
    kwargs: dict[str, Any] = {
        "job_id": job_id,
        "command": command if command is not None else [sys.executable, "-c", "print('hello')"],
        "work_dir": tmp_path / "work",
        "drive_output_dir": tmp_path / "drive_out",
        "gpu_sku": "CPU",
        "max_wall_minutes": 1.0,
        "stall_timeout_minutes": 1.0,
        "mcp_poll_interval_seconds": 0.05,
        "mcp_call_budget_seconds": 240,
        "auto_unassign": True,
        "outer_delete_runtime": True,
        "flush_sleep_seconds": 0.0,
    }
    kwargs.update(overrides)
    return HeadlessJobSpec(**kwargs)


def test_headless_constants_and_spec_defaults(tmp_path: Path) -> None:
    assert COLAB_MCP_ENDPOINT == "https://colaboratory.googleapis.com/mcp"
    assert type(MCP_EXECUTE_CODE_TIMEOUT_SECONDS) is int
    assert MCP_EXECUTE_CODE_TIMEOUT_SECONDS == 300

    spec = HeadlessJobSpec(
        job_id="defaults-check",
        command=[sys.executable, "-V"],
        work_dir=tmp_path / "w",
        drive_output_dir=tmp_path / "d",
    )
    assert spec.mcp_poll_interval_seconds == 20
    assert spec.mcp_call_budget_seconds == 240
    assert spec.auto_unassign is True
    assert spec.outer_delete_runtime is True

    # Boundary: 299 valid; 300+ / <=0 / bool / NaN / inf rejected
    spec_299 = _make_spec(tmp_path, job_id="budget-299", mcp_call_budget_seconds=299)
    assert spec_299.mcp_call_budget_seconds == 299


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"mcp_call_budget_seconds": 300},
        {"mcp_call_budget_seconds": 301},
        {"mcp_call_budget_seconds": 600},
        {"mcp_call_budget_seconds": 0},
        {"mcp_call_budget_seconds": -10},
        {"mcp_call_budget_seconds": True},
        {"mcp_call_budget_seconds": math.nan},
        {"mcp_call_budget_seconds": math.inf},
        {"job_id": ""},
        {"job_id": "../escape"},
        {"job_id": "a/b"},
        {"job_id": "bad..id"},
        {"job_id": "-leading-dash"},
        {"command": []},
        {"command": "python3 -V"},
        {"max_wall_minutes": 0},
        {"stall_timeout_minutes": -1},
        {"mcp_poll_interval_seconds": 0},
        {"gpu_sku": "bad sku!"},
    ],
)
def test_headless_spec_validation_rejects_invalid_inputs(
    tmp_path: Path,
    bad_kwargs: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        _make_spec(tmp_path, **bad_kwargs)


def test_launch_and_poll_real_detached_async_job_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure detached worker works even if PYTHONPATH is unset in os.environ!
    monkeypatch.delenv("PYTHONPATH", raising=False)
    spec = _make_spec(
        tmp_path,
        job_id="detached-ok",
        auto_unassign=False,
        command=[
            sys.executable,
            "-c",
            "import time; print('line-1', flush=True); time.sleep(0.15); print('line-2', flush=True)",
        ],
    )
    t0 = time.monotonic()
    handle = launch_async_job(spec)
    launch_dt = time.monotonic() - t0

    assert launch_dt < 2.0
    assert handle.pid > 0
    assert handle.pid_path.is_file()
    assert handle.status_path.is_file()
    assert handle.events_path.is_file()
    assert handle.stdout_path.is_file()

    # Verify detached session / process group isolation (if still alive at check instant).
    if hasattr(os, "getpgid") and hasattr(os, "getpgrp"):
        try:
            worker_pgid = os.getpgid(handle.pid)
            assert worker_pgid != os.getpgrp()
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + 8.0
    status = poll_async_job(handle, tail_lines=40)
    while (status.running or not status.done) and time.monotonic() < deadline:
        time.sleep(0.05)
        status = poll_async_job(handle.job_dir, tail_lines=40)

    assert status.done is True
    assert status.running is False
    assert status.state == "completed"
    assert status.ok is True
    assert status.returncode == 0
    assert "line-1" in status.log_tail
    assert "line-2" in status.log_tail
    assert (spec.drive_output_dir / "DONE.sha256").is_file()


def test_launch_and_poll_real_detached_job_failure(tmp_path: Path) -> None:
    spec = _make_spec(
        tmp_path,
        job_id="detached-fail",
        auto_unassign=False,
        command=[
            sys.executable,
            "-c",
            "import sys; print('boom-err', file=sys.stderr); sys.exit(2)",
        ],
    )
    handle = launch_async_job(spec)

    deadline = time.monotonic() + 8.0
    status = poll_async_job(handle)
    while (status.running or not status.done) and time.monotonic() < deadline:
        time.sleep(0.05)
        status = poll_async_job(handle)

    assert status.done is True
    assert status.running is False
    assert status.state == "failed"
    assert status.ok is False
    assert status.returncode == 2
    assert "boom-err" in status.log_tail


def test_poll_detects_stalled_job_and_handles_corrupt_inputs(tmp_path: Path) -> None:
    # 1. Missing directory -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        poll_async_job(tmp_path / "does_not_exist")

    # 2. Corrupt status.json -> ValueError
    bad_status_dir = tmp_path / "corrupt_status"
    bad_status_dir.mkdir()
    (bad_status_dir / "status.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt status.json"):
        poll_async_job(bad_status_dir)

    # 3. Invalid PID file -> ValueError
    bad_pid_dir = tmp_path / "bad_pid"
    bad_pid_dir.mkdir()
    (bad_pid_dir / "pid").write_text("not-a-pid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid PID"):
        poll_async_job(bad_pid_dir)

    # 4. Stalled live process detection (stale stdout.log mtime + live PID)
    stall_dir = tmp_path / "stalled_job"
    stall_dir.mkdir()
    (stall_dir / "pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    (stall_dir / "status.json").write_text(
        json.dumps(
            {
                "job_id": "stalled-1",
                "state": "running",
                "pid": os.getpid(),
                "started_at": time.time() - 600.0,
                "stall_timeout_minutes": 1.0,
            }
        ),
        encoding="utf-8",
    )
    log_file = stall_dir / "stdout.log"
    log_file.write_text("last line before hang\n", encoding="utf-8")
    stale_ts = time.time() - 600.0
    os.utime(log_file, (stale_ts, stale_ts))

    st = poll_async_job(stall_dir, tail_lines=10)
    assert st.running is True
    assert st.stalled is True
    assert st.ok is False
    assert "last line before hang" in st.log_tail

    # 5. dataclasses.replace flips computed ok property to False automatically!
    completed = AsyncJobStatus(
        job_id="rep",
        state="completed",
        running=False,
        stalled=False,
        returncode=0,
        elapsed_seconds=1.2,
        log_tail="done",
        done=True,
    )
    assert completed.ok is True
    stalled_copy = dataclasses.replace(
        completed,
        state="stalled",
        stalled=True,
        running=False,
        done=True,
    )
    assert stalled_copy.ok is False


def test_outer_teardown_success_calls_delete_runtime(tmp_path: Path) -> None:
    spec = _make_spec(tmp_path, job_id="outer-ok")
    trace: list[str] = []
    polls = [
        AsyncJobStatus("outer-ok", "running", True, False, None, 0.2, "step 1", done=False),
        AsyncJobStatus("outer-ok", "completed", False, False, 0, 1.0, "done", done=True),
    ]

    def _create(_sp: HeadlessJobSpec) -> str:
        trace.append("create")
        return "rt-123"

    def _launch(rid: str, _sp: HeadlessJobSpec) -> str:
        trace.append(f"launch:{rid}")
        return "handle-123"

    def _poll(rid: str, handle: str) -> AsyncJobStatus:
        trace.append(f"poll:{rid}:{handle}")
        return polls.pop(0)

    def _delete(rid: str) -> None:
        trace.append(f"delete:{rid}")

    res = run_with_outer_teardown(
        spec,
        create_runtime_fn=_create,
        launch_fn=_launch,
        poll_fn=_poll,
        delete_runtime_fn=_delete,
        sleep_fn=lambda _s: trace.append("sleep"),
    )

    assert res.ok is True
    assert res.state == "completed"
    assert res.runtime_id == "rt-123"
    assert res.runtime_deleted is True
    assert res.poll_count == 2
    assert trace == [
        "create",
        "launch:rt-123",
        "poll:rt-123:handle-123",
        "sleep",
        "poll:rt-123:handle-123",
        "delete:rt-123",
    ]


def test_outer_teardown_on_launch_error_and_interrupt_and_stall(tmp_path: Path) -> None:
    spec = _make_spec(tmp_path, job_id="outer-fail")

    # 1. launch_fn raises -> delete_runtime_fn still runs
    deleted1: list[str] = []
    with pytest.raises(RuntimeError, match="launch boom"):
        run_with_outer_teardown(
            spec,
            create_runtime_fn=lambda _s: "rt-launch-err",
            launch_fn=lambda _r, _s: (_ for _ in ()).throw(RuntimeError("launch boom")),
            poll_fn=lambda _r, _h: None,
            delete_runtime_fn=deleted1.append,
            sleep_fn=lambda _s: None,
        )
    assert deleted1 == ["rt-launch-err"]

    # 2. poll_fn raises KeyboardInterrupt -> delete_runtime_fn still runs
    deleted2: list[str] = []
    with pytest.raises(KeyboardInterrupt):
        run_with_outer_teardown(
            spec,
            create_runtime_fn=lambda _s: "rt-kb",
            launch_fn=lambda _r, _s: "h",
            poll_fn=lambda _r, _h: (_ for _ in ()).throw(KeyboardInterrupt()),
            delete_runtime_fn=deleted2.append,
            sleep_fn=lambda _s: None,
        )
    assert deleted2 == ["rt-kb"]

    # 3. Stalled status (mutated via dataclasses.replace) -> ok=False & deleted
    deleted3: list[str] = []
    base_ok = AsyncJobStatus("outer-fail", "completed", False, False, 0, 1.0, "", done=True)
    stalled_status = dataclasses.replace(base_ok, state="stalled", stalled=True)
    res_stalled = run_with_outer_teardown(
        spec,
        create_runtime_fn=lambda _s: "rt-stall",
        launch_fn=lambda _r, _s: "h",
        poll_fn=lambda _r, _h: stalled_status,
        delete_runtime_fn=deleted3.append,
        sleep_fn=lambda _s: None,
    )
    assert res_stalled.ok is False
    assert res_stalled.stalled is True
    assert res_stalled.runtime_deleted is True
    assert deleted3 == ["rt-stall"]

    # 4. create_runtime_fn raises -> delete_runtime_fn is NOT called with None
    deleted4: list[str] = []
    with pytest.raises(RuntimeError, match="quota exhausted"):
        run_with_outer_teardown(
            spec,
            create_runtime_fn=lambda _s: (_ for _ in ()).throw(RuntimeError("quota exhausted")),
            launch_fn=lambda _r, _s: "h",
            poll_fn=lambda _r, _h: base_ok,
            delete_runtime_fn=deleted4.append,
            sleep_fn=lambda _s: None,
        )
    assert deleted4 == []


def test_render_mcp_snippets_and_cli_commands(tmp_path: Path) -> None:
    tricky_work = tmp_path / "dir with 'quotes' and spaces"
    spec = _make_spec(
        tmp_path,
        job_id="render-01",
        work_dir=tricky_work,
        command=[sys.executable, "-c", "print('hello \"world\"')"],
    )

    launch_code = render_mcp_launch_snippet(spec)
    poll_code = render_mcp_poll_snippet(tricky_work / "render-01", tail_lines=25)

    ast.parse(launch_code)
    ast.parse(poll_code)
    assert "launch_async_job" in launch_code
    assert "time.sleep" not in launch_code
    assert "poll_async_job" in poll_code
    assert "time.sleep" not in poll_code

    cmds = render_cli_commands(spec)
    assert "google_colab_cli_auth" in cmds
    assert "google_colab_cli_create_runtime" in cmds
    assert "google_colab_cli_delete_runtime" in cmds
    assert "mcp_delete_runtime" in cmds
    assert "colab_terminal_agy" in cmds
    assert any("google-colab-cli" in tok for tok in cmds["google_colab_cli_create_runtime"])
    assert any("delete" in tok for tok in cmds["google_colab_cli_delete_runtime"])
    assert cmds["colab_terminal_agy"][0] == "agy"


@pytest.mark.parametrize(
    ("work_in", "drive_in"),
    [
        ("/content/work", "/content/drive/MyDrive/StrataQ/logs"),
        (r"\content\work", r"\content\drive\MyDrive\StrataQ\logs"),
        ("/content/work/", "/content/drive/MyDrive/StrataQ/logs/"),
    ],
)
def test_render_posix_colab_paths_across_windows_and_backslash_inputs(
    work_in: str,
    drive_in: str,
) -> None:
    spec = HeadlessJobSpec(
        job_id="posix-01",
        command=["python3", "-m", "strataq", "eval", "--dry-run"],
        work_dir=work_in,
        drive_output_dir=drive_in,
        gpu_sku="A100_80GB",
    )
    launch_code = render_mcp_launch_snippet(spec)
    ast.parse(launch_code)
    assert "work_dir='/content/work'" in launch_code
    assert "drive_output_dir='/content/drive/MyDrive/StrataQ/logs'" in launch_code
    assert "\\content" not in launch_code

    for poll_target in (
        f"{work_in.rstrip('/\\')}/posix-01",
        PureWindowsPath(r"\content\work\posix-01"),
        PurePosixPath("/content/work/posix-01"),
    ):
        poll_code = render_mcp_poll_snippet(poll_target, tail_lines=30)
        ast.parse(poll_code)
        assert "Path('/content/work/posix-01')" in poll_code
        assert "\\content" not in poll_code

    cmds = render_cli_commands(spec)
    for key in ("google_colab_cli_launch", "google_colab_cli_poll", "colab_terminal_agy"):
        joined = " ".join(cmds[key])
        assert "\\content" not in joined, f"Backslash leaked in {key}: {cmds[key]!r}"
    assert "/content/work" in cmds["google_colab_cli_launch"]
    assert "/content/drive/MyDrive/StrataQ/logs" in cmds["google_colab_cli_launch"]
    assert "/content/work/posix-01" in cmds["google_colab_cli_poll"]
    assert "/content/work" in cmds["colab_terminal_agy"]
    assert "/content/drive/MyDrive/StrataQ/logs" in cmds["colab_terminal_agy"]

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for subcmd, extra in (
        ("render-mcp", ["--mode", "both"]),
        ("render-cli", []),
        ("run-outer", ["--backend", "dry-run"]),
    ):
        cp = subprocess.run(
            [
                sys.executable,
                str(CLI_SCRIPT),
                subcmd,
                *extra,
                "--job-id",
                "posix-01",
                "--work-dir",
                work_in,
                "--drive-output-dir",
                drive_in,
                "--gpu-sku",
                "A100_80GB",
                "--",
                "python3",
                "-c",
                "print(1)",
            ],
            capture_output=True,
            text=True,
            env=clean_env,
            check=False,
        )
        assert cp.returncode == 0, cp.stdout + cp.stderr
        payload = json.loads(cp.stdout)
        if subcmd == "render-mcp":
            assert payload["job_dir"] == "/content/work/posix-01"
            assert "work_dir='/content/work'" in payload["launch_snippet"]
            assert (
                "drive_output_dir='/content/drive/MyDrive/StrataQ/logs'"
                in payload["launch_snippet"]
            )
            assert "Path('/content/work/posix-01')" in payload["poll_snippet"]
        elif subcmd == "render-cli":
            assert "/content/work/posix-01" in payload["commands"]["google_colab_cli_poll"]
            assert "/content/work" in payload["commands"]["google_colab_cli_launch"]
        else:
            assert payload["spec"]["work_dir"] == "/content/work"
            assert (
                payload["spec"]["drive_output_dir"]
                == "/content/drive/MyDrive/StrataQ/logs"
            )
            assert "/content/work/posix-01" in payload["cli_commands"]["google_colab_cli_poll"]


def test_colab_headless_run_script_cli_smoke(tmp_path: Path) -> None:
    # Run without PYTHONPATH to verify self-bootstrapping sys.path works!
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    cp_help = subprocess.run(
        [sys.executable, str(CLI_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        env=clean_env,
        check=False,
    )
    assert cp_help.returncode == 0
    assert "launch" in cp_help.stdout and "validate-kit" in cp_help.stdout

    # validate-kit on real repo
    cp_kit = subprocess.run(
        [sys.executable, str(CLI_SCRIPT), "validate-kit"],
        capture_output=True,
        text=True,
        env=clean_env,
        check=False,
    )
    assert cp_kit.returncode == 0, cp_kit.stdout + cp_kit.stderr
    assert json.loads(cp_kit.stdout)["valid"] is True

    # render-mcp & render-cli
    cp_mcp = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "render-mcp",
            "--job-id",
            "cli-mcp-1",
            "--work-dir",
            str(tmp_path / "w"),
            "--drive-output-dir",
            str(tmp_path / "d"),
            "--gpu-sku",
            "CPU",
            "--",
            sys.executable,
            "-V",
        ],
        capture_output=True,
        text=True,
        env=clean_env,
        check=False,
    )
    assert cp_mcp.returncode == 0
    mcp_json = json.loads(cp_mcp.stdout)
    ast.parse(mcp_json["launch_snippet"])
    ast.parse(mcp_json["poll_snippet"])

    # Invalid budget >= 300 must exit non-zero
    cp_bad = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "render-mcp",
            "--job-id",
            "bad-budget",
            "--work-dir",
            str(tmp_path / "w"),
            "--drive-output-dir",
            str(tmp_path / "d"),
            "--mcp-call-budget-seconds",
            "300",
            "--",
            sys.executable,
            "-V",
        ],
        capture_output=True,
        text=True,
        env=clean_env,
        check=False,
    )
    assert cp_bad.returncode != 0

    # Real local-subprocess outer lifecycle via CLI
    cp_outer = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "run-outer",
            "--backend",
            "local-subprocess",
            "--job-id",
            "cli-outer-1",
            "--work-dir",
            str(tmp_path / "outer_w"),
            "--drive-output-dir",
            str(tmp_path / "outer_d"),
            "--gpu-sku",
            "CPU",
            "--mcp-poll-interval-seconds",
            "0.05",
            "--flush-sleep-seconds",
            "0",
            "--no-auto-unassign",
            "--",
            sys.executable,
            "-c",
            "print('outer-cli-ok')",
        ],
        capture_output=True,
        text=True,
        env=clean_env,
        check=False,
    )
    assert cp_outer.returncode == 0, cp_outer.stdout + cp_outer.stderr
    outer_data = json.loads(cp_outer.stdout)
    assert outer_data["ok"] is True
    assert outer_data["result"]["runtime_deleted"] is True


def test_detached_async_job_never_calls_colab_unassign_under_pytest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Running tests on a live Colab VM must never call real unassign() or flush_and_unmount()."""
    from strataq.colab.controller import ColabRunConfig, run_quota_safe_job

    # 1. In-process sys.modules fake google.colab + TBE_RUNTIME_ADDR
    inproc_calls: list[str] = []
    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_drive = types.ModuleType("google.colab.drive")
    fake_runtime = types.ModuleType("google.colab.runtime")
    fake_drive.flush_and_unmount = lambda: inproc_calls.append("flush")  # type: ignore[attr-defined]
    fake_runtime.unassign = lambda: inproc_calls.append("unassign")  # type: ignore[attr-defined]
    fake_colab.drive = fake_drive  # type: ignore[attr-defined]
    fake_colab.runtime = fake_runtime  # type: ignore[attr-defined]
    fake_google.colab = fake_colab  # type: ignore[attr-defined]
    for mod_name, mod_obj in (
        ("google", fake_google),
        ("google.colab", fake_colab),
        ("google.colab.drive", fake_drive),
        ("google.colab.runtime", fake_runtime),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    monkeypatch.setenv("TBE_RUNTIME_ADDR", "127.0.0.1:9999")
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_m5_headless_runner::guard")
    monkeypatch.delenv("STRATAQ_DISABLE_COLAB_RUNTIME_HOOKS", raising=False)
    monkeypatch.delenv("MEMT_DISABLE_COLAB_RUNTIME_HOOKS", raising=False)

    cfg = ColabRunConfig(
        command=[sys.executable, "-c", "print('guard-inproc')"],
        drive_output_dir=tmp_path / "inproc_guard",
        max_wall_minutes=1.0,
        stall_timeout_minutes=1.0,
        auto_unassign=True,
        flush_sleep_seconds=0.0,
    )
    res_guarded = run_quota_safe_job(cfg, runtime_hooks=None)
    assert res_guarded.ok is True
    assert inproc_calls == []

    # 2. Real detached subprocess with fake google.colab shadowing site-packages (safe on Colab!)
    sentinel = tmp_path / "colab_hook_events.log"
    fake_site = tmp_path / "fake_site"
    pkg_dir = fake_site / "google" / "colab"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("from . import drive, runtime\n", encoding="utf-8")
    (pkg_dir / "drive.py").write_text(
        "import os\n"
        "def flush_and_unmount():\n"
        "    with open(os.environ['MEMT_FAKE_COLAB_LOG'], 'a', encoding='utf-8') as fh:\n"
        "        fh.write('flush\\n')\n",
        encoding="utf-8",
    )
    (pkg_dir / "runtime.py").write_text(
        "import os\n"
        "def unassign():\n"
        "    with open(os.environ['MEMT_FAKE_COLAB_LOG'], 'a', encoding='utf-8') as fh:\n"
        "        fh.write('unassign\\n')\n",
        encoding="utf-8",
    )
    (fake_site / "sitecustomize.py").write_text(
        "import os, sys, types\n"
        "if os.environ.get('MEMT_FAKE_COLAB_LOG'):\n"
        "    _g = sys.modules.get('google') or types.ModuleType('google')\n"
        "    _c = types.ModuleType('google.colab')\n"
        "    _d = types.ModuleType('google.colab.drive')\n"
        "    _r = types.ModuleType('google.colab.runtime')\n"
        "    def _log(tok):\n"
        "        with open(os.environ['MEMT_FAKE_COLAB_LOG'], 'a', encoding='utf-8') as fh:\n"
        "            fh.write(tok + '\\n')\n"
        "    _d.flush_and_unmount = lambda: _log('flush')\n"
        "    _r.unassign = lambda: _log('unassign')\n"
        "    _c.drive = _d\n"
        "    _c.runtime = _r\n"
        "    _g.colab = _c\n"
        "    sys.modules['google'] = _g\n"
        "    sys.modules['google.colab'] = _c\n"
        "    sys.modules['google.colab.drive'] = _d\n"
        "    sys.modules['google.colab.runtime'] = _r\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MEMT_FAKE_COLAB_LOG", str(sentinel))
    monkeypatch.setenv("PYTHONPATH", str(fake_site))

    spec_guarded = _make_spec(
        tmp_path / "guarded",
        job_id="detached-guard-pytest",
        auto_unassign=True,
        command=[sys.executable, "-c", "print('detached-guarded-ok')"],
    )
    handle = launch_async_job(spec_guarded)
    deadline = time.monotonic() + 8.0
    status = poll_async_job(handle)
    while (status.running or not status.done) and time.monotonic() < deadline:
        time.sleep(0.05)
        status = poll_async_job(handle)
    assert status.done is True and status.ok is True
    assert not sentinel.exists()

    # 3. Positive production control (outside pytest & disable env var): flush -> unassign fires!
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("STRATAQ_DISABLE_COLAB_RUNTIME_HOOKS", raising=False)
    monkeypatch.delenv("MEMT_DISABLE_COLAB_RUNTIME_HOOKS", raising=False)
    res_prod = run_quota_safe_job(cfg, runtime_hooks=None)
    assert res_prod.ok is True
    assert inproc_calls == ["flush", "unassign"]

    spec_prod = _make_spec(
        tmp_path / "prod",
        job_id="detached-prod-hooks",
        auto_unassign=True,
        command=[sys.executable, "-c", "print('detached-prod-ok')"],
    )
    handle_prod = launch_async_job(spec_prod)
    deadline = time.monotonic() + 8.0
    status_prod = poll_async_job(handle_prod)
    while (status_prod.running or not status_prod.done) and time.monotonic() < deadline:
        time.sleep(0.05)
        status_prod = poll_async_job(handle_prod)
    assert status_prod.done is True and status_prod.ok is True
    assert sentinel.read_text(encoding="utf-8").splitlines() == ["flush", "unassign"]


def _copy_handoff_kit(dst: Path) -> None:
    rel_files = [
        "docs/COLAB_AUTO_SETUP.md",
        ".agents/skills/colab-autonomous-gpu/SKILL.md",
        "configs/colab_mcp_config.example.json",
        "scripts/colab_headless_run.py",
        "notebooks/00_infra_benchmark.ipynb",
        "notebooks/01_verify_and_smoke_test.ipynb",
        "notebooks/02_train_strataq_qwen4.ipynb",
        "notebooks/03_eval_strataq_qwen4.ipynb",
    ]
    for rel in rel_files:
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, target)


def test_validate_handoff_kit_real_repo_passes() -> None:
    report = validate_handoff_kit(REPO_ROOT)
    assert report["valid"] is True, report["errors"]
    assert report["ok"] is True
    assert report["missing"] == []
    assert report["errors"] == []


@pytest.mark.parametrize(
    "mutation",
    [
        "wrong_url_key",
        "wrong_endpoint",
        "broken_mcp_json",
        "empty_mcp_json",
        "missing_drive_id_in_doc",
        "missing_zero_bloat_in_skill",
        "syntax_error_headless_script",
        "missing_notebook",
        "forbidden_agents_md",
    ],
)
def test_validate_handoff_kit_rejects_broken_copies(tmp_path: Path, mutation: str) -> None:
    kit_root = tmp_path / mutation
    _copy_handoff_kit(kit_root)
    assert validate_handoff_kit(kit_root)["valid"] is True

    if mutation == "wrong_url_key":
        (kit_root / "configs/colab_mcp_config.example.json").write_text(
            json.dumps({"mcpServers": {"colab": {"url": COLAB_MCP_ENDPOINT}}}),
            encoding="utf-8",
        )
    elif mutation == "wrong_endpoint":
        (kit_root / "configs/colab_mcp_config.example.json").write_text(
            json.dumps({"mcpServers": {"colab": {"serverUrl": "https://example.com/mcp"}}}),
            encoding="utf-8",
        )
    elif mutation == "broken_mcp_json":
        (kit_root / "configs/colab_mcp_config.example.json").write_text("{bad", encoding="utf-8")
    elif mutation == "empty_mcp_json":
        (kit_root / "configs/colab_mcp_config.example.json").write_text("{}", encoding="utf-8")
    elif mutation == "missing_drive_id_in_doc":
        doc = kit_root / "docs/COLAB_AUTO_SETUP.md"
        doc.write_text(
            doc.read_text(encoding="utf-8").replace(DEFAULT_DRIVE_PROJECT_FOLDER_ID, "REDACTED"),
            encoding="utf-8",
        )
    elif mutation == "missing_zero_bloat_in_skill":
        skill = kit_root / ".agents/skills/colab-autonomous-gpu/SKILL.md"
        text = skill.read_text(encoding="utf-8")
        for tok in ("zero-bloat", "Zero-Bloat", "lightweight", "Lightweight", "no local weights"):
            text = text.replace(tok, "redacted")
        skill.write_text(text, encoding="utf-8")
    elif mutation == "syntax_error_headless_script":
        (kit_root / "scripts/colab_headless_run.py").write_text("def broken(:\n", encoding="utf-8")
    elif mutation == "missing_notebook":
        (kit_root / "notebooks/02_train_strataq_qwen4.ipynb").unlink()
    elif mutation == "forbidden_agents_md":
        (kit_root / "AGENTS.md").write_text("# forbidden\n", encoding="utf-8")

    rep = validate_handoff_kit(kit_root)
    assert rep["valid"] is False, f"Mutation {mutation} should have failed validation"
    assert len(rep["errors"]) > 0 or len(rep["missing"]) > 0
    assert DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID in (REPO_ROOT / "docs/COLAB_AUTO_SETUP.md").read_text(
        encoding="utf-8"
    )
