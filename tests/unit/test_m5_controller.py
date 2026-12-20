"""Unit tests for M5 Colab package exports and quota-safe subprocess controller."""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import strataq.colab as colab_pkg
from strataq.colab import (
    COLAB_MCP_ENDPOINT,
    COLAB_NOTEBOOK_MIME_TYPE,
    DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
    DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    DRIVE_PROJECT_SUBDIRS,
    MCP_EXECUTE_CODE_TIMEOUT_SECONDS,
)
from strataq.colab.controller import (
    ColabRunConfig,
    RuntimeHooks,
    run_quota_safe_job,
)


class _HookRecorder:
    def __init__(
        self,
        *,
        fail_on_flush: bool = False,
        fail_on_unassign: bool = False,
    ) -> None:
        self.events: list[str] = []
        self.api_commit_args: list[tuple[Any, ...]] = []
        self.sleep_calls: list[float] = []
        self.fail_on_flush = fail_on_flush
        self.fail_on_unassign = fail_on_unassign

    def flush_drive(self) -> None:
        self.events.append("flush")
        if self.fail_on_flush:
            raise OSError("Simulated DriveFS flush timeout")

    def unassign_runtime(self) -> None:
        self.events.append("unassign")
        if self.fail_on_unassign:
            raise RuntimeError("Simulated unassign transport error")

    def drive_api_commit(self, out_dir: Path, status_path: Path, manifest_path: Path) -> None:
        self.events.append("api_commit")
        self.api_commit_args.append((out_dir, status_path, manifest_path))

    def sleep(self, seconds: float) -> None:
        self.events.append("sleep")
        self.sleep_calls.append(seconds)

    def as_hooks(self, *, include_api_commit: bool = False) -> RuntimeHooks:
        return RuntimeHooks(
            flush_drive=self.flush_drive,
            unassign_runtime=self.unassign_runtime,
            drive_api_commit=self.drive_api_commit if include_api_commit else None,
            sleep=self.sleep,
        )


def _verify_sha256_manifest(out_dir: Path, manifest_path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    lines = [ln for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines, "DONE.sha256 must not be empty"
    for line in lines:
        digest, rel = line.split("  ", 1)
        assert len(digest) == 64
        target = out_dir / rel
        assert target.is_file(), f"Manifest entry missing on disk: {rel}"
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == actual, f"SHA-256 mismatch for {rel}"
        entries[rel] = digest
    return entries


def test_colab_package_locked_constants_and_zero_ml_imports() -> None:
    assert DEFAULT_DRIVE_PROJECT_FOLDER_ID == os.environ.get(
        "STRATAQ_DRIVE_FOLDER_ID", "YOUR_STRATAQ_DRIVE_FOLDER_ID"
    )
    assert DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID == os.environ.get(
        "STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID", "YOUR_COLAB_NOTEBOOKS_FOLDER_ID"
    )
    assert COLAB_NOTEBOOK_MIME_TYPE == "application/vnd.google.colaboratory"
    assert COLAB_MCP_ENDPOINT == "https://colaboratory.googleapis.com/mcp"
    assert type(MCP_EXECUTE_CODE_TIMEOUT_SECONDS) is int
    assert MCP_EXECUTE_CODE_TIMEOUT_SECONDS == 300
    assert DRIVE_PROJECT_SUBDIRS == (
        "weights",
        "checkpoints",
        "datasets",
        "hf_cache",
        "wheels",
        "logs",
        "eval_reports",
        "snapshots",
        "benchmarks",
        "workspace_mirror",
    )
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    probe = (
        "import json, sys; "
        f"sys.path.insert(0, {src_dir!r}); "
        "before = set(sys.modules); "
        "import strataq.colab; "
        "forbidden = {'torch', 'transformers', 'numpy', 'safetensors', 'nbformat'}; "
        "print(json.dumps(sorted(forbidden & (set(sys.modules) - before))))"
    )
    cp = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0, cp.stdout + cp.stderr
    assert json.loads(cp.stdout) == []
    assert colab_pkg.__all__ == sorted(colab_pkg.__all__)


def test_controller_success_writes_status_sha256_and_order(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_ok"
    rec = _HookRecorder()
    cfg = ColabRunConfig(
        command=[
            sys.executable,
            "-c",
            "import sys; print('stdout-line'); print('stderr-line', file=sys.stderr)",
        ],
        drive_output_dir=out_dir,
        max_wall_minutes=1.0,
        stall_timeout_minutes=1.0,
        flush_sleep_seconds=0.01,
    )
    assert cfg.auto_unassign is True
    assert cfg.use_drive_api_commit is False

    res = run_quota_safe_job(cfg, runtime_hooks=rec.as_hooks())

    assert res.ok is True
    assert res.status == "completed"
    assert res.state == "completed"
    assert res.returncode == 0
    assert res.termination_reason is None
    assert res.timed_out is False
    assert res.stalled is False
    assert res.killed_by_watchdog is False
    assert res.flushed is True
    assert res.unassigned is True
    assert rec.events == ["flush", "sleep", "unassign"]
    assert rec.sleep_calls == [0.01]

    stdout_text = res.stdout_path.read_text(encoding="utf-8")
    assert "stdout-line" in stdout_text
    assert "stderr-line" in stdout_text

    status_obj = json.loads(res.status_path.read_text(encoding="utf-8"))
    assert status_obj["status"] == "completed"
    assert status_obj["ok"] is True
    assert status_obj["returncode"] == 0

    manifest = _verify_sha256_manifest(out_dir, res.manifest_path)
    assert "status.json" in manifest
    assert "stdout.log" in manifest


def test_controller_child_nonzero_crash_still_flushes_and_unassigns(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_crash"
    rec = _HookRecorder()
    cfg = ColabRunConfig(
        command=[
            sys.executable,
            "-c",
            "import sys; print('CUDA out of memory', file=sys.stderr); sys.exit(7)",
        ],
        drive_output_dir=out_dir,
        max_wall_minutes=1.0,
        stall_timeout_minutes=1.0,
        flush_sleep_seconds=0,
    )

    res = run_quota_safe_job(cfg, runtime_hooks=rec.as_hooks())

    assert res.ok is False
    assert res.status == "failed"
    assert res.returncode == 7
    assert res.termination_reason == "nonzero_exit"
    assert res.flushed is True
    assert res.unassigned is True
    assert rec.events == ["flush", "unassign"]
    assert "CUDA out of memory" in res.stdout_path.read_text(encoding="utf-8")
    _verify_sha256_manifest(out_dir, res.manifest_path)


def test_controller_child_signal_kill_still_flushes_and_unassigns(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_sigkill"
    rec = _HookRecorder()
    cfg = ColabRunConfig(
        command=[
            sys.executable,
            "-c",
            "import os, signal; print('about to crash', flush=True); os.kill(os.getpid(), signal.SIGKILL)",
        ],
        drive_output_dir=out_dir,
        max_wall_minutes=1.0,
        stall_timeout_minutes=1.0,
        flush_sleep_seconds=0,
    )

    res = run_quota_safe_job(cfg, runtime_hooks=rec.as_hooks())

    assert res.ok is False
    assert res.status == "failed"
    assert res.returncode in (-signal.SIGKILL, 128 + signal.SIGKILL)
    assert res.flushed is True
    assert res.unassigned is True
    assert rec.events == ["flush", "unassign"]
    assert res.pid is not None
    # Verify child PID has been reaped cleanly.
    with pytest.raises(ProcessLookupError):
        os.kill(res.pid, 0)


def test_controller_wall_clock_watchdog_kills_hung_child_and_grandchild(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_wall"
    grandchild_pid_file = tmp_path / "grandchild.pid"
    rec = _HookRecorder()
    script = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(grandchild_pid_file)!r}, 'w').write(str(p.pid))\n"
        "print('spawned', p.pid, flush=True)\n"
        "while True:\n"
        "    print('heartbeat', flush=True)\n"
        "    time.sleep(0.1)\n"
    )
    cfg = ColabRunConfig(
        command=[sys.executable, "-c", script],
        drive_output_dir=out_dir,
        max_wall_minutes=0.015,  # 0.9s
        stall_timeout_minutes=1.0,
        flush_sleep_seconds=0,
        graceful_terminate_seconds=0.3,
    )
    t0 = time.monotonic()
    res = run_quota_safe_job(cfg, runtime_hooks=rec.as_hooks())
    elapsed = time.monotonic() - t0

    assert elapsed < 6.0
    assert res.ok is False
    assert res.status == "wall_timeout"
    assert res.timed_out is True
    assert res.stalled is False
    assert res.killed_by_watchdog is True
    assert res.termination_reason == "wall_timeout"
    assert res.flushed is True
    assert res.unassigned is True
    assert rec.events == ["flush", "unassign"]

    if grandchild_pid_file.is_file():
        gpid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
        # Give OS a tiny moment to complete group cleanup after SIGTERM/SIGKILL.
        deadline = time.monotonic() + 2.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(gpid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        assert alive is False, f"Grandchild PID {gpid} leaked after process-group kill"


def test_controller_stall_watchdog_kills_silent_child(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_stall"
    rec = _HookRecorder()
    cfg = ColabRunConfig(
        command=[
            sys.executable,
            "-c",
            "import time; print('starting', flush=True); time.sleep(60)",
        ],
        drive_output_dir=out_dir,
        max_wall_minutes=5.0,
        stall_timeout_minutes=0.015,  # 0.9s
        flush_sleep_seconds=0,
        graceful_terminate_seconds=0.3,
    )
    t0 = time.monotonic()
    res = run_quota_safe_job(cfg, runtime_hooks=rec.as_hooks())
    elapsed = time.monotonic() - t0

    assert elapsed < 6.0
    assert res.ok is False
    assert res.status == "stall_timeout"
    assert res.stalled is True
    assert res.timed_out is False
    assert res.killed_by_watchdog is True
    assert res.termination_reason == "stall_timeout"
    assert res.flushed is True
    assert res.unassigned is True
    assert rec.events == ["flush", "unassign"]


@pytest.mark.parametrize("exc_cls", [KeyboardInterrupt, SystemExit])
def test_controller_interrupt_and_system_exit_still_flush_and_unassign(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: type[BaseException],
) -> None:
    out_dir = tmp_path / f"run_{exc_cls.__name__}"
    rec = _HookRecorder()
    orig_wait = subprocess.Popen.wait
    triggered = False

    def _interrupting_wait(self: Any, *args: Any, **kwargs: Any) -> int:
        nonlocal triggered
        if not triggered:
            triggered = True
            raise exc_cls("Simulated interrupt")
        return int(orig_wait(self, *args, **kwargs))

    monkeypatch.setattr(subprocess.Popen, "wait", _interrupting_wait)

    cfg = ColabRunConfig(
        command=[sys.executable, "-c", "import time; time.sleep(30)"],
        drive_output_dir=out_dir,
        max_wall_minutes=1.0,
        stall_timeout_minutes=1.0,
        flush_sleep_seconds=0,
        graceful_terminate_seconds=0.2,
    )
    with pytest.raises(exc_cls):
        run_quota_safe_job(cfg, runtime_hooks=rec.as_hooks())

    assert rec.events == ["flush", "unassign"]
    assert (out_dir / "status.json").is_file()
    assert (out_dir / "DONE.sha256").is_file()
    status_obj = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
    assert status_obj["status"] == "interrupted"


def test_controller_flush_error_never_blocks_unassign(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_flush_err"
    rec = _HookRecorder(fail_on_flush=True)
    cfg = ColabRunConfig(
        command=[sys.executable, "-c", "print('done')"],
        drive_output_dir=out_dir,
        max_wall_minutes=1.0,
        stall_timeout_minutes=1.0,
        flush_sleep_seconds=0,
    )

    res = run_quota_safe_job(cfg, runtime_hooks=rec.as_hooks())

    assert res.ok is True
    assert res.flushed is False
    assert res.flush_error is not None and "DriveFS flush timeout" in res.flush_error
    assert res.unassigned is True
    assert rec.events == ["flush", "unassign"]


def test_controller_auto_unassign_false_skips_unassign_only(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_no_unassign"
    rec = _HookRecorder()
    cfg = ColabRunConfig(
        command=[sys.executable, "-c", "print('keep alive')"],
        drive_output_dir=out_dir,
        max_wall_minutes=1.0,
        stall_timeout_minutes=1.0,
        auto_unassign=False,
        flush_sleep_seconds=0,
    )

    res = run_quota_safe_job(cfg, runtime_hooks=rec.as_hooks())

    assert res.ok is True
    assert res.flushed is True
    assert res.unassigned is False
    assert rec.events == ["flush"]


def test_controller_use_drive_api_commit_never_shells_out_with_injected_hooks(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run_api_commit"
    # Case 1: injected hooks WITHOUT drive_api_commit -> must NOT shell out to live gdrive!
    rec_no_api = _HookRecorder()
    cfg1 = ColabRunConfig(
        command=[sys.executable, "-c", "print('ok1')"],
        drive_output_dir=out_dir / "c1",
        max_wall_minutes=1.0,
        stall_timeout_minutes=1.0,
        flush_sleep_seconds=0,
        use_drive_api_commit=True,
    )
    res1 = run_quota_safe_job(cfg1, runtime_hooks=rec_no_api.as_hooks(include_api_commit=False))
    assert res1.ok is True
    assert res1.flushed is True
    assert res1.drive_api_committed is False
    assert res1.unassigned is True
    assert rec_no_api.events == ["flush", "unassign"]

    # Case 2: injected hooks WITH drive_api_commit -> invoked strictly before unassign!
    rec_with_api = _HookRecorder()
    cfg2 = ColabRunConfig(
        command=[sys.executable, "-c", "print('ok2')"],
        drive_output_dir=out_dir / "c2",
        max_wall_minutes=1.0,
        stall_timeout_minutes=1.0,
        flush_sleep_seconds=0,
        use_drive_api_commit=True,
    )
    res2 = run_quota_safe_job(cfg2, runtime_hooks=rec_with_api.as_hooks(include_api_commit=True))
    assert res2.ok is True
    assert res2.drive_api_committed is True
    assert rec_with_api.events == ["flush", "api_commit", "unassign"]
    assert len(rec_with_api.api_commit_args) == 1


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"command": []},
        {"command": "python3 -c 'print(1)'"},
        {"command": ["python3", ""]},
        {"command": ["python3", "bad\x00arg"]},
        {"drive_output_dir": ""},
        {"max_wall_minutes": 0},
        {"max_wall_minutes": -1.0},
        {"max_wall_minutes": True},
        {"max_wall_minutes": math.nan},
        {"max_wall_minutes": math.inf},
        {"max_wall_minutes": 10**400},
        {"stall_timeout_minutes": 0},
        {"stall_timeout_minutes": -0.5},
        {"stall_timeout_minutes": False},
        {"stall_timeout_minutes": math.nan},
        {"flush_sleep_seconds": -1.0},
        {"flush_sleep_seconds": True},
        {"flush_sleep_seconds": math.inf},
        {"auto_unassign": "yes"},
        {"use_drive_api_commit": 1},
    ],
)
def test_controller_config_validation_rejects_bad_inputs(
    tmp_path: Path,
    bad_kwargs: dict[str, Any],
) -> None:
    base: dict[str, Any] = {
        "command": [sys.executable, "-c", "print(1)"],
        "drive_output_dir": tmp_path / "out",
        "max_wall_minutes": 1.0,
        "stall_timeout_minutes": 1.0,
    }
    base.update(bad_kwargs)
    with pytest.raises(ValueError):
        ColabRunConfig(**base)
