"""Method 2A headless Colab MCP / google-colab-cli / agy runner with 300s-safe async execution.

Pure Python 3.11+ standard-library implementation. Explicitly bypasses Colab Hosted MCP
``execute_code``'s 300-second streaming timeout via detached subprocess launch + non-blocking
polling, and enforces outer caller-side ``try/finally: delete_runtime`` double-layer GPU
quota-leak protection.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePath, PurePosixPath
from typing import Any, Final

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
    _atomic_write_bytes,
    _atomic_write_json,
    _require_finite_float,
    _validate_command,
    _validate_path_arg,
    _write_sha256_manifest,
    run_quota_safe_job,
)

__all__ = [
    "AsyncJobHandle",
    "AsyncJobStatus",
    "COLAB_MCP_ENDPOINT",
    "COLAB_NOTEBOOK_MIME_TYPE",
    "DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID",
    "DEFAULT_DRIVE_PROJECT_FOLDER_ID",
    "DRIVE_PROJECT_SUBDIRS",
    "HeadlessJobSpec",
    "MCP_EXECUTE_CODE_TIMEOUT_SECONDS",
    "OuterRunResult",
    "REQUIRED_NOTEBOOK_NAMES",
    "SUCCESS_JOB_STATES",
    "TERMINAL_JOB_STATES",
    "launch_async_job",
    "poll_async_job",
    "render_cli_commands",
    "render_mcp_launch_snippet",
    "render_mcp_poll_snippet",
    "run_with_outer_teardown",
    "validate_handoff_kit",
]

REQUIRED_NOTEBOOK_NAMES: Final[tuple[str, ...]] = (
    "00_infra_benchmark.ipynb",
    "01_verify_and_smoke_test.ipynb",
    "02_train_strataq_qwen4.ipynb",
    "03_eval_strataq_qwen4.ipynb",
)

TERMINAL_JOB_STATES: Final[frozenset[str]] = frozenset(
    {
        "completed",
        "succeeded",
        "success",
        "ok",
        "done",
        "finished",
        "failed",
        "error",
        "crashed",
        "wall_timeout",
        "timeout",
        "stall_timeout",
        "stalled",
        "interrupted",
        "killed",
        "cancelled",
    }
)

SUCCESS_JOB_STATES: Final[frozenset[str]] = frozenset(
    {"completed", "succeeded", "success", "ok", "done", "finished"}
)

_JOB_ID_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_GPU_SKU_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9_.-]+\Z")
_PID_RE: Final[re.Pattern[str]] = re.compile(r"\A[1-9][0-9]*\Z")
_STANDALONE_COLAB_SCOPE_RE: Final[re.Pattern[str]] = re.compile(
    r"colaboratory(?!\.googleapis\.com)",
    re.IGNORECASE,
)
_AGY_WORD_RE: Final[re.Pattern[str]] = re.compile(r"\bagy\b", re.IGNORECASE)
_LOCAL_ZERO_BLOAT_MARKERS: Final[tuple[str, ...]] = (
    "lightweight",
    "zero-bloat",
    "zero bloat",
    "no local weights",
    "minimal local",
)
_HEADLESS_SCRIPT_MARKERS: Final[tuple[str, ...]] = (
    "headless_runner",
    "launch_async_job",
    "poll_async_job",
    "run_with_outer_teardown",
    "colab_headless",
)

# Tracks direct detached child Popen instances launched by this process so polling reaps them
# cleanly (preventing Linux zombie false-alive loops and Python ResourceWarnings).
_ACTIVE_WORKERS: dict[int, subprocess.Popen[Any]] = {}
_MAX_TRACKED_WORKERS: Final[int] = 256
_MAX_AUTO_POLLS: Final[int] = 10_000_000


def _to_remote_posix_path(path: str | PurePath) -> str:
    """Normalize a Colab/remote Linux path to POSIX forward-slash form on any host OS."""
    raw = path.as_posix() if isinstance(path, PurePath) else str(path)
    if "\\" in raw:
        raw = raw.replace("\\", "/")
    return str(PurePosixPath(raw))


def _join_remote_posix_path(base: str | PurePath, *parts: str) -> str:
    """Join POSIX path segments for remote Colab Linux targets without Windows backslashes."""
    posix_parts = [part.replace("\\", "/") for part in parts]
    return str(PurePosixPath(_to_remote_posix_path(base)).joinpath(*posix_parts))


def _is_pid_alive_windows(pid: int) -> bool:
    """Check Windows PID liveness via Win32 kernel32 without sending CTRL_C_EVENT."""
    if pid <= 0 or pid > 0xFFFFFFFF:
        return False
    import ctypes

    process_query_limited_info = 0x1000
    still_active = 259
    error_access_denied = 5

    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return False
    kernel32 = win_dll("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    kernel32.GetExitCodeProcess.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int

    handle = kernel32.OpenProcess(process_query_limited_info, 0, pid)
    if not handle:
        get_last_error = getattr(ctypes, "get_last_error", None)
        return bool(callable(get_last_error) and get_last_error() == error_access_denied)
    try:
        exit_code = ctypes.c_uint32()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return False
        return bool(exit_code.value == still_active)
    finally:
        kernel32.CloseHandle(handle)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _append_event(events_path: Path, event_payload: Mapping[str, Any]) -> None:
    events_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event_payload, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"
    with events_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def _read_proc_stat(pid: int) -> tuple[str, int] | None:
    """Return ``(state_char, starttime_ticks)`` from ``/proc/{pid}/stat`` on Linux, or None."""
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    rest = raw[rparen + 1 :].strip().split()
    if len(rest) < 20:
        return None
    state_char = rest[0]
    try:
        start_ticks = int(rest[19])
    except ValueError:
        return None
    return state_char, start_ticks


def _read_proc_start_ticks(pid: int) -> int | None:
    parsed = _read_proc_stat(pid)
    return parsed[1] if parsed is not None else None


def _prune_active_workers() -> None:
    stale: list[int] = []
    for wpid, proc in list(_ACTIVE_WORKERS.items()):
        if proc.poll() is not None:
            stale.append(wpid)
    for wpid in stale:
        _ACTIVE_WORKERS.pop(wpid, None)
    if len(_ACTIVE_WORKERS) > _MAX_TRACKED_WORKERS:
        excess = len(_ACTIVE_WORKERS) - _MAX_TRACKED_WORKERS
        for wpid in list(_ACTIVE_WORKERS.keys())[:excess]:
            _ACTIVE_WORKERS.pop(wpid, None)


def _is_pid_alive(pid: int | None, *, expected_start_ticks: int | None = None) -> bool:
    if pid is None or isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False

    tracked = _ACTIVE_WORKERS.get(pid)
    if tracked is not None:
        if tracked.poll() is not None:
            _ACTIVE_WORKERS.pop(pid, None)
            return False
        if expected_start_ticks is not None:
            stat = _read_proc_stat(pid)
            if stat is not None:
                if stat[0] in {"Z", "X", "x"} or stat[1] != expected_start_ticks:
                    return False
        return True

    if os.name == "nt":
        return _is_pid_alive_windows(pid)

    # Best-effort non-blocking reap if this process is the parent of a detached child.
    wnohang = getattr(os, "WNOHANG", None)
    if hasattr(os, "waitpid") and wnohang is not None:
        with contextlib.suppress(ChildProcessError, PermissionError, OSError):
            waited_pid, _ = os.waitpid(pid, wnohang)
            if waited_pid == pid:
                return False

    proc_stat = _read_proc_stat(pid)
    if proc_stat is not None:
        state_char, actual_ticks = proc_stat
        if state_char in {"Z", "X", "x"}:
            return False
        if expected_start_ticks is not None and actual_ticks != expected_start_ticks:
            return False
        return True

    # On Linux, if /proc exists and /proc/{pid}/stat could not be read, check if /proc/{pid}
    # itself disappeared before falling back to os.kill.
    if Path("/proc").is_dir() and not Path(f"/proc/{pid}").exists():
        return False

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _is_windows_os() -> bool:
    return os.name == "nt"


def _read_text_with_win_retry(path: Path, *, errors: str = "strict") -> str:
    """Read a UTF-8 text file, retrying transient Windows PermissionError during os.replace()."""
    is_windows = _is_windows_os()
    for attempt in range(6):
        try:
            return path.read_text(encoding="utf-8", errors=errors)
        except PermissionError:
            if not is_windows or attempt == 5:
                raise
            time.sleep(0.01 * (attempt + 1))
    raise AssertionError("unreachable")  # pragma: no cover


def _read_log_tail(stdout_path: Path, tail_lines: int) -> str:
    if tail_lines == 0 or not stdout_path.is_file():
        return ""
    chunk_size = 8192
    with stdout_path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        file_size = fh.tell()
        if file_size == 0:
            return ""
        pos = file_size
        chunks: list[bytes] = []
        newline_count = 0
        # Read backwards in bounded chunks until we have enough newlines or hit BOF.
        while pos > 0 and newline_count <= tail_lines + 1:
            read_size = min(chunk_size, pos)
            pos -= read_size
            fh.seek(pos)
            buf = fh.read(read_size)
            chunks.append(buf)
            newline_count += buf.count(b"\n")
            if file_size - pos >= 2 * 1024 * 1024:
                break
        data = b"".join(reversed(chunks))
    lines = data.decode("utf-8", errors="replace").splitlines()
    return "\n".join(lines[-tail_lines:])


@dataclass
class HeadlessJobSpec:
    """Specification for a Method 2A 300s-safe detached headless Colab job."""

    job_id: str
    command: Sequence[str]
    work_dir: str | Path
    drive_output_dir: str | Path
    gpu_sku: str = "A100_80GB"
    max_wall_minutes: float = 60.0
    stall_timeout_minutes: float = 15.0
    mcp_poll_interval_seconds: float = 20
    mcp_call_budget_seconds: float = 240
    auto_unassign: bool = True
    outer_delete_runtime: bool = True
    flush_sleep_seconds: float = 5.0
    use_drive_api_commit: bool = False
    repo_url: str = "https://github.com/CHEN-CR-JS/StrataQ.git"
    drive_folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID

    def __post_init__(self) -> None:
        self.validate()
        self.command = list(_validate_command(self.command))
        self.work_dir = Path(self.work_dir)
        self.drive_output_dir = Path(self.drive_output_dir)

    def validate(self) -> None:
        """Strictly validate job spec fields, enforcing ``0 < mcp_call_budget_seconds < 300``."""
        if (
            not isinstance(self.job_id, str)
            or not _JOB_ID_RE.match(self.job_id)
            or ".." in self.job_id
        ):
            raise ValueError(
                f"Invalid job_id {self.job_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$ "
                "without '..'"
            )
        self.command = list(_validate_command(self.command))
        _validate_path_arg(self.work_dir, "work_dir")
        _validate_path_arg(self.drive_output_dir, "drive_output_dir")
        if not isinstance(self.gpu_sku, str) or not _GPU_SKU_RE.match(self.gpu_sku):
            raise ValueError(f"Invalid gpu_sku {self.gpu_sku!r}")
        _require_finite_float(
            self.max_wall_minutes,
            "max_wall_minutes",
            strictly_positive=True,
        )
        _require_finite_float(
            self.stall_timeout_minutes,
            "stall_timeout_minutes",
            strictly_positive=True,
        )
        _require_finite_float(
            self.mcp_poll_interval_seconds,
            "mcp_poll_interval_seconds",
            strictly_positive=True,
        )
        budget = _require_finite_float(
            self.mcp_call_budget_seconds,
            "mcp_call_budget_seconds",
            strictly_positive=True,
        )
        if budget >= float(MCP_EXECUTE_CODE_TIMEOUT_SECONDS):
            raise ValueError(
                f"mcp_call_budget_seconds ({budget}) must be strictly less than "
                f"MCP_EXECUTE_CODE_TIMEOUT_SECONDS ({MCP_EXECUTE_CODE_TIMEOUT_SECONDS})"
            )
        _require_finite_float(
            self.flush_sleep_seconds,
            "flush_sleep_seconds",
            non_negative=True,
        )
        if not isinstance(self.auto_unassign, bool):
            raise ValueError("auto_unassign must be bool")
        if not isinstance(self.outer_delete_runtime, bool):
            raise ValueError("outer_delete_runtime must be bool")
        if not isinstance(self.use_drive_api_commit, bool):
            raise ValueError("use_drive_api_commit must be bool")
        if not isinstance(self.repo_url, str) or self.repo_url.strip() == "":
            raise ValueError("repo_url must be a non-empty string")
        if not isinstance(self.drive_folder_id, str) or self.drive_folder_id.strip() == "":
            raise ValueError("drive_folder_id must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        cmd = list(_validate_command(self.command))
        return {
            "job_id": self.job_id,
            "command": cmd,
            "work_dir": str(self.work_dir),
            "drive_output_dir": str(self.drive_output_dir),
            "gpu_sku": self.gpu_sku,
            "max_wall_minutes": float(self.max_wall_minutes),
            "stall_timeout_minutes": float(self.stall_timeout_minutes),
            "mcp_poll_interval_seconds": float(self.mcp_poll_interval_seconds),
            "mcp_call_budget_seconds": float(self.mcp_call_budget_seconds),
            "auto_unassign": self.auto_unassign,
            "outer_delete_runtime": self.outer_delete_runtime,
            "flush_sleep_seconds": float(self.flush_sleep_seconds),
            "use_drive_api_commit": self.use_drive_api_commit,
            "repo_url": self.repo_url,
            "drive_folder_id": self.drive_folder_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HeadlessJobSpec:
        if not isinstance(data, Mapping):
            raise ValueError("HeadlessJobSpec data must be a mapping")
        return cls(
            job_id=data["job_id"],
            command=data["command"],
            work_dir=data["work_dir"],
            drive_output_dir=data["drive_output_dir"],
            gpu_sku=data.get("gpu_sku", "A100_80GB"),
            max_wall_minutes=data.get("max_wall_minutes", 60.0),
            stall_timeout_minutes=data.get("stall_timeout_minutes", 15.0),
            mcp_poll_interval_seconds=data.get("mcp_poll_interval_seconds", 20),
            mcp_call_budget_seconds=data.get("mcp_call_budget_seconds", 240),
            auto_unassign=data.get("auto_unassign", True),
            outer_delete_runtime=data.get("outer_delete_runtime", True),
            flush_sleep_seconds=data.get("flush_sleep_seconds", 5.0),
            use_drive_api_commit=data.get("use_drive_api_commit", False),
            repo_url=data.get("repo_url", "https://github.com/CHEN-CR-JS/StrataQ.git"),
            drive_folder_id=data.get("drive_folder_id", DEFAULT_DRIVE_PROJECT_FOLDER_ID),
        )


@dataclass(frozen=True)
class AsyncJobHandle:
    """Handle returned immediately by :func:`launch_async_job`."""

    job_id: str
    pid: int
    job_dir: Path
    work_dir: Path
    drive_output_dir: Path
    pid_path: Path
    status_path: Path
    events_path: Path
    stdout_path: Path
    started_at: float
    command: tuple[str, ...] = ()
    launch_token: str = ""
    runtime_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "pid": self.pid,
            "job_dir": str(self.job_dir),
            "work_dir": str(self.work_dir),
            "drive_output_dir": str(self.drive_output_dir),
            "pid_path": str(self.pid_path),
            "status_path": str(self.status_path),
            "events_path": str(self.events_path),
            "stdout_path": str(self.stdout_path),
            "started_at": self.started_at,
            "command": list(self.command),
            "launch_token": self.launch_token,
            "runtime_id": self.runtime_id,
        }


@dataclass(frozen=True)
class AsyncJobStatus:
    """Non-blocking snapshot of a detached async job's state."""

    job_id: str
    state: str
    running: bool
    stalled: bool
    returncode: int | None
    elapsed_seconds: float
    log_tail: str
    pid: int | None = None
    job_dir: Path | str | None = None
    done: bool = False
    error: str | None = None
    status_data: dict[str, Any] | None = None

    @property
    def status(self) -> str:
        return self.state

    @property
    def is_running(self) -> bool:
        return self.running

    @property
    def alive(self) -> bool:
        return self.running

    @property
    def pid_alive(self) -> bool:
        return self.running

    @property
    def is_terminal(self) -> bool:
        return self.done or (not self.running and self.state in TERMINAL_JOB_STATES)

    @property
    def ok(self) -> bool:
        return (
            self.state in SUCCESS_JOB_STATES
            and not self.stalled
            and not self.running
            and self.returncode in (None, 0)
            and not self.error
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "state": self.state,
            "status": self.state,
            "ok": self.ok,
            "running": self.running,
            "is_terminal": self.is_terminal,
            "done": self.done,
            "stalled": self.stalled,
            "returncode": self.returncode,
            "elapsed_seconds": self.elapsed_seconds,
            "log_tail": self.log_tail,
            "pid": self.pid,
            "job_dir": str(self.job_dir) if self.job_dir is not None else None,
            "error": self.error,
        }


@dataclass(frozen=True)
class OuterRunResult:
    """Outcome of outer caller-side lifecycle orchestration (:func:`run_with_outer_teardown`)."""

    job_id: str
    runtime_id: str | None
    state: str
    ok: bool
    returncode: int | None
    runtime_deleted: bool
    elapsed_seconds: float
    poll_count: int
    stalled: bool = False
    final_status: AsyncJobStatus | None = None
    handle: Any = None
    error: str | None = None
    teardown_error: str | None = None

    @property
    def status(self) -> str:
        return self.state

    def to_dict(self) -> dict[str, Any]:
        final_dict: Any = None
        if self.final_status is not None:
            if hasattr(self.final_status, "to_dict"):
                final_dict = self.final_status.to_dict()
            elif isinstance(self.final_status, Mapping):
                final_dict = dict(self.final_status)
            else:
                final_dict = repr(self.final_status)
        return {
            "job_id": self.job_id,
            "runtime_id": self.runtime_id,
            "state": self.state,
            "status": self.state,
            "ok": self.ok,
            "returncode": self.returncode,
            "runtime_deleted": self.runtime_deleted,
            "elapsed_seconds": self.elapsed_seconds,
            "poll_count": self.poll_count,
            "stalled": self.stalled,
            "final_status": final_dict,
            "error": self.error,
            "teardown_error": self.teardown_error,
        }


def launch_async_job(spec: HeadlessJobSpec) -> AsyncJobHandle:
    """Launch a detached background job wrapped in the inner quota-safe controller.

    Returns immediately (typically <50ms, well below Colab MCP ``execute_code``'s 300s limit)
    with paths to ``pid``, ``status.json``, ``events.jsonl``, and ``stdout.log``.
    """
    if not isinstance(spec, HeadlessJobSpec):
        raise ValueError(f"spec must be HeadlessJobSpec, got {type(spec).__name__}")
    spec.validate()
    cmd = list(_validate_command(spec.command))

    job_dir = Path(spec.work_dir) / spec.job_id
    drive_out_dir = Path(spec.drive_output_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    drive_out_dir.mkdir(parents=True, exist_ok=True)

    pid_path = job_dir / "pid"
    status_path = job_dir / "status.json"
    events_path = job_dir / "events.jsonl"
    stdout_path = job_dir / "stdout.log"
    spec_path = job_dir / "job_spec.json"

    launch_token = uuid.uuid4().hex
    started_at = time.time()

    # Race-free initialization strictly BEFORE Popen so parent never overwrites worker's status.
    stdout_path.write_bytes(b"")
    spec_payload = spec.to_dict()
    spec_payload["job_dir"] = str(job_dir)
    spec_payload["launch_token"] = launch_token
    spec_payload["started_at"] = started_at
    _atomic_write_json(spec_path, spec_payload)

    initial_status: dict[str, Any] = {
        "job_id": spec.job_id,
        "state": "launching",
        "status": "launching",
        "ok": False,
        "pid": None,
        "launch_token": launch_token,
        "started_at": started_at,
        "stall_timeout_minutes": float(spec.stall_timeout_minutes),
        "max_wall_minutes": float(spec.max_wall_minutes),
        "command": cmd,
    }
    _atomic_write_json(status_path, initial_status)
    _append_event(
        events_path,
        {
            "ts": _utc_now_iso(),
            "event": "launch_requested",
            "job_id": spec.job_id,
            "launch_token": launch_token,
        },
    )

    src_root = str(Path(__file__).resolve().parents[2])
    worker_env = os.environ.copy()
    existing_pypath = worker_env.get("PYTHONPATH", "")
    worker_env["PYTHONPATH"] = (
        f"{src_root}{os.pathsep}{existing_pypath}" if existing_pypath else src_root
    )
    worker_env["PYTHONUNBUFFERED"] = "1"

    worker_cmd = [
        sys.executable,
        "-m",
        "strataq.colab.headless_runner",
        "--_worker-spec",
        str(spec_path),
    ]
    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    proc = subprocess.Popen(
        worker_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=(os.name != "nt"),
        creationflags=creationflags,
        close_fds=True,
        env=worker_env,
    )

    _prune_active_workers()
    _ACTIVE_WORKERS[proc.pid] = proc
    _atomic_write_bytes(pid_path, f"{proc.pid}\n".encode())

    return AsyncJobHandle(
        job_id=spec.job_id,
        pid=proc.pid,
        job_dir=job_dir,
        work_dir=Path(spec.work_dir),
        drive_output_dir=drive_out_dir,
        pid_path=pid_path,
        status_path=status_path,
        events_path=events_path,
        stdout_path=stdout_path,
        started_at=started_at,
        command=tuple(cmd),
        launch_token=launch_token,
    )


def _run_detached_worker(spec_path: Path) -> int:
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    spec = HeadlessJobSpec.from_dict(raw)
    job_dir = Path(raw["job_dir"])
    drive_out_dir = Path(spec.drive_output_dir)
    launch_token = str(raw.get("launch_token", ""))
    started_at = float(raw.get("started_at", time.time()))

    status_path = job_dir / "status.json"
    events_path = job_dir / "events.jsonl"
    stdout_path = job_dir / "stdout.log"

    my_pid = os.getpid()
    pid_start_ticks = _read_proc_start_ticks(my_pid)

    _append_event(
        events_path,
        {
            "ts": _utc_now_iso(),
            "event": "worker_started",
            "job_id": spec.job_id,
            "pid": my_pid,
            "launch_token": launch_token,
        },
    )
    _atomic_write_json(
        status_path,
        {
            "job_id": spec.job_id,
            "state": "running",
            "status": "running",
            "ok": False,
            "pid": my_pid,
            "pid_start_ticks": pid_start_ticks,
            "started_at": started_at,
            "stall_timeout_minutes": float(spec.stall_timeout_minutes),
            "max_wall_minutes": float(spec.max_wall_minutes),
            "command": list(spec.command),
            "launch_token": launch_token,
        },
    )

    same_dir = job_dir.resolve() == drive_out_dir.resolve()
    mirror_path = None if same_dir else stdout_path

    try:
        cfg = ColabRunConfig(
            command=spec.command,
            drive_output_dir=drive_out_dir,
            max_wall_minutes=spec.max_wall_minutes,
            stall_timeout_minutes=spec.stall_timeout_minutes,
            auto_unassign=spec.auto_unassign,
            flush_sleep_seconds=spec.flush_sleep_seconds,
            use_drive_api_commit=spec.use_drive_api_commit,
            drive_folder_id=spec.drive_folder_id,
            mirror_stdout_path=mirror_path,
        )
        result = run_quota_safe_job(cfg, runtime_hooks=None)
    except BaseException as exc:
        elapsed = max(0.0, time.time() - started_at)
        err_state = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        err_msg = f"{type(exc).__name__}: {exc}"
        _append_event(
            events_path,
            {
                "ts": _utc_now_iso(),
                "event": "worker_crashed",
                "job_id": spec.job_id,
                "pid": my_pid,
                "state": err_state,
                "error": err_msg,
            },
        )
        _atomic_write_json(
            status_path,
            {
                "job_id": spec.job_id,
                "state": err_state,
                "status": err_state,
                "ok": False,
                "returncode": 1,
                "pid": my_pid,
                "pid_start_ticks": pid_start_ticks,
                "started_at": started_at,
                "finished_at": time.time(),
                "elapsed_seconds": round(elapsed, 6),
                "timed_out": False,
                "stalled": False,
                "killed_by_watchdog": False,
                "stall_timeout_minutes": float(spec.stall_timeout_minutes),
                "max_wall_minutes": float(spec.max_wall_minutes),
                "error": err_msg,
                "launch_token": launch_token,
            },
        )
        return 0

    _append_event(
        events_path,
        {
            "ts": _utc_now_iso(),
            "event": "worker_finished",
            "job_id": spec.job_id,
            "pid": my_pid,
            "status": result.status,
            "returncode": result.returncode,
            "elapsed_seconds": round(result.elapsed_seconds, 6),
        },
    )
    terminal_payload: dict[str, Any] = {
        "job_id": spec.job_id,
        "state": result.status,
        "status": result.status,
        "ok": result.ok,
        "returncode": result.returncode,
        "pid": my_pid,
        "pid_start_ticks": pid_start_ticks,
        "started_at": started_at,
        "finished_at": time.time(),
        "elapsed_seconds": round(result.elapsed_seconds, 6),
        "timed_out": result.timed_out,
        "stalled": result.stalled,
        "killed_by_watchdog": result.killed_by_watchdog,
        "termination_reason": result.termination_reason,
        "flushed": result.flushed,
        "unassigned": result.unassigned,
        "stall_timeout_minutes": float(spec.stall_timeout_minutes),
        "max_wall_minutes": float(spec.max_wall_minutes),
        "error": result.error,
        "launch_token": launch_token,
    }
    _atomic_write_json(status_path, terminal_payload)
    if same_dir:
        _write_sha256_manifest(drive_out_dir, drive_out_dir / "DONE.sha256")
    return 0


def poll_async_job(
    handle_or_dir: AsyncJobHandle | str | Path,
    tail_lines: int = 40,
) -> AsyncJobStatus:
    """Inspect a detached async job without blocking (safe for Colab MCP 300s timeout)."""
    if isinstance(tail_lines, bool) or not isinstance(tail_lines, int) or tail_lines < 0:
        raise ValueError(f"tail_lines must be a non-negative int, got {tail_lines!r}")

    handle_pid: int | None = None
    handle_job_id: str | None = None
    handle_started_at: float | None = None

    if isinstance(handle_or_dir, AsyncJobHandle):
        job_dir = Path(handle_or_dir.job_dir)
        pid_path = Path(handle_or_dir.pid_path)
        status_path = Path(handle_or_dir.status_path)
        stdout_path = Path(handle_or_dir.stdout_path)
        handle_pid = handle_or_dir.pid
        handle_job_id = handle_or_dir.job_id
        handle_started_at = handle_or_dir.started_at
    elif isinstance(handle_or_dir, (str, Path)):
        job_dir = _validate_path_arg(handle_or_dir, "handle_or_dir")
        pid_path = job_dir / "pid"
        status_path = job_dir / "status.json"
        stdout_path = job_dir / "stdout.log"
    else:
        raise ValueError(
            f"handle_or_dir must be AsyncJobHandle, str, or Path, got {type(handle_or_dir).__name__}"
        )

    if not job_dir.is_dir():
        raise FileNotFoundError(f"Async job directory not found: {job_dir}")

    status_data: dict[str, Any] = {}
    if status_path.is_file():
        try:
            parsed = json.loads(_read_text_with_win_retry(status_path))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupt status.json in {job_dir}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Corrupt status.json in {job_dir}: expected JSON object")
        status_data = parsed

    pid: int | None = None
    if pid_path.is_file():
        raw_pid = _read_text_with_win_retry(pid_path, errors="replace").strip()
        if not _PID_RE.match(raw_pid):
            raise ValueError(f"Invalid PID in '{pid_path}': {raw_pid!r}")
        pid = int(raw_pid)
    else:
        spid = status_data.get("pid")
        if isinstance(spid, int) and not isinstance(spid, bool) and spid > 0:
            pid = spid
        elif handle_pid is not None:
            pid = handle_pid

    expected_ticks = status_data.get("pid_start_ticks")
    if not isinstance(expected_ticks, int) or isinstance(expected_ticks, bool):
        expected_ticks = None

    alive = _is_pid_alive(pid, expected_start_ticks=expected_ticks)

    job_id = str(status_data.get("job_id") or handle_job_id or job_dir.name)
    raw_state_val = status_data.get("state") or status_data.get("status")
    raw_state = str(raw_state_val).strip().lower() if isinstance(raw_state_val, str) else ""

    raw_rc = status_data.get("returncode")
    returncode: int | None = (
        raw_rc if isinstance(raw_rc, int) and not isinstance(raw_rc, bool) else None
    )

    started_at_val = status_data.get("started_at")
    if (
        isinstance(started_at_val, (int, float))
        and not isinstance(started_at_val, bool)
        and math.isfinite(float(started_at_val))
    ):
        started_at = float(started_at_val)
    elif handle_started_at is not None:
        started_at = handle_started_at
    else:
        started_at = job_dir.stat().st_mtime

    stored_elapsed = status_data.get("elapsed_seconds")
    now_wall = time.time()
    error_val = status_data.get("error")
    error_msg: str | None = str(error_val) if error_val is not None else None

    stalled = False
    if raw_state in TERMINAL_JOB_STATES:
        state = raw_state
        running = alive
        done = not alive
        stalled = bool(status_data.get("stalled")) or raw_state in {"stalled", "stall_timeout"}
        if (
            isinstance(stored_elapsed, (int, float))
            and not isinstance(stored_elapsed, bool)
            and math.isfinite(float(stored_elapsed))
        ):
            elapsed_seconds = max(0.0, float(stored_elapsed))
        else:
            elapsed_seconds = max(0.0, now_wall - started_at)
    elif alive:
        state = raw_state or "running"
        running = True
        done = False
        elapsed_seconds = max(0.0, now_wall - started_at)
        stall_min = status_data.get("stall_timeout_minutes")
        if stall_min is None:
            spec_file = job_dir / "job_spec.json"
            if spec_file.is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    spec_obj = json.loads(spec_file.read_text(encoding="utf-8"))
                    if isinstance(spec_obj, dict):
                        stall_min = spec_obj.get("stall_timeout_minutes")
        if (
            isinstance(stall_min, (int, float))
            and not isinstance(stall_min, bool)
            and math.isfinite(float(stall_min))
            and float(stall_min) > 0.0
        ):
            stall_limit_s = float(stall_min) * 60.0
            if stdout_path.is_file():
                last_activity = stdout_path.stat().st_mtime
            elif status_path.is_file():
                last_activity = status_path.stat().st_mtime
            else:
                last_activity = started_at
            if (now_wall - last_activity) >= stall_limit_s:
                stalled = True
    else:
        state = "failed"
        running = False
        done = True
        elapsed_seconds = max(0.0, now_wall - started_at)
        if error_msg is None:
            error_msg = "Worker process terminated unexpectedly before writing terminal status"

    log_tail = _read_log_tail(stdout_path, tail_lines)

    return AsyncJobStatus(
        job_id=job_id,
        state=state,
        running=running,
        stalled=stalled,
        returncode=returncode,
        elapsed_seconds=elapsed_seconds,
        log_tail=log_tail,
        pid=pid,
        job_dir=job_dir,
        done=done,
        error=error_msg,
        status_data=dict(status_data) if status_data else None,
    )


def _invoke_adaptive(fn: Callable[..., Any], *args: Any) -> Any:
    """Invoke a callback matching its positional arity (gracefully handles 0..N args)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args)

    positional: list[inspect.Parameter] = []
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional.append(param)

    if has_varargs:
        return fn(*args)
    count = min(len(positional), len(args))
    if count == 0:
        return fn()
    # When invoked with (runtime_id, payload) and the callable requires only 1 positional
    # argument (e.g. poll_async_job(handle_or_dir, tail_lines=40) or launch_async_job(spec)),
    # pass payload directly if the parameter name hints handle/spec/job/dir/path.
    if len(args) == 2:
        required_positional = [
            p for p in positional if p.default is inspect.Parameter.empty
        ]
        if len(required_positional) == 1:
            req_name = required_positional[0].name.lower()
            if any(tok in req_name for tok in ("handle", "spec", "job", "dir", "path")):
                return fn(args[1])
    if count == len(args):
        return fn(*args)
    if count == 1 and len(args) == 2:
        pname = positional[0].name.lower()
        if any(tok in pname for tok in ("handle", "spec", "job", "dir", "path")):
            return fn(args[1])
        return fn(args[0])
    return fn(*args[:count])


def _extract_runtime_id(created: Any) -> str:
    if isinstance(created, str) and created.strip():
        return created.strip()
    if isinstance(created, Mapping):
        for key in ("runtime_id", "id", "name"):
            val = created.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    for attr in ("runtime_id", "id", "name"):
        val = getattr(created, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise ValueError(f"create_runtime_fn returned invalid runtime identifier: {created!r}")


def _extract_status_fields(
    status: Any,
) -> tuple[str, bool | None, bool, bool, int | None, str | None, float, bool | None]:
    def _get(key: str, default: Any = None) -> Any:
        if isinstance(status, Mapping):
            return status.get(key, default)
        return getattr(status, key, default)

    raw_state = _get("state", None)
    if raw_state is None:
        raw_state = _get("status", "")
    state = str(raw_state).strip().lower() if raw_state is not None else ""

    raw_running = _get("running", None)
    if raw_running is None:
        raw_running = _get("is_running", None)
    running: bool | None = bool(raw_running) if raw_running is not None else None

    done = bool(_get("done", False))
    stalled = bool(_get("stalled", False)) or state in {"stalled", "stall_timeout"}

    raw_rc = _get("returncode", None)
    rc: int | None = raw_rc if isinstance(raw_rc, int) and not isinstance(raw_rc, bool) else None

    raw_err = _get("error", None)
    err = str(raw_err) if raw_err is not None else None

    raw_elapsed = _get("elapsed_seconds", 0.0)
    elapsed = (
        float(raw_elapsed)
        if isinstance(raw_elapsed, (int, float))
        and not isinstance(raw_elapsed, bool)
        and math.isfinite(float(raw_elapsed))
        else 0.0
    )

    raw_ok_val = _get("ok", None)
    raw_ok: bool | None = raw_ok_val if isinstance(raw_ok_val, bool) else None

    return state, running, done, stalled, rc, err, elapsed, raw_ok


def run_with_outer_teardown(
    spec: HeadlessJobSpec,
    create_runtime_fn: Callable[..., Any],
    launch_fn: Callable[..., Any],
    poll_fn: Callable[..., Any],
    delete_runtime_fn: Callable[..., Any],
    sleep_fn: Callable[[float], Any] | None = None,
    *,
    max_polls: int | None = None,
) -> OuterRunResult:
    """Run outer caller-side Colab lifecycle guaranteeing ``delete_runtime_fn`` in ``finally:``.

    Provides Layer 2 GPU quota-leak protection on top of the inner controller's
    ``runtime.unassign()``: whether the job succeeds, fails, stalls, hits wall-clock timeout,
    or is interrupted via ``KeyboardInterrupt`` / ``SystemExit``, ``delete_runtime_fn`` is
    unconditionally invoked once a runtime has been created (when ``spec.outer_delete_runtime``
    is True).
    """
    if not isinstance(spec, HeadlessJobSpec):
        raise ValueError(f"spec must be HeadlessJobSpec, got {type(spec).__name__}")
    spec.validate()
    for name, fn in (
        ("create_runtime_fn", create_runtime_fn),
        ("launch_fn", launch_fn),
        ("poll_fn", poll_fn),
        ("delete_runtime_fn", delete_runtime_fn),
    ):
        if not callable(fn):
            raise ValueError(f"{name} must be callable")
    if sleep_fn is not None and not callable(sleep_fn):
        raise ValueError("sleep_fn must be callable or None")
    if max_polls is not None and (
        isinstance(max_polls, bool) or not isinstance(max_polls, int) or max_polls <= 0
    ):
        raise ValueError(f"max_polls must be a positive int, got {max_polls!r}")

    active_sleep = sleep_fn if sleep_fn is not None else time.sleep
    wall_limit_s = float(spec.max_wall_minutes) * 60.0
    if max_polls is not None:
        effective_max_polls = max_polls
    else:
        poll_interval = float(spec.mcp_poll_interval_seconds)
        if math.isfinite(wall_limit_s) and poll_interval > 0.0:
            ratio = wall_limit_s / poll_interval
            if math.isfinite(ratio) and ratio < float(_MAX_AUTO_POLLS - 5):
                effective_max_polls = max(10, math.ceil(ratio) + 5)
            else:
                effective_max_polls = _MAX_AUTO_POLLS
        else:
            effective_max_polls = _MAX_AUTO_POLLS

    runtime_id: str | None = None
    runtime_deleted = False
    teardown_error: str | None = None
    handle: Any = None
    final_status: Any = None
    poll_count = 0
    outcome_state = "failed"
    outcome_stalled = False
    outcome_rc: int | None = None
    outcome_error: str | None = None
    outcome_raw_ok: bool | None = None

    t0 = time.monotonic()

    try:
        runtime_id = _extract_runtime_id(_invoke_adaptive(create_runtime_fn, spec))
        handle = _invoke_adaptive(launch_fn, runtime_id, spec)

        while poll_count < effective_max_polls:
            poll_count += 1
            status = _invoke_adaptive(poll_fn, runtime_id, handle)
            final_status = status

            (
                st_state,
                st_running,
                st_done,
                st_stalled,
                st_rc,
                st_err,
                st_elapsed,
                st_raw_ok,
            ) = _extract_status_fields(status)
            outcome_rc = st_rc
            outcome_error = st_err
            outcome_raw_ok = st_raw_ok

            if st_stalled:
                outcome_state = "stalled"
                outcome_stalled = True
                if outcome_error is None:
                    outcome_error = "Job stalled during outer polling"
                break

            if st_done or st_running is False or (
                st_running is not True and st_state in TERMINAL_JOB_STATES
            ):
                if st_state:
                    outcome_state = st_state
                elif st_rc == 0:
                    outcome_state = "completed"
                else:
                    outcome_state = "failed"
                break

            outer_elapsed = time.monotonic() - t0
            if outer_elapsed >= wall_limit_s or st_elapsed >= wall_limit_s:
                outcome_state = "wall_timeout"
                if outcome_error is None:
                    outcome_error = (
                        f"Outer wall-clock timeout exceeded ({spec.max_wall_minutes} min)"
                    )
                break

            if poll_count >= effective_max_polls:
                outcome_state = "wall_timeout"
                if outcome_error is None:
                    outcome_error = f"Exceeded maximum poll iterations ({effective_max_polls})"
                break

            active_sleep(float(spec.mcp_poll_interval_seconds))
    finally:
        if runtime_id is not None and spec.outer_delete_runtime:
            try:
                _invoke_adaptive(delete_runtime_fn, runtime_id)
                runtime_deleted = True
            except Exception as exc:
                teardown_error = f"{type(exc).__name__}: {exc}"
                runtime_deleted = False

    elapsed_seconds = max(0.0, time.monotonic() - t0)
    final_ok = (
        outcome_state in SUCCESS_JOB_STATES
        and not outcome_stalled
        and outcome_rc in (None, 0)
        and not outcome_error
        and outcome_raw_ok is not False
        and teardown_error is None
    )

    return OuterRunResult(
        job_id=spec.job_id,
        runtime_id=runtime_id,
        state=outcome_state,
        ok=final_ok,
        returncode=outcome_rc,
        runtime_deleted=runtime_deleted,
        elapsed_seconds=elapsed_seconds,
        poll_count=poll_count,
        stalled=outcome_stalled,
        final_status=final_status if isinstance(final_status, AsyncJobStatus) else None,
        handle=handle,
        error=outcome_error,
        teardown_error=teardown_error,
    )


def render_mcp_launch_snippet(spec: HeadlessJobSpec) -> str:
    """Render an ``ast.parse``-valid Python snippet for Colab MCP ``execute_code`` (<5s)."""
    if not isinstance(spec, HeadlessJobSpec):
        raise ValueError(f"spec must be HeadlessJobSpec, got {type(spec).__name__}")
    spec.validate()
    cmd = list(_validate_command(spec.command))

    lines = [
        "import json",
        "from strataq.colab.headless_runner import HeadlessJobSpec, launch_async_job",
        "",
        "spec = HeadlessJobSpec(",
        f"    job_id={spec.job_id!r},",
        f"    command={cmd!r},",
        f"    work_dir={_to_remote_posix_path(spec.work_dir)!r},",
        f"    drive_output_dir={_to_remote_posix_path(spec.drive_output_dir)!r},",
        f"    gpu_sku={spec.gpu_sku!r},",
        f"    max_wall_minutes={float(spec.max_wall_minutes)!r},",
        f"    stall_timeout_minutes={float(spec.stall_timeout_minutes)!r},",
        f"    mcp_poll_interval_seconds={float(spec.mcp_poll_interval_seconds)!r},",
        f"    mcp_call_budget_seconds={float(spec.mcp_call_budget_seconds)!r},",
        f"    auto_unassign={spec.auto_unassign!r},",
        f"    outer_delete_runtime={spec.outer_delete_runtime!r},",
        f"    flush_sleep_seconds={float(spec.flush_sleep_seconds)!r},",
        f"    use_drive_api_commit={spec.use_drive_api_commit!r},",
        f"    repo_url={spec.repo_url!r},",
        f"    drive_folder_id={spec.drive_folder_id!r},",
        ")",
        "handle = launch_async_job(spec)",
        "print(json.dumps(handle.to_dict(), indent=2, sort_keys=True))",
        "",
    ]
    return "\n".join(lines)


def render_mcp_poll_snippet(job_dir: str | PurePath, *, tail_lines: int = 40) -> str:
    """Render an ``ast.parse``-valid non-blocking Python poll snippet for Colab MCP."""
    validated_dir = _validate_path_arg(job_dir, "job_dir")
    if isinstance(tail_lines, bool) or not isinstance(tail_lines, int) or tail_lines < 0:
        raise ValueError(f"tail_lines must be a non-negative int, got {tail_lines!r}")

    posix_job_dir = _to_remote_posix_path(validated_dir)
    lines = [
        "import json",
        "from pathlib import Path",
        "from strataq.colab.headless_runner import poll_async_job",
        "",
        f"status = poll_async_job(Path({posix_job_dir!r}), tail_lines={tail_lines!r})",
        "print(json.dumps(status.to_dict(), indent=2, sort_keys=True))",
        "",
    ]
    return "\n".join(lines)


def render_cli_commands(spec: HeadlessJobSpec) -> dict[str, list[str]]:
    """Generate exact ``google-colab-cli``, Colab Terminal ``agy``, and teardown commands."""
    if not isinstance(spec, HeadlessJobSpec):
        raise ValueError(f"spec must be HeadlessJobSpec, got {type(spec).__name__}")
    spec.validate()
    cmd = list(_validate_command(spec.command))

    work_dir_str = _to_remote_posix_path(spec.work_dir)
    drive_output_dir_str = _to_remote_posix_path(spec.drive_output_dir)
    job_dir_str = _join_remote_posix_path(spec.work_dir, spec.job_id)
    return {
        "google_colab_cli_auth": [
            "google-colab-cli",
            "auth",
            "login",
            "--scope",
            "https://www.googleapis.com/auth/colaboratory",
        ],
        "google_colab_cli_create_runtime": [
            "google-colab-cli",
            "runtime",
            "create",
            "--accelerator",
            spec.gpu_sku,
            "--job-id",
            spec.job_id,
        ],
        "google_colab_cli_launch": [
            "google-colab-cli",
            "exec",
            "--job-id",
            spec.job_id,
            "--work-dir",
            work_dir_str,
            "--",
            "python3",
            "scripts/colab_headless_run.py",
            "launch",
            "--job-id",
            spec.job_id,
            "--work-dir",
            work_dir_str,
            "--drive-output-dir",
            drive_output_dir_str,
            "--gpu-sku",
            spec.gpu_sku,
            "--",
            *cmd,
        ],
        "google_colab_cli_poll": [
            "google-colab-cli",
            "exec",
            "--job-id",
            spec.job_id,
            "--",
            "python3",
            "scripts/colab_headless_run.py",
            "poll",
            "--job-dir",
            job_dir_str,
        ],
        "google_colab_cli_delete_runtime": [
            "google-colab-cli",
            "runtime",
            "delete",
            "--runtime-id",
            "<RUNTIME_ID>",
        ],
        "mcp_delete_runtime": [
            "python3",
            "scripts/colab_headless_run.py",
            "teardown",
            "--endpoint",
            COLAB_MCP_ENDPOINT,
            "--action",
            "delete_runtime",
            "--runtime-id",
            "<RUNTIME_ID>",
        ],
        "colab_terminal_agy": [
            "agy",
            "run",
            "--job-id",
            spec.job_id,
            "--",
            "python3",
            "scripts/colab_headless_run.py",
            "run-inner",
            "--job-id",
            spec.job_id,
            "--work-dir",
            work_dir_str,
            "--drive-output-dir",
            drive_output_dir_str,
            "--gpu-sku",
            spec.gpu_sku,
            "--",
            *cmd,
        ],
    }


def _find_server_url_values(obj: Any) -> tuple[list[Any], list[Any]]:
    """Recursively collect values for ``serverUrl`` and mistakenly-used ``url`` keys."""
    server_urls: list[Any] = []
    alias_urls: list[Any] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k == "serverUrl":
                server_urls.append(v)
            elif k == "url":
                alias_urls.append(v)
            sub_s, sub_a = _find_server_url_values(v)
            server_urls.extend(sub_s)
            alias_urls.extend(sub_a)
    elif isinstance(obj, list):
        for item in obj:
            sub_s, sub_a = _find_server_url_values(item)
            server_urls.extend(sub_s)
            alias_urls.extend(sub_a)
    return server_urls, alias_urls


def _validate_doc_tokens(
    text: str,
    rel_path: str,
    *,
    require_agy: bool,
) -> list[str]:
    errs: list[str] = []
    low = text.lower()
    if COLAB_MCP_ENDPOINT not in text:
        errs.append(f"{rel_path}: missing Colab MCP endpoint '{COLAB_MCP_ENDPOINT}'")
    if "serverUrl" not in text:
        errs.append(f"{rel_path}: missing case-sensitive 'serverUrl' MCP schema key")
    if "google-colab-cli" not in low:
        errs.append(f"{rel_path}: missing 'google-colab-cli' reference")
    if "colaboratory.googleapis.com" not in low:
        errs.append(f"{rel_path}: missing GCP API 'colaboratory.googleapis.com'")
    if _STANDALONE_COLAB_SCOPE_RE.search(text) is None:
        errs.append(f"{rel_path}: missing standalone 'colaboratory' OAuth scope mention")
    if "300" not in text:
        errs.append(f"{rel_path}: missing 300s MCP execute_code timeout guidance")
    if "create_runtime" not in low:
        errs.append(f"{rel_path}: missing 'create_runtime' lifecycle step")
    if "delete_runtime" not in low:
        errs.append(f"{rel_path}: missing 'delete_runtime' outer teardown step")
    if "unassign" not in low:
        errs.append(f"{rel_path}: missing inner runtime 'unassign' teardown step")
    if DEFAULT_DRIVE_PROJECT_FOLDER_ID not in text:
        errs.append(
            f"{rel_path}: missing project Drive folder ID '{DEFAULT_DRIVE_PROJECT_FOLDER_ID}'"
        )
    if DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID not in text:
        errs.append(
            f"{rel_path}: missing Colab Notebooks folder ID "
            f"'{DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID}'"
        )
    if require_agy and _AGY_WORD_RE.search(text) is None:
        errs.append(f"{rel_path}: missing Colab Terminal 'agy' secondary path reference")
    if not any(marker in low for marker in _LOCAL_ZERO_BLOAT_MARKERS):
        errs.append(f"{rel_path}: missing Method 2A local lightweight/zero-bloat constraint")
    return errs


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        out[key] = val
    return out


def _fallback_const_truthiness(expr: ast.expr) -> bool | None:
    if isinstance(expr, ast.Constant):
        return bool(expr.value)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        inner = _fallback_const_truthiness(expr.operand)
        return (not inner) if inner is not None else None
    if isinstance(expr, ast.BoolOp):
        vals = [_fallback_const_truthiness(v) for v in expr.values]
        if isinstance(expr.op, ast.And):
            if any(v is False for v in vals):
                return False
            if all(v is True for v in vals):
                return True
        elif isinstance(expr.op, ast.Or):
            if any(v is True for v in vals):
                return True
            if all(v is False for v in vals):
                return False
    return None


def _fallback_iter_active(stmts: list[ast.stmt]) -> list[ast.AST]:
    collected: list[ast.AST] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        collected.append(node)
        if isinstance(node, ast.If):
            _visit(node.test)
            truth = _fallback_const_truthiness(node.test)
            if truth is True:
                _visit_block(node.body)
            elif truth is False:
                _visit_block(node.orelse)
            else:
                _visit_block(node.body)
                _visit_block(node.orelse)
            return
        if isinstance(node, ast.While):
            _visit(node.test)
            if _fallback_const_truthiness(node.test) is False:
                _visit_block(node.orelse)
            else:
                _visit_block(node.body)
                _visit_block(node.orelse)
            return
        if isinstance(node, ast.Try):
            _visit_block(node.body)
            for h in node.handlers:
                _visit_block(h.body)
            _visit_block(node.orelse)
            _visit_block(node.finalbody)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child)

    def _visit_block(block: list[ast.stmt]) -> None:
        for stmt in block:
            _visit(stmt)
            if isinstance(stmt, (ast.Raise, ast.Return)):
                break

    _visit_block(stmts)
    return collected


def _fallback_validate_notebook(nb_path: Path) -> list[str]:
    """Self-contained AST notebook check used if notebook_builder is unavailable."""
    errs: list[str] = []
    try:
        data = json.loads(
            nb_path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return [f"{nb_path.name}: invalid JSON ({exc})"]

    if not isinstance(data, dict):
        return [f"{nb_path.name}: notebook root must be a JSON object"]
    if data.get("nbformat") != 4 or isinstance(data.get("nbformat"), bool):
        errs.append(f"{nb_path.name}: nbformat must be 4")
    cells = data.get("cells")
    if not isinstance(cells, list) or len(cells) == 0:
        errs.append(f"{nb_path.name}: cells must be a non-empty list")
        return errs

    found_flush = False
    found_unassign_in_finally = False
    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        code = "".join(src) if isinstance(src, list) else str(src)
        cell_filename = f"{nb_path.name}:cell[{idx}]"
        try:
            tree = ast.parse(code, filename=cell_filename)
            compile(tree, filename=cell_filename, mode="exec")
        except (SyntaxError, ValueError) as exc:
            errs.append(f"{nb_path.name}: cell {idx} syntax/compile error: {exc}")
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "os"
                and node.func.attr == "sync"
            ):
                errs.append(f"{nb_path.name}: cell {idx} must not call os.sync()")
        for node in _fallback_iter_active(tree.body):
            if isinstance(node, ast.Try):
                for fnode in _fallback_iter_active(node.finalbody):
                    if isinstance(fnode, ast.Call) and isinstance(fnode.func, ast.Attribute):
                        if fnode.func.attr == "flush_and_unmount":
                            found_flush = True
                        if fnode.func.attr == "unassign":
                            found_unassign_in_finally = True
    if not found_flush:
        errs.append(f"{nb_path.name}: missing flush_and_unmount() in finally block")
    if not found_unassign_in_finally:
        errs.append(f"{nb_path.name}: missing runtime.unassign() in finally block")
    return errs


def validate_handoff_kit(repo_root: str | Path) -> dict[str, Any]:
    """Audit all Method 2A Local Handoff Kit artifacts under ``repo_root``."""
    root = _validate_path_arg(repo_root, "repo_root").resolve()
    errors: list[str] = []
    missing: list[str] = []
    checks: dict[str, dict[str, Any]] = {}
    files: dict[str, str] = {}

    def _record(rel: str, exists: bool, file_errors: list[str], abs_path: Path) -> None:
        if not exists:
            missing.append(rel)
        else:
            files[rel] = str(abs_path)
        checks[rel] = {
            "ok": exists and len(file_errors) == 0,
            "exists": exists,
            "errors": list(file_errors),
        }
        errors.extend(file_errors)

    # Guard against forbidden filenames at repo root.
    for forbidden in ("AGENTS.md", "GEMINI.md"):
        if (root / forbidden).exists():
            errors.append(f"Forbidden file present at repo root: {forbidden}")

    # 1. docs/COLAB_AUTO_SETUP.md
    doc_rel = "docs/COLAB_AUTO_SETUP.md"
    doc_path = root / doc_rel
    if not doc_path.is_file():
        _record(doc_rel, False, [f"Missing required artifact: {doc_rel}"], doc_path)
    else:
        try:
            text = doc_path.read_text(encoding="utf-8")
        except OSError as exc:
            _record(doc_rel, True, [f"{doc_rel}: unreadable ({exc})"], doc_path)
        else:
            doc_errs = (
                [f"{doc_rel}: file is empty"]
                if text.strip() == ""
                else _validate_doc_tokens(text, doc_rel, require_agy=True)
            )
            _record(doc_rel, True, doc_errs, doc_path)

    # 2. .agents/skills/colab-autonomous-gpu/SKILL.md
    skill_rel = ".agents/skills/colab-autonomous-gpu/SKILL.md"
    skill_path = root / skill_rel
    if not skill_path.is_file():
        _record(skill_rel, False, [f"Missing required artifact: {skill_rel}"], skill_path)
    else:
        try:
            text = skill_path.read_text(encoding="utf-8")
        except OSError as exc:
            _record(skill_rel, True, [f"{skill_rel}: unreadable ({exc})"], skill_path)
        else:
            skill_errs = (
                [f"{skill_rel}: file is empty"]
                if text.strip() == ""
                else _validate_doc_tokens(text, skill_rel, require_agy=False)
            )
            _record(skill_rel, True, skill_errs, skill_path)

    # 3. configs/colab_mcp_config.example.json
    mcp_rel = "configs/colab_mcp_config.example.json"
    mcp_path = root / mcp_rel
    if not mcp_path.is_file():
        _record(mcp_rel, False, [f"Missing required artifact: {mcp_rel}"], mcp_path)
    else:
        mcp_errs: list[str] = []
        try:
            mcp_obj = json.loads(
                mcp_path.read_text(encoding="utf-8"),
                object_pairs_hook=_reject_duplicate_json_keys,
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            mcp_errs.append(f"{mcp_rel}: invalid JSON ({exc})")
        else:
            if not isinstance(mcp_obj, dict):
                mcp_errs.append(f"{mcp_rel}: root JSON value must be an object")
            elif len(mcp_obj) == 0:
                mcp_errs.append(
                    f"{mcp_rel}: empty JSON object; missing 'serverUrl': '{COLAB_MCP_ENDPOINT}'"
                )
            else:
                server_urls, alias_urls = _find_server_url_values(mcp_obj)
                if COLAB_MCP_ENDPOINT not in server_urls:
                    if alias_urls:
                        mcp_errs.append(
                            f"{mcp_rel}: found 'url' key ({alias_urls!r}) instead of required "
                            f"Antigravity key 'serverUrl': '{COLAB_MCP_ENDPOINT}'"
                        )
                    elif server_urls:
                        mcp_errs.append(
                            f"{mcp_rel}: 'serverUrl' mismatch ({server_urls!r}); expected "
                            f"'{COLAB_MCP_ENDPOINT}'"
                        )
                    else:
                        mcp_errs.append(
                            f"{mcp_rel}: missing required 'serverUrl': '{COLAB_MCP_ENDPOINT}'"
                        )
        _record(mcp_rel, True, mcp_errs, mcp_path)

    # 4. scripts/colab_headless_run.py
    script_rel = "scripts/colab_headless_run.py"
    script_path = root / script_rel
    if not script_path.is_file():
        _record(script_rel, False, [f"Missing required artifact: {script_rel}"], script_path)
    else:
        script_errs: list[str] = []
        try:
            script_src = script_path.read_text(encoding="utf-8")
        except OSError as exc:
            script_errs.append(f"{script_rel}: unreadable ({exc})")
        else:
            if script_src.strip() == "":
                script_errs.append(f"{script_rel}: file is empty")
            else:
                try:
                    ast.parse(script_src, filename=str(script_path))
                except SyntaxError as exc:
                    script_errs.append(f"{script_rel}: Python syntax error: {exc}")
                if not any(m in script_src for m in _HEADLESS_SCRIPT_MARKERS):
                    script_errs.append(
                        f"{script_rel}: must reference headless_runner / async job APIs"
                    )
        _record(script_rel, True, script_errs, script_path)

    # 5. All 4 notebooks
    validate_nb_fn: Callable[..., Any] | None = None
    with contextlib.suppress(ImportError):
        from strataq.colab.notebook_builder import validate_notebook as _vn

        validate_nb_fn = _vn

    for nb_name in REQUIRED_NOTEBOOK_NAMES:
        nb_rel = f"notebooks/{nb_name}"
        nb_path = root / nb_rel
        if not nb_path.is_file():
            _record(nb_rel, False, [f"Missing required notebook: {nb_rel}"], nb_path)
            continue
        if validate_nb_fn is not None:
            report = validate_nb_fn(nb_path, raise_on_error=False)
            nb_errs = list(report.errors)
        else:
            nb_errs = _fallback_validate_notebook(nb_path)
        _record(nb_rel, True, nb_errs, nb_path)

    is_valid = len(errors) == 0 and len(missing) == 0
    return {
        "valid": is_valid,
        "ok": is_valid,
        "repo_root": str(root),
        "errors": errors,
        "missing": missing,
        "checks": checks,
        "files": files,
    }


def _main_worker(argv: Sequence[str]) -> int:
    if len(argv) == 2 and argv[0] == "--_worker-spec":
        return _run_detached_worker(Path(argv[1]))
    sys.stderr.write("Usage: python -m strataq.colab.headless_runner --_worker-spec <path>\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(_main_worker(sys.argv[1:]))
