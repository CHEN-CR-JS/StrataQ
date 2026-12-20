"""Quota-safe single-cell Colab subprocess controller with watchdog, Drive flush & auto-unassign.

Pure Python 3.11+ standard-library implementation. Designed to isolate GPU/training workloads
in a child process group so that CUDA OOMs, C++ segfaults, non-zero exits, wall-clock overruns,
stdout stalls, KeyboardInterrupt, and SystemExit never leak Google Colab compute units.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import inspect
import json
import math
import os
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import Any, Final

from strataq.colab import DEFAULT_DRIVE_PROJECT_FOLDER_ID

__all__ = [
    "ColabRunConfig",
    "JobResult",
    "RuntimeHooks",
    "run_quota_safe_job",
]

_SHA256_CHUNK_BYTES: Final[int] = 65_536
_LOG_TAIL_MAX_LINES: Final[int] = 200
_SIGKILL: Final[int | None] = getattr(signal, "SIGKILL", None)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _require_finite_float(
    value: Any,
    name: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflowed float range") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be strictly > 0, got {fval}")
    if non_negative and fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fval}")
    return fval


def _validate_command(command: Any) -> tuple[str, ...]:
    if isinstance(command, (str, bytes, bytearray)) or not isinstance(command, Sequence):
        raise ValueError("command must be a non-empty sequence of strings (not a bare str/bytes)")
    if len(command) == 0:
        raise ValueError("command must not be empty")
    argv: list[str] = []
    for idx, item in enumerate(command):
        if isinstance(item, os.PathLike):
            item_val = os.fspath(item)
        else:
            item_val = item
        if not isinstance(item_val, str):
            raise ValueError(f"command[{idx}] must be str, got {type(item).__name__}")
        if "\x00" in item_val:
            raise ValueError(f"command[{idx}] must not contain NUL bytes")
        if idx == 0 and item_val.strip() == "":
            raise ValueError("command[0] executable must be a non-empty string")
        if item_val == "":
            raise ValueError(f"command[{idx}] must not be empty")
        argv.append(item_val)
    return tuple(argv)


def _validate_path_arg(val: Any, name: str) -> Path:
    if not isinstance(val, (str, PurePath)):
        raise ValueError(f"{name} must be str or Path, got {type(val).__name__}")
    raw = str(val)
    if raw.strip() == "":
        raise ValueError(f"{name} must be a non-empty path")
    if "\x00" in raw:
        raise ValueError(f"{name} must not contain NUL bytes")
    return Path(raw)


def _in_colab_runtime() -> bool:
    """Return True only when genuinely executing inside a Google Colab runtime.

    Returns False under automated pytest runs (``PYTEST_CURRENT_TEST``) or when
    ``STRATAQ_DISABLE_COLAB_RUNTIME_HOOKS=1`` (or legacy ``MEMT_DISABLE_COLAB_RUNTIME_HOOKS=1``)
    is set so running tests on a live Colab VM never unmounts Drive or unassigns the active runtime.
    """
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    disable_hooks = (
        os.environ.get("STRATAQ_DISABLE_COLAB_RUNTIME_HOOKS")
        or os.environ.get("MEMT_DISABLE_COLAB_RUNTIME_HOOKS")
        or ""
    ).strip().lower()
    if disable_hooks in {
        "1",
        "true",
        "yes",
    }:
        return False
    try:
        import google.colab  # type: ignore[import-not-found]  # noqa: F401
    except Exception:
        return False
    return True


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("Short write (0 bytes written)")
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        for attempt in range(5):
            try:
                os.replace(tmp_path, target)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 4:
                    raise
                time.sleep(0.01 * (attempt + 1))
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> None:
    encoded = (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(target, encoded)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_SHA256_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_sha256_manifest(out_dir: Path, manifest_path: Path) -> None:
    entries: list[tuple[str, str]] = []
    for item in sorted(out_dir.rglob("*")):
        if not item.is_file():
            continue
        if item == manifest_path:
            continue
        if item.name.startswith(".") and item.name.endswith(".tmp"):
            continue
        rel = item.relative_to(out_dir).as_posix()
        entries.append((_sha256_file(item), rel))
    entries.sort(key=lambda pair: pair[1])
    lines = [f"{hex_digest}  {rel}\n" for hex_digest, rel in entries]
    _atomic_write_bytes(manifest_path, "".join(lines).encode("utf-8"))


def _pgid_alive(pgid: int | None) -> bool:
    """Return True if any process remains alive in POSIX process group ``pgid``."""
    if pgid is None or pgid <= 1 or not hasattr(os, "killpg"):
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _send_signal(
    proc: subprocess.Popen[bytes],
    pid: int,
    pgid: int | None,
    sig: int | None,
) -> None:
    killpg_ok = False
    if sig is not None and pgid is not None and hasattr(os, "killpg"):
        try:
            os.killpg(pgid, sig)
            killpg_ok = True
        except (ProcessLookupError, PermissionError, OSError):
            pass
    if proc.poll() is None and not killpg_ok:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            if sig == signal.SIGTERM:
                proc.terminate()
            elif sig is None or (_SIGKILL is not None and sig == _SIGKILL):
                proc.kill()
            else:
                os.kill(pid, sig)


def _terminate_process_group(
    proc: subprocess.Popen[bytes],
    *,
    pgid: int | None = None,
    grace_seconds: float,
) -> None:
    pid = proc.pid
    my_pgid = os.getpgrp() if hasattr(os, "getpgrp") else -1
    resolved_pgid: int | None = None
    if pgid is not None and pgid > 1 and pgid != my_pgid:
        resolved_pgid = pgid
    elif hasattr(os, "getpgid") and pid > 1:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            cand = os.getpgid(pid)
            if cand > 1 and cand != my_pgid:
                resolved_pgid = cand

    if proc.poll() is not None and not _pgid_alive(resolved_pgid):
        return

    _send_signal(proc, pid, resolved_pgid, signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, grace_seconds)
    while time.monotonic() < deadline:
        if proc.poll() is not None and not _pgid_alive(resolved_pgid):
            return
        time.sleep(0.02)

    if proc.poll() is None or _pgid_alive(resolved_pgid):
        _send_signal(proc, pid, resolved_pgid, _SIGKILL)
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                proc.kill()
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            proc.wait(timeout=5.0)
        reap_deadline = time.monotonic() + 2.0
        while _pgid_alive(resolved_pgid) and time.monotonic() < reap_deadline:
            time.sleep(0.02)


def _default_flush_drive() -> None:
    if not _in_colab_runtime():
        return
    from google.colab import drive  # type: ignore[import-not-found]

    drive.flush_and_unmount()


def _default_unassign_runtime() -> None:
    if not _in_colab_runtime():
        return
    from google.colab import runtime  # type: ignore[import-not-found]

    runtime.unassign()


def _colab_drive_api_commit(
    out_dir: Path,
    status_path: Path,
    manifest_path: Path,
    drive_folder_id: str,
) -> bool:
    """Best-effort Google Drive REST API upload when running inside a live Colab runtime."""
    if not _in_colab_runtime():
        return False
    try:
        from google.colab import auth  # type: ignore[import-not-found]
        from googleapiclient.discovery import build  # type: ignore[import-not-found]
        from googleapiclient.http import MediaFileUpload  # type: ignore[import-not-found]
    except Exception:
        return False

    auth.authenticate_user()
    service = build("drive", "v3", cache_discovery=False)
    for artifact in (status_path, manifest_path):
        if not artifact.is_file():
            continue
        media = MediaFileUpload(str(artifact), resumable=False)
        body = {"name": f"{out_dir.name}_{artifact.name}", "parents": [drive_folder_id]}
        service.files().create(body=body, media_body=media, fields="id").execute()
    return True


def _invoke_hook(fn: Callable[..., Any], *candidate_args: Any) -> Any:
    """Invoke a callback with 0 args by default, or pass required positional args if declared."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()

    positional_params: list[inspect.Parameter] = []
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional_params.append(param)

    required_positional = sum(
        1 for p in positional_params if p.default is inspect.Parameter.empty
    )
    if required_positional == 0:
        return fn()
    if has_varargs:
        return fn(*candidate_args[:required_positional])
    return fn(*candidate_args[: min(required_positional, len(candidate_args))])


def _invoke_api_commit(
    fn: Callable[..., Any],
    out_dir: Path,
    status_path: Path,
    manifest_path: Path,
) -> Any:
    """Invoke a drive_api_commit hook matching its declared arity (0..3 args)."""
    args = (out_dir, status_path, manifest_path)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(out_dir, status_path, manifest_path)

    positional_params: list[inspect.Parameter] = []
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional_params.append(param)

    if has_varargs:
        return fn(*args)
    count = min(len(positional_params), len(args))
    return fn(*args[:count])


@dataclass
class ColabRunConfig:
    """Configuration for a quota-safe Colab single-cell subprocess run."""

    command: Sequence[str]
    drive_output_dir: str | Path
    max_wall_minutes: float
    stall_timeout_minutes: float
    auto_unassign: bool = True
    flush_sleep_seconds: float = 5
    use_drive_api_commit: bool = False
    cwd: str | Path | None = None
    env: Mapping[str, str] | None = None
    drive_folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID
    watchdog_poll_seconds: float = 0.05
    graceful_terminate_seconds: float = 1.5
    mirror_stdout_path: str | Path | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly validate all fields, raising ValueError on invalid inputs."""
        _validate_command(self.command)
        _validate_path_arg(self.drive_output_dir, "drive_output_dir")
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
            self.flush_sleep_seconds,
            "flush_sleep_seconds",
            non_negative=True,
        )
        _require_finite_float(
            self.watchdog_poll_seconds,
            "watchdog_poll_seconds",
            strictly_positive=True,
        )
        _require_finite_float(
            self.graceful_terminate_seconds,
            "graceful_terminate_seconds",
            non_negative=True,
        )
        if not isinstance(self.auto_unassign, bool):
            raise ValueError("auto_unassign must be bool")
        if not isinstance(self.use_drive_api_commit, bool):
            raise ValueError("use_drive_api_commit must be bool")
        if self.cwd is not None:
            _validate_path_arg(self.cwd, "cwd")
        if self.mirror_stdout_path is not None:
            _validate_path_arg(self.mirror_stdout_path, "mirror_stdout_path")
        if not isinstance(self.drive_folder_id, str) or self.drive_folder_id.strip() == "":
            raise ValueError("drive_folder_id must be a non-empty string")
        if self.env is not None:
            if not isinstance(self.env, Mapping):
                raise ValueError("env must be a Mapping[str, str] or None")
            for k, v in self.env.items():
                if not isinstance(k, str) or not isinstance(v, str):
                    raise ValueError("env keys and values must all be strings")
                if "\x00" in k or "\x00" in v:
                    raise ValueError("env keys and values must not contain NUL bytes")


@dataclass(frozen=True)
class RuntimeHooks:
    """Injectable hooks for Drive flushing, API commits, sleep, and runtime unassignment."""

    flush_drive: Callable[..., Any] | None = None
    unassign_runtime: Callable[..., Any] | None = None
    drive_api_commit: Callable[..., Any] | None = None
    sleep: Callable[[float], Any] | None = None


@dataclass(frozen=True)
class JobResult:
    """Structured outcome from :func:`run_quota_safe_job`."""

    status: str
    ok: bool
    returncode: int
    elapsed_seconds: float
    drive_output_dir: Path
    status_path: Path
    manifest_path: Path
    stdout_path: Path
    log_tail: str
    timed_out: bool
    stalled: bool
    killed_by_watchdog: bool
    flushed: bool
    unassigned: bool
    drive_api_committed: bool = False
    termination_reason: str | None = None
    flush_error: str | None = None
    unassign_error: str | None = None
    error: str | None = None
    pid: int | None = None

    @property
    def state(self) -> str:
        return self.status

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "state": self.status,
            "ok": self.ok,
            "returncode": self.returncode,
            "elapsed_seconds": self.elapsed_seconds,
            "drive_output_dir": str(self.drive_output_dir),
            "status_path": str(self.status_path),
            "manifest_path": str(self.manifest_path),
            "stdout_path": str(self.stdout_path),
            "log_tail": self.log_tail,
            "timed_out": self.timed_out,
            "stalled": self.stalled,
            "killed_by_watchdog": self.killed_by_watchdog,
            "flushed": self.flushed,
            "unassigned": self.unassigned,
            "drive_api_committed": self.drive_api_committed,
            "termination_reason": self.termination_reason,
            "flush_error": self.flush_error,
            "unassign_error": self.unassign_error,
            "error": self.error,
            "pid": self.pid,
        }


def _extract_hook(hooks_obj: Any, *names: str) -> Callable[..., Any] | None:
    for name in names:
        candidate: Any = None
        if isinstance(hooks_obj, Mapping):
            candidate = hooks_obj.get(name)
        else:
            candidate = getattr(hooks_obj, name, None)
        if candidate is not None:
            if not callable(candidate):
                raise ValueError(f"Runtime hook '{name}' must be callable")
            return candidate  # type: ignore[no-any-return]
    return None


def _resolve_hooks(
    runtime_hooks: RuntimeHooks | Mapping[str, Any] | Any | None,
) -> tuple[
    Callable[..., Any],
    Callable[..., Any],
    Callable[..., Any] | None,
    Callable[[float], Any],
    bool,
]:
    if runtime_hooks is None:
        return (
            _default_flush_drive,
            _default_unassign_runtime,
            None,
            time.sleep,
            False,
        )

    flush_fn = _extract_hook(runtime_hooks, "flush_drive", "flush_and_unmount")
    unassign_fn = _extract_hook(runtime_hooks, "unassign_runtime", "unassign")
    api_commit_fn = _extract_hook(runtime_hooks, "drive_api_commit")
    sleep_fn = _extract_hook(runtime_hooks, "sleep")

    return (
        flush_fn if flush_fn is not None else _default_flush_drive,
        unassign_fn if unassign_fn is not None else _default_unassign_runtime,
        api_commit_fn,
        sleep_fn if sleep_fn is not None else time.sleep,
        True,
    )


def run_quota_safe_job(
    cfg: ColabRunConfig,
    runtime_hooks: RuntimeHooks | Mapping[str, Any] | Any | None = None,
) -> JobResult:
    """Execute ``cfg.command`` in an isolated subprocess with watchdog, flush, and auto-unassign.

    Guarantees:
    - Child runs in a new POSIX session/process group so watchdog termination reaps grandchildren.
    - Background pipe reader continuously drains merged stdout/stderr to ``stdout.log`` without
      pipe deadlocks and updates watchdog activity timestamps.
    - ``status.json`` and ``DONE.sha256`` are written atomically using ``os.fsync(fd)`` +
      ``os.replace`` (never calling ``os.sync()``).
    - In ``finally:``, Drive flush executes strictly BEFORE unconditional ``unassign_runtime``;
      even if ``flush_drive`` raises an exception, ``unassign_runtime`` still runs whenever
      ``cfg.auto_unassign`` is True — surviving ``KeyboardInterrupt``, ``SystemExit``, child
      crashes, and watchdog kills.
    """
    if not isinstance(cfg, ColabRunConfig):
        raise ValueError(f"cfg must be ColabRunConfig, got {type(cfg).__name__}")
    cfg.validate()
    argv = _validate_command(cfg.command)
    flush_fn, unassign_fn, api_commit_fn, sleep_fn, is_injected = _resolve_hooks(runtime_hooks)

    out_dir = Path(cfg.drive_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"
    manifest_path = out_dir / "DONE.sha256"
    stdout_path = out_dir / "stdout.log"

    mirror_path: Path | None = None
    if cfg.mirror_stdout_path is not None:
        mirror_path = Path(cfg.mirror_stdout_path)
        mirror_path.parent.mkdir(parents=True, exist_ok=True)

    child_env = os.environ.copy()
    if cfg.env is not None:
        child_env.update(cfg.env)
    child_env.setdefault("PYTHONUNBUFFERED", "1")

    started_iso = _utc_now_iso()
    start_mono = time.monotonic()
    last_activity_mono = start_mono
    state_lock = threading.Lock()
    stop_watchdog = threading.Event()
    tail_lines: collections.deque[str] = collections.deque(maxlen=_LOG_TAIL_MAX_LINES)

    proc: subprocess.Popen[bytes] | None = None
    pid: int | None = None
    pgid: int | None = None
    returncode: int = 1
    timed_out = False
    stalled = False
    killed_by_watchdog = False
    kill_reason: str | None = None
    error_msg: str | None = None
    status_str = "failed"
    termination_reason: str | None = None
    elapsed_seconds = 0.0
    artifacts_written = False

    flushed = False
    unassigned = False
    drive_api_committed = False
    flush_error: str | None = None
    unassign_error: str | None = None

    reader_thread: threading.Thread | None = None
    watchdog_thread: threading.Thread | None = None

    def _compute_status_fields() -> tuple[str, bool, str | None]:
        nonlocal elapsed_seconds
        elapsed_seconds = max(0.0, time.monotonic() - start_mono)
        if timed_out:
            return "wall_timeout", False, "wall_timeout"
        if stalled:
            return "stall_timeout", False, "stall_timeout"
        if kill_reason == "interrupted":
            return "interrupted", False, "interrupted"
        if returncode == 0 and error_msg is None:
            return "completed", True, None
        if error_msg is not None and pid is None:
            return "failed", False, "launch_error"
        if returncode < 0:
            return "failed", False, f"signal_{-returncode}"
        return "failed", False, "nonzero_exit"

    def _persist_artifacts() -> None:
        nonlocal status_str, termination_reason, artifacts_written
        status_str, ok_flag, termination_reason = _compute_status_fields()
        if not stdout_path.exists():
            stdout_path.write_bytes(b"")
        payload: dict[str, Any] = {
            "status": status_str,
            "state": status_str,
            "ok": ok_flag,
            "returncode": returncode,
            "pid": pid,
            "command": list(argv),
            "drive_output_dir": str(out_dir),
            "stdout_log": str(stdout_path),
            "started_at": started_iso,
            "finished_at": _utc_now_iso(),
            "elapsed_seconds": round(elapsed_seconds, 6),
            "timed_out": timed_out,
            "wall_timeout": timed_out,
            "stalled": stalled,
            "stall_timeout": stalled,
            "killed_by_watchdog": killed_by_watchdog,
            "termination_reason": termination_reason,
            "auto_unassign": cfg.auto_unassign,
            "use_drive_api_commit": cfg.use_drive_api_commit,
            "error": error_msg,
        }
        _atomic_write_json(status_path, payload)
        _write_sha256_manifest(out_dir, manifest_path)
        artifacts_written = True

    def _drain_pipe(pipe: Any) -> None:
        nonlocal last_activity_mono
        pending = ""
        mirror_fh = None
        try:
            if mirror_path is not None:
                mirror_fh = mirror_path.open("wb")
            with stdout_path.open("wb") as log_fh:
                fd = pipe.fileno()
                while True:
                    try:
                        chunk = os.read(fd, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    now = time.monotonic()
                    with state_lock:
                        last_activity_mono = now
                    log_fh.write(chunk)
                    log_fh.flush()
                    if mirror_fh is not None:
                        mirror_fh.write(chunk)
                        mirror_fh.flush()
                    text = chunk.decode("utf-8", errors="replace")
                    pending += text
                    while "\n" in pending:
                        line, pending = pending.split("\n", 1)
                        with state_lock:
                            tail_lines.append(line)
                if pending:
                    with state_lock:
                        tail_lines.append(pending)
        finally:
            if mirror_fh is not None:
                with contextlib.suppress(OSError):
                    mirror_fh.close()
            with contextlib.suppress(OSError):
                pipe.close()

    def _watchdog_loop(target_proc: subprocess.Popen[bytes]) -> None:
        nonlocal timed_out, stalled, killed_by_watchdog, kill_reason, error_msg
        wall_limit_s = float(cfg.max_wall_minutes) * 60.0
        stall_limit_s = float(cfg.stall_timeout_minutes) * 60.0
        poll_s = min(
            float(cfg.watchdog_poll_seconds),
            max(0.01, min(wall_limit_s, stall_limit_s) / 10.0),
        )
        while not stop_watchdog.wait(poll_s):
            if target_proc.poll() is not None:
                return
            now = time.monotonic()
            with state_lock:
                elapsed = now - start_mono
                idle = now - last_activity_mono
                if elapsed >= wall_limit_s:
                    timed_out = True
                    killed_by_watchdog = True
                    kill_reason = "wall_timeout"
                    error_msg = (
                        f"Watchdog terminated job after exceeding max_wall_minutes="
                        f"{cfg.max_wall_minutes} ({elapsed:.2f}s)"
                    )
                elif idle >= stall_limit_s:
                    stalled = True
                    killed_by_watchdog = True
                    kill_reason = "stall_timeout"
                    error_msg = (
                        f"Watchdog terminated job after exceeding stall_timeout_minutes="
                        f"{cfg.stall_timeout_minutes} ({idle:.2f}s without output)"
                    )
                else:
                    continue
            _terminate_process_group(
                target_proc,
                pgid=pgid,
                grace_seconds=float(cfg.graceful_terminate_seconds),
            )
            return

    try:
        try:
            creationflags = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            )
            proc = subprocess.Popen(
                list(argv),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=(os.name != "nt"),
                creationflags=creationflags,
                bufsize=0,
                cwd=str(cfg.cwd) if cfg.cwd is not None else None,
                env=child_env,
            )
            pid = proc.pid
            my_pgid = os.getpgrp() if hasattr(os, "getpgrp") else -1
            pgid = pid if (pid > 1 and pid != my_pgid) else None
        except OSError as exc:
            returncode = 127
            error_msg = f"Failed to launch subprocess: {exc}"
            stdout_path.write_bytes(b"")
            if mirror_path is not None:
                mirror_path.write_bytes(b"")
            _persist_artifacts()
        else:
            assert proc.stdout is not None
            reader_thread = threading.Thread(
                target=_drain_pipe,
                args=(proc.stdout,),
                name="strataq-colab-pipe-reader",
                daemon=True,
            )
            reader_thread.start()

            watchdog_thread = threading.Thread(
                target=_watchdog_loop,
                args=(proc,),
                name="strataq-colab-watchdog",
                daemon=True,
            )
            watchdog_thread.start()

            try:
                returncode = proc.wait()
            except BaseException as exc:
                with state_lock:
                    if kill_reason is None:
                        kill_reason = "interrupted"
                    if error_msg is None:
                        error_msg = f"{type(exc).__name__}: {exc}"
                stop_watchdog.set()
                _terminate_process_group(
                    proc,
                    pgid=pgid,
                    grace_seconds=min(float(cfg.graceful_terminate_seconds), 0.5),
                )
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    returncode = proc.wait(timeout=5.0)
                raise
            finally:
                stop_watchdog.set()
                if watchdog_thread is not None:
                    watchdog_thread.join(timeout=2.0)
                if proc.poll() is None or _pgid_alive(pgid):
                    _terminate_process_group(
                        proc,
                        pgid=pgid,
                        grace_seconds=float(cfg.graceful_terminate_seconds),
                    )
                    if proc.poll() is None:
                        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                            returncode = proc.wait(timeout=5.0)
                if reader_thread is not None:
                    reader_thread.join(timeout=2.0)
                if proc.stdout is not None:
                    with contextlib.suppress(OSError):
                        proc.stdout.close()

            _persist_artifacts()
    finally:
        stop_watchdog.set()
        if not artifacts_written:
            with contextlib.suppress(Exception):
                _persist_artifacts()

        # STRICT TEARDOWN ORDER: Flush Drive BEFORE unconditional runtime unassign.
        try:
            _invoke_hook(flush_fn, out_dir)
            if float(cfg.flush_sleep_seconds) > 0.0 and (is_injected or _in_colab_runtime()):
                sleep_fn(float(cfg.flush_sleep_seconds))
            if cfg.use_drive_api_commit:
                if api_commit_fn is not None:
                    _invoke_api_commit(api_commit_fn, out_dir, status_path, manifest_path)
                    drive_api_committed = True
                elif not is_injected and _in_colab_runtime():
                    drive_api_committed = _colab_drive_api_commit(
                        out_dir,
                        status_path,
                        manifest_path,
                        cfg.drive_folder_id,
                    )
            flushed = True
        except Exception as exc:
            flush_error = f"{type(exc).__name__}: {exc}"
            flushed = False
        finally:
            if cfg.auto_unassign:
                try:
                    _invoke_hook(unassign_fn)
                    unassigned = True
                except Exception as exc:
                    unassign_error = f"{type(exc).__name__}: {exc}"
                    unassigned = False

    with state_lock:
        log_tail = "\n".join(tail_lines)

    final_ok = status_str == "completed" and returncode == 0 and not killed_by_watchdog
    return JobResult(
        status=status_str,
        ok=final_ok,
        returncode=returncode,
        elapsed_seconds=elapsed_seconds,
        drive_output_dir=out_dir,
        status_path=status_path,
        manifest_path=manifest_path,
        stdout_path=stdout_path,
        log_tail=log_tail,
        timed_out=timed_out,
        stalled=stalled,
        killed_by_watchdog=killed_by_watchdog,
        flushed=flushed,
        unassigned=unassigned,
        drive_api_committed=drive_api_committed,
        termination_reason=termination_reason,
        flush_error=flush_error,
        unassign_error=unassign_error,
        error=error_msg,
        pid=pid,
    )
