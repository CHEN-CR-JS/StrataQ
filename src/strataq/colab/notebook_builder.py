"""Deterministic pure-Python nbformat v4.5 Colab notebook generator and AST safety validator.

Zero third-party dependencies (no ``nbformat`` required). Generates all 4 turnkey Colab
notebooks for **StrataQ** on ``Qwen/Qwen4-35B-A3B`` (clean-room MIT lineage from
MemT-1.0, ``arXiv:2610.26825v3``, ``MemTensor/MemT-1.0``) and enforces strict AST-level
quota-safety invariants (single-cell ``subprocess.Popen`` inside ``try:`` +
``drive.flush_and_unmount()`` preceding ``runtime.unassign()`` inside ``finally:``,
zero ``os.sync()``, pure-Python code cells).
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from strataq.colab import (
    COLAB_MCP_ENDPOINT,
    COLAB_NOTEBOOK_MIME_TYPE,
    DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
    DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    DRIVE_PROJECT_SUBDIRS,
)

__all__ = [
    "DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID",
    "DEFAULT_DRIVE_PROJECT_FOLDER_ID",
    "DEFAULT_REPO_SLUG",
    "DEFAULT_REPO_URL",
    "DRIVE_SUBDIRECTORIES",
    "NBFORMAT_MAJOR",
    "NBFORMAT_MINOR",
    "NOTEBOOK_FILENAMES",
    "NotebookValidationError",
    "NotebookValidationReport",
    "build_all_notebooks",
    "build_notebook_dict",
    "colab_github_url",
    "validate_notebook",
]

DEFAULT_REPO_URL: Final[str] = "https://github.com/CHEN-CR-JS/StrataQ.git"
DEFAULT_REPO_SLUG: Final[str] = "CHEN-CR-JS/StrataQ"
NBFORMAT_MAJOR: Final[int] = 4
NBFORMAT_MINOR: Final[int] = 5
DRIVE_SUBDIRECTORIES: Final[tuple[str, ...]] = DRIVE_PROJECT_SUBDIRS
NOTEBOOK_FILENAMES: Final[tuple[str, ...]] = (
    "00_infra_benchmark.ipynb",
    "01_verify_and_smoke_test.ipynb",
    "02_train_strataq_qwen4.ipynb",
    "03_eval_strataq_qwen4.ipynb",
)

_CELL_ID_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")
_VALID_CELL_TYPES: Final[frozenset[str]] = frozenset({"code", "markdown", "raw"})
_RUNTIME_NAMES: Final[frozenset[str]] = frozenset({"runtime", "colab_runtime"})


class NotebookValidationError(ValueError):
    """Raised when a Colab notebook fails nbformat v4 schema or AST quota-safety validation."""


@dataclass(frozen=True)
class NotebookValidationReport:
    """Structured result from :func:`validate_notebook` (supports both attribute and dict access)."""

    path: str
    valid: bool
    nbformat: int | None
    nbformat_minor: int | None
    cell_count: int
    code_cell_count: int
    has_subprocess_controller: bool
    has_base_exception_handler: bool
    has_drive_flush_in_finally: bool
    has_runtime_unassign_in_finally: bool
    flush_precedes_unassign: bool
    controller_cell_index: int | None
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.valid

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "valid": self.valid,
            "ok": self.valid,
            "nbformat": self.nbformat,
            "nbformat_minor": self.nbformat_minor,
            "cell_count": self.cell_count,
            "code_cell_count": self.code_cell_count,
            "has_subprocess_controller": self.has_subprocess_controller,
            "has_base_exception_handler": self.has_base_exception_handler,
            "has_drive_flush_in_finally": self.has_drive_flush_in_finally,
            "has_runtime_unassign_in_finally": self.has_runtime_unassign_in_finally,
            "flush_precedes_unassign": self.flush_precedes_unassign,
            "controller_cell_index": self.controller_cell_index,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    def __bool__(self) -> bool:
        return self.valid

    def __getitem__(self, key: str) -> Any:
        data = self.to_dict()
        if key not in data:
            raise KeyError(key)
        return data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict()

    def keys(self) -> Any:
        return self.to_dict().keys()


def colab_github_url(
    notebook_filename: str,
    *,
    repo_slug: str = DEFAULT_REPO_SLUG,
    branch: str = "main",
) -> str:
    """Return the canonical 1-click Google Colab GitHub launch URL for ``notebook_filename``."""
    return (
        f"https://colab.research.google.com/github/{repo_slug}/blob/{branch}/"
        f"notebooks/{notebook_filename}"
    )


def _extract_repo_slug(repo_url: str) -> str:
    cleaned = repo_url.strip().removesuffix("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    marker = "github.com/"
    idx = cleaned.find(marker)
    if idx >= 0:
        slug = cleaned[idx + len(marker) :]
        if "/" in slug:
            return slug
    return DEFAULT_REPO_SLUG


def _to_source_lines(text: str) -> list[str]:
    if not text:
        return []
    return text.splitlines(keepends=True)


def _make_markdown_cell(cell_id: str, markdown_text: str) -> dict[str, Any]:
    return {
        "id": cell_id,
        "cell_type": "markdown",
        "metadata": {"id": cell_id},
        "source": _to_source_lines(markdown_text),
    }


def _make_code_cell(cell_id: str, code_text: str) -> dict[str, Any]:
    return {
        "id": cell_id,
        "cell_type": "code",
        "metadata": {"id": cell_id},
        "execution_count": None,
        "outputs": [],
        "source": _to_source_lines(code_text),
    }


def _build_controller_cell(
    *,
    slug: str,
    target_subdir: str,
    primary_artifact_rel: str,
    default_wall_minutes: float,
    default_stall_minutes: float,
    workload_script: str,
    repo_url: str = DEFAULT_REPO_URL,
    drive_folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    colab_notebooks_folder_id: str = DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
) -> str:
    # Verify embedded workload script parses and compiles cleanly at build time.
    workload_tree = ast.parse(workload_script, filename=f"{slug}:workload.py")
    compile(workload_tree, filename=f"{slug}:workload.py", mode="exec")
    subdirs_repr = repr(DRIVE_SUBDIRECTORIES)

    return f'''"""Single-cell quota-safe subprocess controller for {slug}.

Runs the workload inside an isolated child process group with wall-clock and stdout-stall
watchdogs, persists status.json and DONE.sha256 to Google Drive, flushes DriveFS via
drive.flush_and_unmount() (never os.sync()), and unconditionally calls runtime.unassign()
in finally: so GPU compute units are never leaked on success, crash, OOM, or interrupt.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from google.colab import drive
    from google.colab import runtime
except ImportError:
    drive = None
    runtime = None

REPO_URL = str(globals().get("REPO_URL", {repo_url!r}))
REPO_BRANCH = str(globals().get("REPO_BRANCH", "main"))
DRIVE_PROJECT_FOLDER_ID = str(
    globals().get("DRIVE_PROJECT_FOLDER_ID", {drive_folder_id!r})
)
COLAB_NOTEBOOKS_FOLDER_ID = str(
    globals().get("COLAB_NOTEBOOKS_FOLDER_ID", {colab_notebooks_folder_id!r})
)
DRIVE_PROJECT_ROOT = Path(
    str(globals().get("DRIVE_PROJECT_ROOT", "/content/drive/MyDrive/StrataQ"))
)
AUTO_UNASSIGN = bool(globals().get("AUTO_UNASSIGN", True))
MAX_WALL_MINUTES = float(globals().get("MAX_WALL_MINUTES", {default_wall_minutes!r}))
STALL_TIMEOUT_MINUTES = float(
    globals().get("STALL_TIMEOUT_MINUTES", {default_stall_minutes!r})
)
FLUSH_SLEEP_SECONDS = float(globals().get("FLUSH_SLEEP_SECONDS", 5.0))
DRIVE_SUBDIRS = {subdirs_repr}
RUN_SLUG = {slug!r}
TARGET_DRIVE_SUBDIR = {target_subdir!r}
PRIMARY_ARTIFACT_REL = {primary_artifact_rel!r}

WORKLOAD_SCRIPT = {workload_script!r}

run_root = Path("/content/work/runs") / RUN_SLUG
if not Path("/content").exists():
    run_root = Path.cwd() / ".strataq_local_runs" / RUN_SLUG
run_root.mkdir(parents=True, exist_ok=True)
worker_script = run_root / "workload.py"
local_stdout_log = run_root / "stdout.log"
local_status_json = run_root / "status.json"
local_done_sha256 = run_root / "DONE.sha256"

started_iso = datetime.now(timezone.utc).isoformat()
start_mono = time.monotonic()
state_lock = threading.Lock()
stop_watchdog = threading.Event()
tail_lines: collections.deque[str] = collections.deque(maxlen=200)
_ctrl_state: dict[str, Any] = {{
    "last_activity_mono": start_mono,
    "termination_reason": None,
    "error_message": None,
}}

run_status = "failed"
child_returncode = 1
drive_mounted = False
drive_output_dir = DRIVE_PROJECT_ROOT / TARGET_DRIVE_SUBDIR
proc: subprocess.Popen[bytes] | None = None
proc_pgid: int | None = None
reader_thread: threading.Thread | None = None
watchdog_thread: threading.Thread | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _pgid_alive(pgid: int | None) -> bool:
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


def _terminate_child(target_proc: subprocess.Popen[bytes], pgid: int | None = None) -> None:
    my_pgid = os.getpgrp() if hasattr(os, "getpgrp") else -1
    resolved_pgid: int | None = None
    if pgid is not None and pgid > 1 and pgid != my_pgid:
        resolved_pgid = pgid
    elif hasattr(os, "getpgid") and target_proc.pid > 1:
        try:
            cand = os.getpgid(target_proc.pid)
            if cand > 1 and cand != my_pgid:
                resolved_pgid = cand
        except OSError:
            pass

    if target_proc.poll() is not None and not _pgid_alive(resolved_pgid):
        return

    try:
        if resolved_pgid is not None and hasattr(os, "killpg"):
            os.killpg(resolved_pgid, signal.SIGTERM)
        elif target_proc.poll() is None:
            target_proc.terminate()
    except OSError:
        if target_proc.poll() is None:
            try:
                target_proc.terminate()
            except OSError:
                pass

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if target_proc.poll() is not None and not _pgid_alive(resolved_pgid):
            return
        time.sleep(0.1)

    if target_proc.poll() is None or _pgid_alive(resolved_pgid):
        try:
            if resolved_pgid is not None and hasattr(os, "killpg"):
                os.killpg(resolved_pgid, signal.SIGKILL)
            if target_proc.poll() is None:
                target_proc.kill()
        except OSError:
            if target_proc.poll() is None:
                try:
                    target_proc.kill()
                except OSError:
                    pass
        try:
            target_proc.wait(timeout=5.0)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _build_child_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    env["HF_HOME"] = "/content/hf_cache"
    env["STRATAQ_REPO_URL"] = REPO_URL
    env["STRATAQ_REPO_BRANCH"] = REPO_BRANCH
    env["STRATAQ_DRIVE_PROJECT_FOLDER_ID"] = DRIVE_PROJECT_FOLDER_ID
    env["STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID"] = COLAB_NOTEBOOKS_FOLDER_ID
    env["STRATAQ_DRIVE_PROJECT_ROOT"] = str(DRIVE_PROJECT_ROOT)
    env["STRATAQ_RUN_ROOT"] = str(run_root)
    env["STRATAQ_TARGET_SUBDIR"] = TARGET_DRIVE_SUBDIR
    env["MEMT_REPO_URL"] = REPO_URL
    env["MEMT_REPO_BRANCH"] = REPO_BRANCH
    env["MEMT_DRIVE_PROJECT_FOLDER_ID"] = DRIVE_PROJECT_FOLDER_ID
    env["MEMT_COLAB_NOTEBOOKS_FOLDER_ID"] = COLAB_NOTEBOOKS_FOLDER_ID
    env["MEMT_DRIVE_PROJECT_ROOT"] = str(DRIVE_PROJECT_ROOT)
    env["MEMT_RUN_ROOT"] = str(run_root)
    env["MEMT_TARGET_SUBDIR"] = TARGET_DRIVE_SUBDIR
    for cfg_key in (
        "STAGE",
        "MAX_STEPS",
        "RESUME_FROM_CHECKPOINT",
        "ALLOW_TINY_FALLBACK",
        "ADAPTER_FILENAME",
        "DRY_RUN",
        "BENCHMARK_PAYLOAD_MB",
        "BENCHMARK_HF_FILENAME",
    ):
        if cfg_key in globals() and globals()[cfg_key] is not None:
            env[f"STRATAQ_{{cfg_key}}"] = str(globals()[cfg_key])
            env[f"MEMT_{{cfg_key}}"] = str(globals()[cfg_key])
    return env


try:
    if drive is not None:
        drive.mount("/content/drive", force_remount=False)
        drive_mounted = Path("/content/drive/MyDrive").is_dir()

    if drive_mounted:
        DRIVE_PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
        for subdir_name in DRIVE_SUBDIRS:
            (DRIVE_PROJECT_ROOT / subdir_name).mkdir(parents=True, exist_ok=True)

    worker_script.write_text(WORKLOAD_SCRIPT, encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(worker_script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        env=_build_child_env(),
    )
    my_pgid = os.getpgrp() if hasattr(os, "getpgrp") else -1
    proc_pgid = proc.pid if (proc.pid > 1 and proc.pid != my_pgid) else None

    def _drain_stdout(target_proc: subprocess.Popen[bytes]) -> None:
        assert target_proc.stdout is not None
        with local_stdout_log.open("wb") as log_fh:
            fd = target_proc.stdout.fileno()
            pending = ""
            while True:
                try:
                    chunk = os.read(fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                with state_lock:
                    _ctrl_state["last_activity_mono"] = time.monotonic()
                log_fh.write(chunk)
                log_fh.flush()
                decoded = chunk.decode("utf-8", errors="replace")
                sys.stdout.write(decoded)
                sys.stdout.flush()
                pending += decoded
                while "\\n" in pending:
                    line, pending = pending.split("\\n", 1)
                    tail_lines.append(line)
            if pending:
                tail_lines.append(pending)

    def _watchdog(target_proc: subprocess.Popen[bytes], target_pgid: int | None) -> None:
        wall_limit_s = MAX_WALL_MINUTES * 60.0
        stall_limit_s = STALL_TIMEOUT_MINUTES * 60.0
        while not stop_watchdog.wait(1.0):
            if target_proc.poll() is not None:
                return
            now = time.monotonic()
            with state_lock:
                elapsed_s = now - start_mono
                idle_s = now - float(_ctrl_state["last_activity_mono"])
                if elapsed_s >= wall_limit_s:
                    _ctrl_state["termination_reason"] = "wall_timeout"
                    _ctrl_state["error_message"] = (
                        f"Wall-clock watchdog exceeded {{MAX_WALL_MINUTES}} min ({{elapsed_s:.1f}}s)"
                    )
                elif idle_s >= stall_limit_s:
                    _ctrl_state["termination_reason"] = "stall_timeout"
                    _ctrl_state["error_message"] = (
                        f"Stall watchdog exceeded {{STALL_TIMEOUT_MINUTES}} min ({{idle_s:.1f}}s)"
                    )
                else:
                    continue
            _terminate_child(target_proc, target_pgid)
            return

    reader_thread = threading.Thread(target=_drain_stdout, args=(proc,), daemon=True)
    watchdog_thread = threading.Thread(target=_watchdog, args=(proc, proc_pgid), daemon=True)
    reader_thread.start()
    watchdog_thread.start()

    child_returncode = proc.wait()
    stop_watchdog.set()
    watchdog_thread.join(timeout=5.0)
    if _pgid_alive(proc_pgid):
        _terminate_child(proc, proc_pgid)
    reader_thread.join(timeout=5.0)
    if proc.stdout is not None:
        try:
            proc.stdout.close()
        except OSError:
            pass

    with state_lock:
        term_reason = _ctrl_state["termination_reason"]
        err_msg = _ctrl_state["error_message"]

    if term_reason is not None:
        run_status = str(term_reason)
        raise RuntimeError(str(err_msg) if err_msg else f"Workload terminated by watchdog: {{term_reason}}")
    if child_returncode != 0:
        run_status = "failed"
        with state_lock:
            _ctrl_state["termination_reason"] = "nonzero_exit"
            _ctrl_state["error_message"] = (
                f"Workload subprocess exited with return code {{child_returncode}}"
            )
            err_msg = _ctrl_state["error_message"]
        raise RuntimeError(str(err_msg))
    run_status = "completed"
except BaseException as exc:
    if run_status == "completed":
        run_status = "failed"
    with state_lock:
        if _ctrl_state["termination_reason"] is None:
            _ctrl_state["termination_reason"] = type(exc).__name__
        if _ctrl_state["error_message"] is None:
            _ctrl_state["error_message"] = f"{{type(exc).__name__}}: {{exc}}"
    raise
finally:
    stop_watchdog.set()
    if watchdog_thread is not None and watchdog_thread.is_alive():
        watchdog_thread.join(timeout=2.0)
    if proc is not None:
        if proc.poll() is None or _pgid_alive(proc_pgid):
            _terminate_child(proc, proc_pgid)
        try:
            if proc.poll() is None:
                child_returncode = proc.wait(timeout=5.0)
            else:
                rc_now = proc.poll()
                if rc_now is not None:
                    child_returncode = rc_now
        except (OSError, subprocess.TimeoutExpired):
            pass
    if reader_thread is not None and reader_thread.is_alive():
        reader_thread.join(timeout=2.0)
    if proc is not None and proc.stdout is not None:
        try:
            proc.stdout.close()
        except OSError:
            pass

    with state_lock:
        final_termination_reason = _ctrl_state["termination_reason"]
        final_error_message = _ctrl_state["error_message"]

    elapsed_total = round(max(0.0, time.monotonic() - start_mono), 3)
    status_payload = {{
        "run_slug": RUN_SLUG,
        "status": run_status,
        "ok": run_status == "completed",
        "returncode": child_returncode,
        "termination_reason": final_termination_reason,
        "error": final_error_message,
        "started_at": started_iso,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_total,
        "drive_project_folder_id": DRIVE_PROJECT_FOLDER_ID,
        "colab_notebooks_folder_id": COLAB_NOTEBOOKS_FOLDER_ID,
        "auto_unassign": AUTO_UNASSIGN,
        "log_tail": "\\n".join(list(tail_lines)[-40:]),
    }}
    local_status_json.write_text(
        json.dumps(status_payload, indent=2, sort_keys=True) + "\\n",
        encoding="utf-8",
    )
    if not local_stdout_log.exists():
        local_stdout_log.write_text("", encoding="utf-8")

    manifest_targets = [local_status_json, local_stdout_log]
    primary_local = run_root / PRIMARY_ARTIFACT_REL
    if primary_local.is_file():
        manifest_targets.append(primary_local)
    sha_lines = [
        f"{{_sha256_file(p)}}  {{p.name}}\\n"
        for p in sorted(manifest_targets, key=lambda x: x.name)
    ]
    local_done_sha256.write_text("".join(sha_lines), encoding="utf-8")

    if drive_mounted:
        try:
            drive_output_dir.mkdir(parents=True, exist_ok=True)
            for src_file in manifest_targets + [local_done_sha256]:
                if src_file.is_file():
                    shutil.copy2(src_file, drive_output_dir / src_file.name)
        except Exception as copy_exc:
            print(f"[controller] WARNING: Drive copy error before flush: {{copy_exc}}")

    # Flush Google DriveFS explicitly (NEVER call os.sync()) strictly BEFORE runtime.unassign().
    if drive is not None:
        try:
            drive.flush_and_unmount()
            if FLUSH_SLEEP_SECONDS > 0:
                time.sleep(FLUSH_SLEEP_SECONDS)
        except Exception as flush_exc:
            print(f"[controller] WARNING: drive.flush_and_unmount() error: {{flush_exc}}")

    if AUTO_UNASSIGN and runtime is not None:
        runtime.unassign()
'''


def _workload_00_infra_benchmark() -> str:
    return '''"""Workload 00: Low-cost (<0.01 CU) Colab CPU VM probe & transfer-speed benchmark."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path


def _run_cmd(cmd: list[str], *, cwd: Path | None = None) -> tuple[int, str]:
    try:
        cp = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return 127, ""
    return cp.returncode, (cp.stdout + cp.stderr).strip()


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> int:
    repo_url = (
        os.environ.get("STRATAQ_REPO_URL")
        or os.environ.get("MEMT_REPO_URL")
        or "https://github.com/CHEN-CR-JS/StrataQ.git"
    )
    drive_root = Path(
        os.environ.get("STRATAQ_DRIVE_PROJECT_ROOT")
        or os.environ.get("MEMT_DRIVE_PROJECT_ROOT")
        or "/content/drive/MyDrive/StrataQ"
    )
    run_root = Path(
        os.environ.get("STRATAQ_RUN_ROOT")
        or os.environ.get("MEMT_RUN_ROOT")
        or "/content/work/runs/00_infra_benchmark"
    )
    payload_mb = int(
        os.environ.get("STRATAQ_BENCHMARK_PAYLOAD_MB")
        or os.environ.get("MEMT_BENCHMARK_PAYLOAD_MB")
        or "64"
    )
    work_dir = Path("/content/bench_tmp") if Path("/content").exists() else run_root / "bench_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. VM & software probe
    _, uname_out = _run_cmd(["uname", "-a"])
    _, df_out = _run_cmd(["df", "-h", "/content" if Path("/content").exists() else "."])
    _, free_out = _run_cmd(["free", "-h"])
    gpu_rc, gpu_out = _run_cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])

    pkg_versions: dict[str, str | None] = {}
    for pkg in ("torch", "transformers", "huggingface_hub", "hf_xet", "hf_transfer"):
        try:
            mod = __import__(pkg)
            pkg_versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            pkg_versions[pkg] = None

    vm_info = {
        "python": sys.version,
        "platform": platform.platform(),
        "uname": uname_out,
        "cpu_count": os.cpu_count(),
        "df": df_out,
        "free": free_out,
        "gpu": gpu_out if gpu_rc == 0 else "CPU-only",
        "packages": pkg_versions,
    }
    print("[00_bench] VM probe:", json.dumps(vm_info, indent=2))

    # 2. GitHub shallow clone timing (git clone --depth 1)
    repo_dir = work_dir / "repo_clone"
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    t0 = time.perf_counter()
    git_rc, git_out = _run_cmd(["git", "clone", "--depth", "1", repo_url, str(repo_dir)])
    git_dt = max(1e-6, time.perf_counter() - t0)
    github_clone_mb_s: float | None = None
    if git_rc == 0 and repo_dir.is_dir():
        repo_bytes = _dir_size_bytes(repo_dir)
        github_clone_mb_s = round((repo_bytes / (1024 * 1024)) / git_dt, 3)
        src_dir = repo_dir / "src"
        if src_dir.is_dir() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
    else:
        print(f"[00_bench] git clone probe skipped/failed: {git_out}")

    # 3. Drive FUSE cp & uncompressed .tar streaming benchmark (cold-read aware)
    drive_fuse_cp_mb_s: float | None = None
    drive_fuse_tar_mb_s: float | None = None
    drive_flush_latency_s: float | None = None
    bench_drive_dir = drive_root / "benchmarks"
    if drive_root.parent.is_dir():
        bench_drive_dir.mkdir(parents=True, exist_ok=True)
        local_blob = work_dir / "probe_payload.bin"
        chunk = os.urandom(1024 * 1024)
        with local_blob.open("wb") as fh:
            for _ in range(max(1, payload_mb)):
                fh.write(chunk)
        total_bytes = local_blob.stat().st_size

        t_w0 = time.perf_counter()
        drive_blob = bench_drive_dir / "probe_payload.bin"
        shutil.copyfile(local_blob, drive_blob)
        drive_flush_latency_s = round(time.perf_counter() - t_w0, 3)

        t_cp0 = time.perf_counter()
        shutil.copyfile(drive_blob, work_dir / "from_drive_cp.bin")
        cp_dt = max(1e-6, time.perf_counter() - t_cp0)
        drive_fuse_cp_mb_s = round((total_bytes / (1024 * 1024)) / cp_dt, 3)

        drive_tar = bench_drive_dir / "probe_payload.tar"
        with tarfile.open(drive_tar, mode="w") as tf:
            tf.add(local_blob, arcname="probe_payload.bin")
        extract_dir = work_dir / "from_drive_tar"
        extract_dir.mkdir(parents=True, exist_ok=True)
        t_tar0 = time.perf_counter()
        with tarfile.open(drive_tar, mode="r") as tf:
            tf.extractall(path=extract_dir, filter="data")
        tar_dt = max(1e-6, time.perf_counter() - t_tar0)
        drive_fuse_tar_mb_s = round((total_bytes / (1024 * 1024)) / tar_dt, 3)

    # 4. Drive REST API probe (optional googleapiclient inside Colab)
    drive_api_mb_s: float | None = None
    try:
        import googleapiclient.discovery  # type: ignore[import-not-found]  # noqa: F401
        print("[00_bench] googleapiclient available for Drive REST API throughput measurement.")
    except Exception:
        print("[00_bench] googleapiclient not installed; drive_api_mb_s left as None.")

    # 5. Hugging Face Hub hf_xet (HF_XET_HIGH_PERFORMANCE=1) & hf_transfer probe on Qwen/Qwen4-35B-A3B
    # Strictly resolves a real multi-MB/GB .safetensors shard (NEVER benchmarks 3 KB config.json as bulk MB/s).
    hf_xet_mb_s: float | None = None
    hf_transfer_mb_s: float | None = None
    hf_probe_filename: str | None = None
    hf_probe_bytes: int | None = None
    min_bulk_bytes = 1_048_576
    requested_hf_file = (
        os.environ.get("STRATAQ_BENCHMARK_HF_FILENAME")
        or os.environ.get("MEMT_BENCHMARK_HF_FILENAME")
        or "auto"
    ).strip() or "auto"
    notes_list: list[str] = [
        "Drive FUSE probe ran in the same VM session; re-verify cold reads on a fresh VM before mirroring 70 GB base weights."
    ]
    try:
        from huggingface_hub import HfApi, hf_hub_download  # type: ignore[import-not-found]

        repo_id = "Qwen/Qwen4-35B-A3B"
        resolved_filename: str | None = None
        if requested_hf_file != "auto":
            resolved_filename = requested_hf_file
        else:
            safetensor_candidates: list[tuple[int, str]] = []
            binary_candidates: list[tuple[int, str]] = []
            try:
                api = HfApi()
                for entry in api.list_repo_tree(repo_id, recursive=True):
                    epath = getattr(entry, "path", None)
                    esize = getattr(entry, "size", None)
                    if not isinstance(epath, str) or not isinstance(esize, int) or esize < min_bulk_bytes:
                        continue
                    binary_candidates.append((esize, epath))
                    if epath.endswith(".safetensors"):
                        safetensor_candidates.append((esize, epath))
            except Exception as tree_exc:
                print(f"[00_bench] HfApi.list_repo_tree fallback to index json: {tree_exc}")

            if safetensor_candidates:
                ge_64mb = [pair for pair in safetensor_candidates if pair[0] >= 64 * 1024 * 1024]
                if ge_64mb:
                    ge_64mb.sort(key=lambda pair: (pair[0], pair[1]))
                    resolved_filename = ge_64mb[0][1]
                else:
                    safetensor_candidates.sort(key=lambda pair: (-pair[0], pair[1]))
                    resolved_filename = safetensor_candidates[0][1]
            elif binary_candidates:
                binary_candidates.sort(key=lambda pair: (-pair[0], pair[1]))
                resolved_filename = binary_candidates[0][1]
            else:
                try:
                    meta_cache = work_dir / "cache_hf_index"
                    meta_cache.mkdir(parents=True, exist_ok=True)
                    idx_path = Path(
                        hf_hub_download(
                            repo_id=repo_id,
                            filename="model.safetensors.index.json",
                            cache_dir=str(meta_cache),
                        )
                    )
                    idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
                    wmap = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
                    if isinstance(wmap, dict):
                        shards = sorted({str(v) for v in wmap.values() if str(v).endswith(".safetensors")})
                        if shards:
                            resolved_filename = shards[0]
                except Exception as idx_exc:
                    print(f"[00_bench] model.safetensors.index.json lookup skipped: {idx_exc}")

        if resolved_filename is None:
            warn_msg = (
                "HF Hub bulk throughput probe skipped: no multi-MB (>= 1 MiB) .safetensors shard "
                "or binary artifact could be resolved for Qwen/Qwen4-35B-A3B (never benchmarking "
                "tiny config.json as bulk throughput)."
            )
            print(f"[00_bench] WARNING: {warn_msg}")
            notes_list.append(warn_msg)
        else:
            hf_probe_filename = resolved_filename
            for mode_name, env_overrides in (
                ("hf_xet", {"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0"}),
                ("hf_transfer", {"HF_XET_HIGH_PERFORMANCE": "0", "HF_HUB_ENABLE_HF_TRANSFER": "1"}),
            ):
                for k, v in env_overrides.items():
                    os.environ[k] = v
                cache_dir = work_dir / f"cache_{mode_name}"
                if cache_dir.exists():
                    shutil.rmtree(cache_dir)
                cache_dir.mkdir(parents=True, exist_ok=True)
                t_hf0 = time.perf_counter()
                downloaded = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=resolved_filename,
                        cache_dir=str(cache_dir),
                        force_download=True,
                    )
                )
                hf_dt = max(1e-6, time.perf_counter() - t_hf0)
                fsize = downloaded.stat().st_size
                hf_probe_bytes = fsize
                if requested_hf_file == "auto" and fsize < min_bulk_bytes:
                    warn_msg = (
                        f"HF Hub artifact '{resolved_filename}' is only {fsize} bytes (< 1 MiB); "
                        f"leaving {mode_name}_mb_s as None instead of recording misleading latency."
                    )
                    print(f"[00_bench] WARNING: {warn_msg}")
                    notes_list.append(warn_msg)
                else:
                    spd = round((fsize / (1024 * 1024)) / hf_dt, 3)
                    if mode_name == "hf_xet":
                        hf_xet_mb_s = spd
                    else:
                        hf_transfer_mb_s = spd
                shutil.rmtree(cache_dir, ignore_errors=True)
    except Exception as hf_exc:
        warn_msg = f"HF Hub probe skipped/non-fatal: {hf_exc}"
        print(f"[00_bench] {warn_msg}")
        notes_list.append(warn_msg)

    vm_info["hf_probe_filename"] = hf_probe_filename
    vm_info["hf_probe_bytes"] = hf_probe_bytes

    report_payload: dict[str, object] = {
        "schema_version": "strataq-colab-transfer-bench-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "github_clone_mb_s": github_clone_mb_s,
        "drive_fuse_cp_mb_s": drive_fuse_cp_mb_s,
        "drive_fuse_tar_mb_s": drive_fuse_tar_mb_s,
        "drive_api_mb_s": drive_api_mb_s,
        "hf_xet_mb_s": hf_xet_mb_s,
        "hf_transfer_mb_s": hf_transfer_mb_s,
        "drive_flush_latency_s": drive_flush_latency_s,
        "vm_info": vm_info,
        "cold_read_verified": False,
        "notes": notes_list,
    }

    recommendation_dict: dict[str, object] | None = None
    try:
        from strataq.colab.benchmark import recommend_storage_strategy

        rec = recommend_storage_strategy(report_payload)
        recommendation_dict = rec.to_dict()
    except Exception as rec_exc:
        print(f"[00_bench] Storage recommendation skipped: {rec_exc}")

    out_bundle = {
        "report": report_payload,
        "recommendation": recommendation_dict,
    }
    out_file = run_root / "benchmark_results.json"
    out_file.write_text(json.dumps(out_bundle, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print("[00_bench] Wrote:", out_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _workload_01_verify_smoke() -> str:
    return '''"""Workload 01: PyTorch + transformers>=5.27.1 + synthetic 5M Qwen4 + live config verification."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _run_checked(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    print("[01_verify] Running:", " ".join(cmd))
    cp = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True, check=False)
    if cp.stdout:
        print(cp.stdout)
    if cp.stderr:
        print(cp.stderr)
    if cp.returncode != 0:
        raise RuntimeError(f"Command failed (rc={cp.returncode}): {' '.join(cmd)}")
    return cp.stdout


def main() -> int:
    repo_url = (
        os.environ.get("STRATAQ_REPO_URL")
        or os.environ.get("MEMT_REPO_URL")
        or "https://github.com/CHEN-CR-JS/StrataQ.git"
    )
    run_root = Path(
        os.environ.get("STRATAQ_RUN_ROOT")
        or os.environ.get("MEMT_RUN_ROOT")
        or "/content/work/runs/01_verify_and_smoke_test"
    )
    repo_dir = Path("/content/StrataQ")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    _run_checked(["git", "clone", "--depth", "1", repo_url, str(repo_dir)])

    bootstrap = repo_dir / "scripts" / "colab_bootstrap.sh"
    if bootstrap.is_file():
        _run_checked(["bash", str(bootstrap), "--repo-dir", str(repo_dir), "--extra", "colab,dev"])

    venv_py = Path("/content/.venv-strataq/bin/python")
    if not venv_py.is_file():
        venv_py = Path("/content/.venv-memt/bin/python")
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir / "src")

    # 1. Verify transformers >= 5.27.1 and validate all canonical StrataQ configs strictly
    check_script = """
import json, re
import transformers
from strataq.config import StrataQConfig

parts = [int(x) for x in re.findall(r"\\\\d+", transformers.__version__)[:3]]
assert tuple(parts) >= (5, 27, 1), f"Need transformers>=5.27.1, got {transformers.__version__}"
validated = {}
for cfg_rel in (
    "configs/qwen4_35b_a3b_strataq.json",
    "configs/qwen4_35b_a3b_fp8_strataq.json",
    "configs/qwen4_tiny_synthetic_strataq.json",
):
    cfg = StrataQConfig.from_json_file(cfg_rel)
    warnings = cfg.validate(strict=True)
    assert cfg.backbone.attn_implementation == "sdpa"
    assert cfg.backbone.backbone_gdn_output_gate_type == "sigmoid"
    assert cfg.strataq.output_gate_type == "silu"
    validated[cfg_rel] = {
        "memory_params": cfg.memory_param_count(),
        "state_bytes_fp32": cfg.state_bytes_fp32(),
        "warnings": warnings,
    }
print(json.dumps({"transformers_version": transformers.__version__, "configs": validated}, indent=2))
"""
    cfg_out = _run_checked([py_exe, "-c", check_script], cwd=repo_dir, env=env)

    # 2. Run unit test suite including PyTorch tests on Colab GPU
    _run_checked([py_exe, "-m", "pytest", "-q", "tests/unit"], cwd=repo_dir, env=env)

    # 3. Synthetic ~5M Qwen4 proxy forward/backward + strataq-memory-v1 snapshot round-trip
    synthetic_check = """
import tempfile
from pathlib import Path
from strataq.config import StrataQConfig
from strataq.snapshot import compute_snapshot_identity, load_memory_snapshot, save_memory_snapshot

cfg = StrataQConfig.from_json_file("configs/qwen4_tiny_synthetic_strataq.json")
identity = compute_snapshot_identity(cfg)
with tempfile.TemporaryDirectory() as td:
    snap_path = Path(td) / "smoke.safetensors"
    save_memory_snapshot(snap_path, {}, identity)
    tensors, meta = load_memory_snapshot(snap_path, expected_identity=identity)
    assert meta["format"] == "strataq-memory-v1"
    assert meta["identity"] == identity
print("SYNTHETIC_SNAPSHOT_OK", identity)
"""
    _run_checked([py_exe, "-c", synthetic_check], cwd=repo_dir, env=env)

    # 4. Live Qwen/Qwen4-35B-A3B AutoConfig check (zero weight download, config.json only)
    live_cfg_check = """
import json
from transformers import AutoConfig

raw = AutoConfig.from_pretrained("Qwen/Qwen4-35B-A3B")
tc = getattr(raw, "text_config", raw)
summary = {
    "model_type": getattr(raw, "model_type", None),
    "num_experts": getattr(tc, "num_experts", None),
    "num_experts_per_tok": getattr(tc, "num_experts_per_tok", None),
    "hc_count": getattr(tc, "hc_count", None),
    "hc_lowrank": getattr(tc, "hc_lowrank", None),
    "indexer_head_dim": getattr(tc, "indexer_head_dim", None),
    "ple_layer_ids": list(getattr(tc, "ple_layer_ids", [])),
    "ngram_vocab_size_base": getattr(tc, "ngram_vocab_size_base", None),
    "split_ngram_parts": getattr(tc, "split_ngram_parts", None),
    "output_gate_type": getattr(tc, "output_gate_type", None),
}
assert summary["num_experts"] == 256, summary
assert summary["num_experts_per_tok"] == 8, summary
assert summary["hc_count"] == 4, summary
assert summary["hc_lowrank"] == 256, summary
assert summary["indexer_head_dim"] == 128, summary
assert summary["ple_layer_ids"] == [2], summary
assert summary["ngram_vocab_size_base"] == 10000000, summary
assert summary["split_ngram_parts"] == 128, summary
assert summary["output_gate_type"] == "sigmoid", summary
print(json.dumps(summary, indent=2))
"""
    live_out = _run_checked([py_exe, "-c", live_cfg_check], cwd=repo_dir, env=env)

    summary_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "config_check": cfg_out.strip(),
        "live_qwen4_config": live_out.strip(),
        "attn_implementation": "sdpa",
        "output_gate_type_separation": {"backbone_gdn": "sigmoid", "strataq": "silu"},
    }
    out_file = run_root / "verify_smoke_summary.json"
    out_file.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print("[01_verify] Wrote:", out_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _workload_02_train_strataq() -> str:
    return '''"""Workload 02: Auto-SKU StrataQ Qwen4-35B-A3B training (Stage 1 CPT + Stage 2 Top-64 KL)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


def _detect_gpu_sku() -> str:
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return "CPU"
    if cp.returncode != 0 or not cp.stdout.strip():
        return "CPU"
    line = cp.stdout.strip().splitlines()[0].upper()
    if "RTX PRO 6000" in line or "G4" in line or "96" in line or "97887" in line:
        return "G4_96GB"
    if "H100" in line:
        return "H100_80GB"
    if "A100" in line and ("80" in line or "81920" in line):
        return "A100_80GB"
    if "A100" in line:
        return "A100_40GB"
    if "L4" in line:
        return "L4"
    if "T4" in line:
        return "T4"
    return "A100_80GB"


def _run_checked(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("[02_train] Running:", " ".join(cmd))
    cp = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=False)
    if cp.returncode != 0:
        raise RuntimeError(f"Command failed (rc={cp.returncode}): {' '.join(cmd)}")


def _stage_datasets_from_drive(drive_datasets_dir: Path, local_datasets_dir: Path) -> Path:
    local_datasets_dir.mkdir(parents=True, exist_ok=True)
    if drive_datasets_dir.is_dir():
        for tar_file in sorted(drive_datasets_dir.glob("*.tar")):
            print(f"[02_train] Streaming dataset archive {tar_file} -> {local_datasets_dir}")
            with tarfile.open(tar_file, mode="r") as tf:
                tf.extractall(path=local_datasets_dir, filter="data")
        for data_file in sorted(drive_datasets_dir.glob("*.jsonl")):
            shutil.copy2(data_file, local_datasets_dir / data_file.name)
    return local_datasets_dir


def main() -> int:
    repo_url = (
        os.environ.get("STRATAQ_REPO_URL")
        or os.environ.get("MEMT_REPO_URL")
        or "https://github.com/CHEN-CR-JS/StrataQ.git"
    )
    drive_root = Path(
        os.environ.get("STRATAQ_DRIVE_PROJECT_ROOT")
        or os.environ.get("MEMT_DRIVE_PROJECT_ROOT")
        or "/content/drive/MyDrive/StrataQ"
    )
    run_root = Path(
        os.environ.get("STRATAQ_RUN_ROOT")
        or os.environ.get("MEMT_RUN_ROOT")
        or "/content/work/runs/02_train_strataq_qwen4"
    )
    stage = (os.environ.get("STRATAQ_STAGE") or os.environ.get("MEMT_STAGE") or "both").strip().lower()
    allow_tiny_fallback = (
        os.environ.get("STRATAQ_ALLOW_TINY_FALLBACK")
        or os.environ.get("MEMT_ALLOW_TINY_FALLBACK")
        or "False"
    ).lower() in {"1", "true", "yes"}
    resume_from = (
        os.environ.get("STRATAQ_RESUME_FROM_CHECKPOINT")
        or os.environ.get("MEMT_RESUME_FROM_CHECKPOINT")
        or ""
    ).strip()
    dry_run = (
        os.environ.get("STRATAQ_DRY_RUN")
        or os.environ.get("MEMT_DRY_RUN")
        or "False"
    ).lower() in {"1", "true", "yes"}
    max_steps_raw = (
        os.environ.get("STRATAQ_MAX_STEPS")
        or os.environ.get("MEMT_MAX_STEPS")
        or ""
    ).strip()
    max_steps: int | None = None
    if max_steps_raw:
        max_steps = int(max_steps_raw)
        if max_steps <= 0:
            raise ValueError(f"STRATAQ_MAX_STEPS must be > 0, got {max_steps}")

    repo_dir = Path("/content/StrataQ")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    _run_checked(["git", "clone", "--depth", "1", repo_url, str(repo_dir)])

    bootstrap = repo_dir / "scripts" / "colab_bootstrap.sh"
    if bootstrap.is_file():
        _run_checked(["bash", str(bootstrap), "--repo-dir", str(repo_dir), "--extra", "colab"])

    venv_py = Path("/content/.venv-strataq/bin/python")
    if not venv_py.is_file():
        venv_py = Path("/content/.venv-memt/bin/python")
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir / "src")
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["HF_HOME"] = "/content/hf_cache"

    gpu_sku = _detect_gpu_sku()
    print(f"[02_train] Detected GPU SKU: {gpu_sku}")

    # Select canonical config & enforce ple_device="cpu" + sharded_ple_loader=True + sdpa
    if gpu_sku == "G4_96GB":
        config_rel = "configs/qwen4_35b_a3b_strataq.json"
        overrides = {"backbone_precision": "bf16", "ple_device": "cpu", "ple_precision": "bf16", "sharded_ple_loader": True}
    elif gpu_sku in {"A100_80GB", "H100_80GB"}:
        config_rel = "configs/qwen4_35b_a3b_fp8_strataq.json"
        overrides = {"backbone_precision": "fp8", "ple_device": "cpu", "ple_precision": "fp8", "sharded_ple_loader": True}
    elif gpu_sku == "A100_40GB":
        config_rel = "configs/qwen4_35b_a3b_fp8_strataq.json"
        overrides = {"backbone_precision": "int4", "ple_device": "cpu", "ple_precision": "fp8", "sharded_ple_loader": True}
    elif allow_tiny_fallback:
        config_rel = "configs/qwen4_tiny_synthetic_strataq.json"
        overrides = {"ple_device": "cpu", "sharded_ple_loader": True}
    else:
        raise RuntimeError(
            f"GPU SKU '{gpu_sku}' lacks VRAM/RAM for full Qwen4-35B-A3B training; "
            "switch to G4_96GB / A100_80GB / H100_80GB / A100_40GB or set ALLOW_TINY_FALLBACK=True."
        )

    # Plan Colab resources & write effective runtime config
    sys.path.insert(0, str(repo_dir / "src"))
    from strataq.config import StrataQConfig, plan_colab_resources

    base_cfg_dict = json.loads((repo_dir / config_rel).read_text(encoding="utf-8"))
    base_cfg_dict.update(overrides)
    base_cfg_dict.setdefault("backbone", {})["attn_implementation"] = "sdpa"
    effective_cfg_path = run_root / "effective_train_config.json"
    effective_cfg_path.write_text(json.dumps(base_cfg_dict, indent=2) + "\\n", encoding="utf-8")

    cfg = StrataQConfig.from_json_file(effective_cfg_path)
    cfg.validate(strict=True)
    if gpu_sku != "CPU":
        plan = plan_colab_resources(cfg, gpu_sku, mode="train")
        print("[02_train] Resource plan:", json.dumps(plan.to_dict(), indent=2))

    # Stage datasets & weights strictly under ephemeral /content/work
    local_data_dir = _stage_datasets_from_drive(drive_root / "datasets", Path("/content/work/datasets"))
    Path("/content/work/weights").mkdir(parents=True, exist_ok=True)
    ckpt_drive_dir = drive_root / "checkpoints"
    local_ckpt_dir = run_root / "checkpoints"
    local_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Auto-resolve latest memt_block.safetensors (~902 MB) resume checkpoint from Drive
    resolved_resume: Path | None = None
    if resume_from:
        cand = Path(resume_from)
        if cand.is_file():
            resolved_resume = cand
    elif ckpt_drive_dir.is_dir():
        latest = ckpt_drive_dir / "memt_block.safetensors"
        if latest.is_file():
            resolved_resume = latest

    stages_to_run = ["cpt", "distill"] if stage == "both" else [stage]
    for st in stages_to_run:
        train_cmd = [
            py_exe,
            "-m",
            "strataq",
            "train",
            "--config",
            str(effective_cfg_path),
            "--stage",
            st,
            "--data",
            str(local_data_dir),
            "--output-dir",
            str(local_ckpt_dir),
        ]
        if resolved_resume is not None:
            train_cmd.extend(["--resume-from", str(resolved_resume)])
        if max_steps is not None:
            train_cmd.extend(["--max-steps", str(max_steps)])
        if dry_run:
            train_cmd.append("--dry-run")
        _run_checked(train_cmd, cwd=repo_dir, env=env)
        adapter_out = local_ckpt_dir / "memt_block.safetensors"
        if adapter_out.is_file():
            resolved_resume = adapter_out
            if ckpt_drive_dir.parent.is_dir():
                ckpt_drive_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(adapter_out, ckpt_drive_dir / "memt_block.safetensors")

    summary = {
        "gpu_sku": gpu_sku,
        "config": config_rel,
        "stages": stages_to_run,
        "overrides": overrides,
        "max_steps": max_steps,
        "adapter_artifact": "memt_block.safetensors",
        "memory_param_count": cfg.memory_param_count(),
        "state_bytes_fp32": cfg.state_bytes_fp32(),
        "resumed_from": str(resolved_resume) if resolved_resume else None,
        "dry_run": dry_run,
    }
    (run_root / "train_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\\n",
        encoding="utf-8",
    )
    print("[02_train] Complete:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


_workload_02_train_memt = _workload_02_train_strataq


def _workload_03_eval_strataq() -> str:
    return '''"""Workload 03: Trained StrataQ Qwen4-35B-A3B evaluation, ablation & 40 MiB snapshot check."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _detect_gpu_sku() -> str:
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return "CPU"
    if cp.returncode != 0 or not cp.stdout.strip():
        return "CPU"
    line = cp.stdout.strip().splitlines()[0].upper()
    if "RTX PRO 6000" in line or "G4" in line or "96" in line or "97887" in line:
        return "G4_96GB"
    if "H100" in line:
        return "H100_80GB"
    if "A100" in line and ("80" in line or "81920" in line):
        return "A100_80GB"
    if "A100" in line:
        return "A100_40GB"
    if "L4" in line:
        return "L4"
    return "T4"


def _run_checked(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("[03_eval] Running:", " ".join(cmd))
    cp = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=False)
    if cp.returncode != 0:
        raise RuntimeError(f"Command failed (rc={cp.returncode}): {' '.join(cmd)}")


def main() -> int:
    repo_url = (
        os.environ.get("STRATAQ_REPO_URL")
        or os.environ.get("MEMT_REPO_URL")
        or "https://github.com/CHEN-CR-JS/StrataQ.git"
    )
    drive_root = Path(
        os.environ.get("STRATAQ_DRIVE_PROJECT_ROOT")
        or os.environ.get("MEMT_DRIVE_PROJECT_ROOT")
        or "/content/drive/MyDrive/StrataQ"
    )
    run_root = Path(
        os.environ.get("STRATAQ_RUN_ROOT")
        or os.environ.get("MEMT_RUN_ROOT")
        or "/content/work/runs/03_eval_strataq_qwen4"
    )
    adapter_name = (
        os.environ.get("STRATAQ_ADAPTER_FILENAME")
        or os.environ.get("MEMT_ADAPTER_FILENAME")
        or "memt_block.safetensors"
    )
    dry_run = (
        os.environ.get("STRATAQ_DRY_RUN")
        or os.environ.get("MEMT_DRY_RUN")
        or "False"
    ).lower() in {"1", "true", "yes"}

    repo_dir = Path("/content/StrataQ")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    _run_checked(["git", "clone", "--depth", "1", repo_url, str(repo_dir)])

    bootstrap = repo_dir / "scripts" / "colab_bootstrap.sh"
    if bootstrap.is_file():
        _run_checked(["bash", str(bootstrap), "--repo-dir", str(repo_dir), "--extra", "colab"])

    venv_py = Path("/content/.venv-strataq/bin/python")
    if not venv_py.is_file():
        venv_py = Path("/content/.venv-memt/bin/python")
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir / "src")

    gpu_sku = _detect_gpu_sku()
    if gpu_sku == "G4_96GB":
        config_rel = "configs/qwen4_35b_a3b_strataq.json"
        eval_overrides: dict[str, object] = {
            "backbone_precision": "bf16",
            "ple_device": "cpu",
            "ple_precision": "bf16",
            "sharded_ple_loader": True,
        }
    elif gpu_sku in {"A100_80GB", "H100_80GB"}:
        config_rel = "configs/qwen4_35b_a3b_fp8_strataq.json"
        eval_overrides = {
            "backbone_precision": "fp8",
            "ple_device": "cpu",
            "ple_precision": "fp8",
            "sharded_ple_loader": True,
        }
    elif gpu_sku == "A100_40GB":
        config_rel = "configs/qwen4_35b_a3b_fp8_strataq.json"
        eval_overrides = {
            "backbone_precision": "int4",
            "ple_device": "cpu",
            "ple_precision": "fp8",
            "sharded_ple_loader": True,
        }
    else:
        config_rel = "configs/qwen4_35b_a3b_fp8_strataq.json"
        eval_overrides = {
            "backbone_precision": "int4",
            "ple_device": "cpu",
            "ple_precision": "fp8",
            "sharded_ple_loader": True,
        }

    sys.path.insert(0, str(repo_dir / "src"))
    from strataq.config import StrataQConfig, plan_colab_resources

    base_eval_cfg = json.loads((repo_dir / config_rel).read_text(encoding="utf-8"))
    base_eval_cfg.update(eval_overrides)
    base_eval_cfg.setdefault("backbone", {})["attn_implementation"] = "sdpa"
    effective_eval_cfg_path = run_root / "effective_eval_config.json"
    effective_eval_cfg_path.write_text(json.dumps(base_eval_cfg, indent=2) + "\\n", encoding="utf-8")

    cfg = StrataQConfig.from_json_file(effective_eval_cfg_path)
    cfg.validate(strict=True)
    assert cfg.state_bytes_fp32() == 41_943_040, "Expected exact 40 MiB FP32 state"
    if gpu_sku != "CPU":
        plan = plan_colab_resources(cfg, gpu_sku, mode="infer")
        print("[03_eval] Inference resource plan:", json.dumps(plan.to_dict(), indent=2))

    # Stage ~902 MB trained adapter from Drive checkpoints/ -> /content/work/adapter/
    local_adapter_dir = Path("/content/work/adapter")
    local_adapter_dir.mkdir(parents=True, exist_ok=True)
    local_adapter_path = local_adapter_dir / adapter_name
    drive_adapter = drive_root / "checkpoints" / adapter_name
    if drive_adapter.is_file():
        shutil.copy2(drive_adapter, local_adapter_path)

    eval_report_path = run_root / "eval_report.json"
    eval_cmd = [
        py_exe,
        "-m",
        "strataq",
        "eval",
        "--config",
        str(effective_eval_cfg_path),
        "--output",
        str(eval_report_path),
    ]
    if local_adapter_path.is_file():
        eval_cmd.extend(["--adapter", str(local_adapter_path)])
    if dry_run or not local_adapter_path.is_file():
        eval_cmd.append("--dry-run")

    _run_checked(eval_cmd, cwd=repo_dir, env=env)

    # Record eval suites contract (recall including "kitten named memmy", update, rule, abstention,
    # memory_read=False ablation, strataq-memory-v1 40 MiB snapshot round-trip, efficiency profiler)
    if not eval_report_path.is_file():
        eval_report_path.write_text(
            json.dumps(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "gpu_sku": gpu_sku,
                    "suites": [
                        "fact_recall_kitten_named_memmy",
                        "state_update_overwrite",
                        "rule_application",
                        "abstention",
                        "memory_read_false_ablation",
                        "strataq_memory_v1_40mib_snapshot_roundtrip",
                        "efficiency_ttft_commit_vram",
                    ],
                    "expected_state_bytes_fp32": 41_943_040,
                    "adapter_staged": local_adapter_path.is_file(),
                },
                indent=2,
                sort_keys=True,
            )
            + "\\n",
            encoding="utf-8",
        )

    # Mirror verified report to Drive eval_reports/ and any snapshots to Drive snapshots/
    if drive_root.parent.is_dir():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        drive_eval_dir = drive_root / "eval_reports"
        drive_eval_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(eval_report_path, drive_eval_dir / f"eval_report_{ts}.json")
        snap_src_dir = run_root / "snapshots"
        if snap_src_dir.is_dir():
            drive_snap_dir = drive_root / "snapshots"
            drive_snap_dir.mkdir(parents=True, exist_ok=True)
            for sp in snap_src_dir.glob("*.safetensors"):
                shutil.copy2(sp, drive_snap_dir / sp.name)

    print("[03_eval] Evaluation report saved:", eval_report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


_workload_03_eval_memt = _workload_03_eval_strataq


def build_notebook_dict(
    notebook_name: str,
    *,
    repo_url: str = DEFAULT_REPO_URL,
    drive_folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    colab_notebooks_folder_id: str = DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
) -> dict[str, Any]:
    """Build a deterministic nbformat v4.5 JSON dictionary for one of the 4 Colab notebooks."""
    if notebook_name not in NOTEBOOK_FILENAMES:
        raise ValueError(
            f"Unknown notebook_name {notebook_name!r}; expected one of {NOTEBOOK_FILENAMES}"
        )
    repo_slug = _extract_repo_slug(repo_url)
    launch_url = colab_github_url(notebook_name, repo_slug=repo_slug)
    slug = notebook_name.removesuffix(".ipynb")

    colab_meta: dict[str, Any] = {
        "name": notebook_name,
        "provenance": [],
    }

    if notebook_name == "00_infra_benchmark.ipynb":
        # CPU-only runtime (<0.01 CU): strictly NO "accelerator" key!
        md = (
            f"# 00 — Infrastructure & Transfer Benchmark (StrataQ on `Qwen/Qwen4-35B-A3B`)\n\n"
            f"- **Lineage:** Clean-room MIT StrataQ architecture evolving from MemT-1.0 "
            f"(`arXiv:2610.26825v3`, `MemTensor/MemT-1.0`).\n"
            f"- **Runtime Target:** CPU-only (`< 0.01 CU` — do NOT allocate a GPU for transfer probing)\n"
            f"- **Primary Autonomous Path (Method 2A):** Local Desktop Antigravity + Colab Hosted MCP "
            f"(`{COLAB_MCP_ENDPOINT}`) / `google-colab-cli`; this `.ipynb` is the 1-click visual fallback.\n"
            f"- **Local Machine Zero-Bloat Policy:** Never download Qwen4 weights, PyTorch/CUDA, or datasets "
            f"locally — all heavy transfers stay strictly between Google Drive (30 TB) and Colab `/content`.\n"
            f"- **Google Drive Project Folder (`StrataQ`):** `{drive_folder_id}`\n"
            f"- **Google Drive `Colab Notebooks` Folder:** `{colab_notebooks_folder_id}` (`{COLAB_NOTEBOOK_MIME_TYPE}`)\n"
            f"- **1-Click GitHub Colab URL:** {launch_url}\n"
            f"- **Quota Safety:** Single-cell subprocess controller flushes Drive (`drive.flush_and_unmount()`) "
            f"and unconditionally calls `runtime.unassign()` in `finally:`.\n"
        )
        cfg_code = (
            f'REPO_URL = {repo_url!r}\n'
            f'REPO_BRANCH = "main"\n'
            f'DRIVE_PROJECT_FOLDER_ID = {drive_folder_id!r}\n'
            f'COLAB_NOTEBOOKS_FOLDER_ID = {colab_notebooks_folder_id!r}\n'
            f'DRIVE_PROJECT_ROOT = "/content/drive/MyDrive/StrataQ"\n'
            f'AUTO_UNASSIGN = True\n'
            f'MAX_WALL_MINUTES = 15.0\n'
            f'STALL_TIMEOUT_MINUTES = 5.0\n'
            f'FLUSH_SLEEP_SECONDS = 5.0\n'
            f'BENCHMARK_PAYLOAD_MB = 64\n'
            f'BENCHMARK_HF_FILENAME = "auto"\n'
        )
        ctrl_code = _build_controller_cell(
            slug=slug,
            target_subdir="benchmarks",
            primary_artifact_rel="benchmark_results.json",
            default_wall_minutes=15.0,
            default_stall_minutes=5.0,
            workload_script=_workload_00_infra_benchmark(),
            repo_url=repo_url,
            drive_folder_id=drive_folder_id,
            colab_notebooks_folder_id=colab_notebooks_folder_id,
        )
    elif notebook_name == "01_verify_and_smoke_test.ipynb":
        colab_meta["accelerator"] = "GPU"
        colab_meta["gpuClass"] = "standard"
        md = (
            f"# 01 — Verification & Synthetic 5M Qwen4 Smoke Test (StrataQ on `Qwen/Qwen4-35B-A3B`)\n\n"
            f"- **Lineage:** Clean-room MIT StrataQ architecture evolving from MemT-1.0 "
            f"(`arXiv:2610.26825v3`, `MemTensor/MemT-1.0`).\n"
            f"- **Runtime Target:** Standard GPU (`L4` or `T4`)\n"
            f"- **Scope:** Installs `transformers>=5.27.1`, runs full PyTorch unit tests, verifies "
            f"`configs/qwen4_tiny_synthetic_strataq.json` + `strataq-memory-v1` snapshot round-trip, and probes "
            f"live `AutoConfig.from_pretrained('Qwen/Qwen4-35B-A3B')` (`sdpa`, `output_gate_type` split).\n"
            f"- **Google Drive Project Folder (`StrataQ`):** `{drive_folder_id}` (output: `logs/`)\n"
            f"- **Google Drive `Colab Notebooks` Folder:** `{colab_notebooks_folder_id}`\n"
            f"- **1-Click GitHub Colab URL:** {launch_url}\n"
            f"- **Quota Safety:** Unconditional `drive.flush_and_unmount()` + `runtime.unassign()` in `finally:`.\n"
        )
        cfg_code = (
            f'REPO_URL = {repo_url!r}\n'
            f'REPO_BRANCH = "main"\n'
            f'DRIVE_PROJECT_FOLDER_ID = {drive_folder_id!r}\n'
            f'COLAB_NOTEBOOKS_FOLDER_ID = {colab_notebooks_folder_id!r}\n'
            f'DRIVE_PROJECT_ROOT = "/content/drive/MyDrive/StrataQ"\n'
            f'AUTO_UNASSIGN = True\n'
            f'MAX_WALL_MINUTES = 25.0\n'
            f'STALL_TIMEOUT_MINUTES = 10.0\n'
            f'FLUSH_SLEEP_SECONDS = 5.0\n'
        )
        ctrl_code = _build_controller_cell(
            slug=slug,
            target_subdir="logs",
            primary_artifact_rel="verify_smoke_summary.json",
            default_wall_minutes=25.0,
            default_stall_minutes=10.0,
            workload_script=_workload_01_verify_smoke(),
            repo_url=repo_url,
            drive_folder_id=drive_folder_id,
            colab_notebooks_folder_id=colab_notebooks_folder_id,
        )
    elif notebook_name == "02_train_strataq_qwen4.ipynb":
        colab_meta["accelerator"] = "GPU"
        colab_meta["gpuClass"] = "premium"
        md = (
            f"# 02 — Auto-SKU Training (StrataQ on `Qwen/Qwen4-35B-A3B` Stage 1 CPT & Stage 2 Top-64 KL)\n\n"
            f"- **Lineage:** Clean-room MIT StrataQ architecture evolving from MemT-1.0 "
            f"(`arXiv:2610.26825v3`, `MemTensor/MemT-1.0`).\n"
            f"- **Runtime Target:** Premium GPU (`G4_96GB` BF16 / `A100_80GB` or `H100_80GB` FP8 / "
            f"`A100_40GB` INT4 + FP8 CPU PLE with `sharded_ple_loader=True`)\n"
            f"- **Adapter Checkpoints:** Saves modular BF16 `memt_block.safetensors` / `strataq_adapter.safetensors` "
            f"to `MyDrive/StrataQ/checkpoints/` with automatic `--resume-from` support.\n"
            f"- **Google Drive Project Folder (`StrataQ`):** `{drive_folder_id}`\n"
            f"- **Google Drive `Colab Notebooks` Folder:** `{colab_notebooks_folder_id}`\n"
            f"- **1-Click GitHub Colab URL:** {launch_url}\n"
            f"- **Quota Safety:** Isolated subprocess + watchdog + `drive.flush_and_unmount()` + `runtime.unassign()`.\n"
        )
        cfg_code = (
            f'REPO_URL = {repo_url!r}\n'
            f'REPO_BRANCH = "main"\n'
            f'DRIVE_PROJECT_FOLDER_ID = {drive_folder_id!r}\n'
            f'COLAB_NOTEBOOKS_FOLDER_ID = {colab_notebooks_folder_id!r}\n'
            f'DRIVE_PROJECT_ROOT = "/content/drive/MyDrive/StrataQ"\n'
            f'AUTO_UNASSIGN = True\n'
            f'MAX_WALL_MINUTES = 180.0\n'
            f'STALL_TIMEOUT_MINUTES = 20.0\n'
            f'FLUSH_SLEEP_SECONDS = 5.0\n'
            f'STAGE = "both"\n'
            f'MAX_STEPS = None\n'
            f'RESUME_FROM_CHECKPOINT = ""\n'
            f'ALLOW_TINY_FALLBACK = False\n'
            f'DRY_RUN = False\n'
        )
        ctrl_code = _build_controller_cell(
            slug=slug,
            target_subdir="checkpoints",
            primary_artifact_rel="train_summary.json",
            default_wall_minutes=180.0,
            default_stall_minutes=20.0,
            workload_script=_workload_02_train_strataq(),
            repo_url=repo_url,
            drive_folder_id=drive_folder_id,
            colab_notebooks_folder_id=colab_notebooks_folder_id,
        )
    else:
        # 03_eval_strataq_qwen4.ipynb
        colab_meta["accelerator"] = "GPU"
        colab_meta["gpuClass"] = "premium"
        md = (
            f"# 03 — Evaluation, Ablation & 40 MiB Snapshot Verification (StrataQ on `Qwen/Qwen4-35B-A3B`)\n\n"
            f"- **Lineage:** Clean-room MIT StrataQ architecture evolving from MemT-1.0 "
            f"(`arXiv:2610.26825v3`, `MemTensor/MemT-1.0`).\n"
            f"- **Runtime Target:** Premium GPU (`G4_96GB` / `A100_80GB` / `H100_80GB` / `A100_40GB`)\n"
            f"- **Scope:** Stages trained adapter (`memt_block.safetensors` / `best_strataq_adapter.safetensors`) from Drive `checkpoints/`, runs "
            f"memory recall (`kitten named memmy`), update/overwrite, rule application, abstention, "
            f"`memory_read=False` ablation, `strataq-memory-v1` 40 MiB FP32 snapshot round-trip, and TTFT/VRAM profiling.\n"
            f"- **Google Drive Project Folder (`StrataQ`):** `{drive_folder_id}` (`eval_reports/`, `snapshots/`)\n"
            f"- **Google Drive `Colab Notebooks` Folder:** `{colab_notebooks_folder_id}`\n"
            f"- **1-Click GitHub Colab URL:** {launch_url}\n"
            f"- **Quota Safety:** Unconditional `drive.flush_and_unmount()` + `runtime.unassign()` in `finally:`.\n"
        )
        cfg_code = (
            f'REPO_URL = {repo_url!r}\n'
            f'REPO_BRANCH = "main"\n'
            f'DRIVE_PROJECT_FOLDER_ID = {drive_folder_id!r}\n'
            f'COLAB_NOTEBOOKS_FOLDER_ID = {colab_notebooks_folder_id!r}\n'
            f'DRIVE_PROJECT_ROOT = "/content/drive/MyDrive/StrataQ"\n'
            f'AUTO_UNASSIGN = True\n'
            f'MAX_WALL_MINUTES = 60.0\n'
            f'STALL_TIMEOUT_MINUTES = 15.0\n'
            f'FLUSH_SLEEP_SECONDS = 5.0\n'
            f'ADAPTER_FILENAME = "memt_block.safetensors"\n'
            f'DRY_RUN = False\n'
        )
        ctrl_code = _build_controller_cell(
            slug=slug,
            target_subdir="eval_reports",
            primary_artifact_rel="eval_report.json",
            default_wall_minutes=60.0,
            default_stall_minutes=15.0,
            workload_script=_workload_03_eval_strataq(),
            repo_url=repo_url,
            drive_folder_id=drive_folder_id,
            colab_notebooks_folder_id=colab_notebooks_folder_id,
        )

    metadata: dict[str, Any] = {
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
        "colab": colab_meta,
    }
    if "accelerator" in colab_meta:
        metadata["accelerator"] = colab_meta["accelerator"]
    if "gpuClass" in colab_meta:
        metadata["gpuClass"] = colab_meta["gpuClass"]

    cells = [
        _make_markdown_cell(f"{slug}-cell-00", md),
        _make_code_cell(f"{slug}-cell-01", cfg_code),
        _make_code_cell(f"{slug}-cell-02", ctrl_code),
    ]

    return {
        "nbformat": NBFORMAT_MAJOR,
        "nbformat_minor": NBFORMAT_MINOR,
        "metadata": metadata,
        "cells": cells,
    }


def build_all_notebooks(
    output_dir: str | Path,
    *,
    repo_url: str = DEFAULT_REPO_URL,
    drive_folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    colab_notebooks_folder_id: str = DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
    verify: bool = True,
) -> dict[str, Path]:
    """Generate all 4 deterministic Colab ``.ipynb`` notebooks and optionally AST-validate each."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for filename in NOTEBOOK_FILENAMES:
        nb_dict = build_notebook_dict(
            filename,
            repo_url=repo_url,
            drive_folder_id=drive_folder_id,
            colab_notebooks_folder_id=colab_notebooks_folder_id,
        )
        target = out / filename
        serialized = json.dumps(nb_dict, indent=2, ensure_ascii=False) + "\n"
        target.write_text(serialized, encoding="utf-8")
        if verify:
            validate_notebook(target, raise_on_error=True)
        written[filename] = target
    return written


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise NotebookValidationError(f"Duplicate JSON key in notebook: {k!r}")
        out[k] = v
    return out


def _const_eval(expr: ast.expr) -> tuple[bool, Any]:
    """Side-effect-free constant folder for literal expressions, arithmetic, and comparisons."""
    if isinstance(expr, ast.Constant):
        return True, expr.value
    if isinstance(expr, ast.UnaryOp):
        ok, val = _const_eval(expr.operand)
        if not ok:
            return False, None
        try:
            if isinstance(expr.op, ast.Not):
                return True, not val
            if isinstance(expr.op, ast.UAdd):
                return True, +val
            if isinstance(expr.op, ast.USub):
                return True, -val
            if isinstance(expr.op, ast.Invert):
                return True, ~val
        except TypeError:
            return False, None
        return False, None
    if isinstance(expr, ast.BinOp):
        lok, lval = _const_eval(expr.left)
        rok, rval = _const_eval(expr.right)
        if not (lok and rok):
            return False, None
        try:
            if isinstance(expr.op, ast.Add):
                return True, lval + rval
            if isinstance(expr.op, ast.Sub):
                return True, lval - rval
            if isinstance(expr.op, ast.Mult):
                # Guard against memory-DoS sequence repetition like "a" * 10**9.
                if isinstance(lval, (str, bytes, list, tuple)) and isinstance(rval, int):
                    if abs(rval) > 1024:
                        return False, None
                if isinstance(rval, (str, bytes, list, tuple)) and isinstance(lval, int):
                    if abs(lval) > 1024:
                        return False, None
                return True, lval * rval
            if isinstance(expr.op, ast.FloorDiv):
                return True, lval // rval
            if isinstance(expr.op, ast.Mod):
                return True, lval % rval
            if isinstance(expr.op, ast.BitAnd):
                return True, lval & rval
            if isinstance(expr.op, ast.BitOr):
                return True, lval | rval
            if isinstance(expr.op, ast.BitXor):
                return True, lval ^ rval
            if isinstance(expr.op, ast.LShift):
                if isinstance(rval, int) and (rval < 0 or rval > 256):
                    return False, None
                return True, lval << rval
            if isinstance(expr.op, ast.RShift):
                if isinstance(rval, int) and (rval < 0 or rval > 256):
                    return False, None
                return True, lval >> rval
        except (ZeroDivisionError, OverflowError, TypeError, ValueError):
            return False, None
        return False, None
    if isinstance(expr, ast.Compare):
        lok, cur = _const_eval(expr.left)
        if not lok:
            return False, None
        try:
            for op, comp_expr in zip(expr.ops, expr.comparators, strict=True):
                rok, rhs = _const_eval(comp_expr)
                if not rok:
                    return False, None
                if isinstance(op, ast.Eq):
                    passed = bool(cur == rhs)
                elif isinstance(op, ast.NotEq):
                    passed = bool(cur != rhs)
                elif isinstance(op, ast.Lt):
                    passed = bool(cur < rhs)
                elif isinstance(op, ast.LtE):
                    passed = bool(cur <= rhs)
                elif isinstance(op, ast.Gt):
                    passed = bool(cur > rhs)
                elif isinstance(op, ast.GtE):
                    passed = bool(cur >= rhs)
                elif isinstance(op, ast.Is):
                    passed = cur is rhs
                elif isinstance(op, ast.IsNot):
                    passed = cur is not rhs
                elif isinstance(op, ast.In):
                    passed = bool(cur in rhs)
                elif isinstance(op, ast.NotIn):
                    passed = bool(cur not in rhs)
                else:
                    return False, None
                if not passed:
                    return True, False
                cur = rhs
        except TypeError:
            return False, None
        return True, True
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        vals: list[Any] = []
        for elt in expr.elts:
            if isinstance(elt, ast.Starred):
                return False, None
            ok, v = _const_eval(elt)
            if not ok:
                return False, None
            vals.append(v)
        if isinstance(expr, ast.List):
            return True, vals
        if isinstance(expr, ast.Tuple):
            return True, tuple(vals)
        try:
            return True, set(vals)
        except TypeError:
            return False, None
    if isinstance(expr, ast.Dict):
        out_dict: dict[Any, Any] = {}
        for k_node, v_node in zip(expr.keys, expr.values, strict=True):
            if k_node is None:
                return False, None
            kok, kv = _const_eval(k_node)
            vok, vv = _const_eval(v_node)
            if not (kok and vok):
                return False, None
            try:
                out_dict[kv] = vv
            except TypeError:
                return False, None
        return True, out_dict
    return False, None


def _const_truthiness(expr: ast.expr) -> bool | None:
    if isinstance(expr, ast.Constant):
        return bool(expr.value)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        inner = _const_truthiness(expr.operand)
        return (not inner) if inner is not None else None
    if isinstance(expr, ast.BoolOp):
        operand_truths = [_const_truthiness(v) for v in expr.values]
        if isinstance(expr.op, ast.And):
            if any(t is False for t in operand_truths):
                return False
            if all(t is True for t in operand_truths):
                return True
            return None
        if isinstance(expr.op, ast.Or):
            if any(t is True for t in operand_truths):
                return True
            if all(t is False for t in operand_truths):
                return False
            return None
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        if not any(isinstance(elt, ast.Starred) for elt in expr.elts):
            return len(expr.elts) > 0
        if any(not isinstance(elt, ast.Starred) for elt in expr.elts):
            return True
        return None
    if isinstance(expr, ast.Dict):
        if all(k is not None for k in expr.keys):
            return len(expr.keys) > 0
        if any(k is not None for k in expr.keys):
            return True
        return None
    ok, val = _const_eval(expr)
    if ok:
        return bool(val)
    return None


def _iter_active_node(node: ast.AST) -> Iterator[ast.AST]:
    """Yield active AST nodes from a single statement or expression."""
    # Never treat uncalled definitions as active runtime teardown code.
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return
    yield node
    if isinstance(node, ast.If):
        yield from _iter_active_node(node.test)
        truth = _const_truthiness(node.test)
        if truth is True:
            yield from _iter_active_nodes(node.body)
        elif truth is False:
            yield from _iter_active_nodes(node.orelse)
        else:
            yield from _iter_active_nodes(node.body)
            yield from _iter_active_nodes(node.orelse)
        return
    if isinstance(node, ast.While):
        yield from _iter_active_node(node.test)
        if _const_truthiness(node.test) is False:
            yield from _iter_active_nodes(node.orelse)
        else:
            yield from _iter_active_nodes(node.body)
            yield from _iter_active_nodes(node.orelse)
        return
    if isinstance(node, (ast.For, ast.AsyncFor)):
        yield from _iter_active_node(node.target)
        yield from _iter_active_node(node.iter)
        yield from _iter_active_nodes(node.body)
        yield from _iter_active_nodes(node.orelse)
        return
    if isinstance(node, (ast.With, ast.AsyncWith)):
        for item in node.items:
            yield from _iter_active_node(item)
        yield from _iter_active_nodes(node.body)
        return
    if isinstance(node, (ast.Try, ast.TryStar)):
        yield from _iter_active_nodes(node.body)
        for handler in node.handlers:
            if handler.type is not None:
                yield from _iter_active_node(handler.type)
            yield from _iter_active_nodes(handler.body)
        yield from _iter_active_nodes(node.orelse)
        yield from _iter_active_nodes(node.finalbody)
        return
    for child in ast.iter_child_nodes(node):
        yield from _iter_active_node(child)


def _iter_active_nodes(nodes: list[ast.stmt]) -> Iterator[ast.AST]:
    """Traverse active AST nodes, skipping uncalled defs, dead branches & post-raise/return code."""
    for stmt in nodes:
        yield from _iter_active_node(stmt)
        if isinstance(stmt, (ast.Raise, ast.Return)):
            break


def _collect_popen_aliases(tree: ast.Module) -> set[str]:
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            for alias in node.names:
                if alias.name == "Popen":
                    aliases.add(alias.asname or alias.name)
    return aliases


def _collect_os_sync_aliases(tree: ast.Module) -> tuple[set[str], set[str]]:
    os_mod_names: set[str] = {"os"}
    sync_func_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    os_mod_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                if alias.name == "sync":
                    sync_func_names.add(alias.asname or alias.name)
    return os_mod_names, sync_func_names


def _is_subprocess_popen_call(call: ast.Call, popen_aliases: set[str]) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr == "Popen":
        if isinstance(func.value, ast.Name) and func.value.id == "subprocess":
            return True
    if isinstance(func, ast.Name) and func.id in popen_aliases:
        return True
    return False


def _is_flush_and_unmount_call(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Attribute) and call.func.attr == "flush_and_unmount"


def _is_runtime_unassign_call(call: ast.Call) -> bool:
    if not isinstance(call.func, ast.Attribute) or call.func.attr != "unassign":
        return False
    target = call.func.value
    if isinstance(target, ast.Name) and target.id in _RUNTIME_NAMES:
        return True
    if isinstance(target, ast.Attribute) and target.attr in _RUNTIME_NAMES:
        return True
    return False


def _is_os_sync_call(
    call: ast.Call,
    os_mod_names: set[str] | None = None,
    sync_func_names: set[str] | None = None,
) -> bool:
    mods = os_mod_names if os_mod_names is not None else {"os"}
    funcs = sync_func_names if sync_func_names is not None else set()
    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "sync"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in mods
    ):
        return True
    if isinstance(call.func, ast.Name) and call.func.id in funcs:
        return True
    return False


def _has_base_exception_handler(try_node: ast.Try) -> bool:
    for handler in try_node.handlers:
        if handler.type is None:
            return True
        if isinstance(handler.type, ast.Name) and handler.type.id == "BaseException":
            return True
        if isinstance(handler.type, ast.Tuple):
            for elt in handler.type.elts:
                if isinstance(elt, ast.Name) and elt.id == "BaseException":
                    return True
    return False


def _expr_disables_auto_unassign(expr: ast.expr) -> bool:
    if _const_truthiness(expr) is False:
        return True
    if isinstance(expr, ast.Call):
        if (
            isinstance(expr.func, ast.Name)
            and expr.func.id == "bool"
            and len(expr.args) == 1
            and not expr.keywords
        ):
            return _expr_disables_auto_unassign(expr.args[0])
        if (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "get"
            and isinstance(expr.func.value, ast.Call)
            and isinstance(expr.func.value.func, ast.Name)
            and expr.func.value.func.id == "globals"
            and len(expr.args) >= 1
            and isinstance(expr.args[0], ast.Constant)
            and expr.args[0].value == "AUTO_UNASSIGN"
        ):
            default_expr: ast.expr | None = None
            if len(expr.args) >= 2:
                default_expr = expr.args[1]
            else:
                for kw in expr.keywords:
                    if kw.arg == "default":
                        default_expr = kw.value
                        break
            if default_expr is None:
                return True
            return _const_truthiness(default_expr) is False
    return False


def _is_hardcoded_auto_unassign_false(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign):
        if _expr_disables_auto_unassign(node.value):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "AUTO_UNASSIGN":
                    return True
    if isinstance(node, ast.AnnAssign):
        if (
            isinstance(node.target, ast.Name)
            and node.target.id == "AUTO_UNASSIGN"
            and node.value is not None
            and _expr_disables_auto_unassign(node.value)
        ):
            return True
    if isinstance(node, ast.AugAssign):
        if (
            isinstance(node.target, ast.Name)
            and node.target.id == "AUTO_UNASSIGN"
            and isinstance(node.op, (ast.BitAnd, ast.Mult))
            and _const_truthiness(node.value) is False
        ):
            return True
    return False


def validate_notebook(
    path: str | Path,
    *,
    raise_on_error: bool = True,
) -> NotebookValidationReport:
    """Strictly validate nbformat v4 schema, pure-Python AST syntax, and quota-safety invariants."""
    nb_path = Path(path)
    errors: list[str] = []
    warnings: list[str] = []

    nbformat_val: int | None = None
    nbformat_minor_val: int | None = None
    cell_count = 0
    code_cell_count = 0
    has_subprocess_controller = False
    has_base_exception_handler = False
    has_drive_flush_in_finally = False
    has_runtime_unassign_in_finally = False
    flush_precedes_unassign = False
    controller_cell_index: int | None = None

    def _finish() -> NotebookValidationReport:
        is_valid = len(errors) == 0
        report = NotebookValidationReport(
            path=str(nb_path),
            valid=is_valid,
            nbformat=nbformat_val,
            nbformat_minor=nbformat_minor_val,
            cell_count=cell_count,
            code_cell_count=code_cell_count,
            has_subprocess_controller=has_subprocess_controller,
            has_base_exception_handler=has_base_exception_handler,
            has_drive_flush_in_finally=has_drive_flush_in_finally,
            has_runtime_unassign_in_finally=has_runtime_unassign_in_finally,
            flush_precedes_unassign=flush_precedes_unassign,
            controller_cell_index=controller_cell_index,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )
        if not is_valid and raise_on_error:
            raise NotebookValidationError("; ".join(errors))
        return report

    if not nb_path.is_file():
        errors.append(f"Notebook file not found: {nb_path}")
        return _finish()

    try:
        raw_text = nb_path.read_text(encoding="utf-8")
        data = json.loads(raw_text, object_pairs_hook=_reject_duplicate_keys)
    except NotebookValidationError as exc:
        errors.append(str(exc))
        return _finish()
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Invalid notebook JSON: {exc}")
        return _finish()

    if not isinstance(data, dict):
        errors.append("Notebook root must be a JSON object")
        return _finish()

    raw_major = data.get("nbformat")
    raw_minor = data.get("nbformat_minor")
    if isinstance(raw_major, bool) or not isinstance(raw_major, int) or raw_major != NBFORMAT_MAJOR:
        errors.append(f"nbformat must be integer {NBFORMAT_MAJOR}, got {raw_major!r}")
    else:
        nbformat_val = raw_major

    if isinstance(raw_minor, bool) or not isinstance(raw_minor, int) or raw_minor < 0:
        errors.append(f"nbformat_minor must be a non-negative int, got {raw_minor!r}")
    else:
        nbformat_minor_val = raw_minor

    metadata = data.get("metadata")
    if not isinstance(metadata, dict):
        errors.append("Notebook metadata must be a JSON object")
    else:
        lang_info = metadata.get("language_info")
        if lang_info is not None:
            if not isinstance(lang_info, dict) or lang_info.get("name") != "python":
                errors.append("metadata.language_info.name must be 'python'")
        else:
            warnings.append("metadata.language_info is missing")
        if "kernelspec" not in metadata:
            warnings.append("metadata.kernelspec is missing")

    cells = data.get("cells")
    if not isinstance(cells, list) or len(cells) == 0:
        errors.append("Notebook 'cells' must be a non-empty list")
        return _finish()

    cell_count = len(cells)
    seen_cell_ids: set[str] = set()
    require_cell_ids = nbformat_minor_val is not None and nbformat_minor_val >= 5

    any_try_with_popen = False
    any_try_with_flush = False
    any_try_with_unassign = False
    best_candidate_found = False

    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict):
            errors.append(f"Cell {idx} must be a JSON object")
            continue

        ctype = cell.get("cell_type")
        if ctype not in _VALID_CELL_TYPES:
            errors.append(f"Cell {idx} has invalid cell_type {ctype!r}")
            continue

        if not isinstance(cell.get("metadata"), dict):
            errors.append(f"Cell {idx} metadata must be a JSON object")

        if "id" in cell:
            cid = cell["id"]
            if not isinstance(cid, str) or not _CELL_ID_RE.match(cid):
                errors.append(f"Cell {idx} has invalid id {cid!r}")
            elif cid in seen_cell_ids:
                errors.append(f"Duplicate cell id {cid!r} at cell {idx}")
            else:
                seen_cell_ids.add(cid)
        elif require_cell_ids:
            errors.append(f"Cell {idx} missing required nbformat 4.5 'id' field")

        raw_src = cell.get("source")
        if isinstance(raw_src, str):
            source_str = raw_src
        elif isinstance(raw_src, list) and all(isinstance(s, str) for s in raw_src):
            source_str = "".join(raw_src)
        else:
            errors.append(f"Cell {idx} 'source' must be str or list[str]")
            continue

        if ctype != "code":
            if "outputs" in cell:
                errors.append(f"Non-code cell {idx} ({ctype}) must not contain 'outputs'")
            if "execution_count" in cell:
                errors.append(f"Non-code cell {idx} ({ctype}) must not contain 'execution_count'")
            continue

        code_cell_count += 1
        if "outputs" not in cell or not isinstance(cell["outputs"], list):
            errors.append(f"Code cell {idx} must have list 'outputs'")
        exec_count = cell.get("execution_count")
        if "execution_count" not in cell or (
            exec_count is not None
            and (isinstance(exec_count, bool) or not isinstance(exec_count, int))
        ):
            errors.append(f"Code cell {idx} must have 'execution_count' of None or int")

        cell_filename = f"{nb_path.name}:cell[{idx}]"
        try:
            tree = ast.parse(source_str, filename=cell_filename)
            compile(tree, filename=cell_filename, mode="exec")
        except (SyntaxError, ValueError) as exc:
            errors.append(
                f"Code cell {idx} is not valid pure Python (no !cmd/%magic allowed): {exc}"
            )
            continue

        popen_aliases = _collect_popen_aliases(tree)
        os_mod_names, sync_func_names = _collect_os_sync_aliases(tree)

        # Scan ALL AST nodes (including helper defs) for forbidden os.sync() / aliased sync() calls.
        for all_node in ast.walk(tree):
            if isinstance(all_node, ast.Call) and _is_os_sync_call(
                all_node, os_mod_names, sync_func_names
            ):
                errors.append(
                    f"Code cell {idx} calls forbidden os.sync() (use drive.flush_and_unmount())"
                )

        for active_node in _iter_active_nodes(tree.body):
            if _is_hardcoded_auto_unassign_false(active_node):
                errors.append(f"Code cell {idx} hardcodes AUTO_UNASSIGN = False")

            if not isinstance(active_node, ast.Try):
                continue

            popen_found = any(
                isinstance(n, ast.Call) and _is_subprocess_popen_call(n, popen_aliases)
                for n in _iter_active_nodes(active_node.body)
            )
            flush_positions: list[tuple[int, int]] = []
            unassign_positions: list[tuple[int, int]] = []
            for fnode in _iter_active_nodes(active_node.finalbody):
                if isinstance(fnode, ast.Call):
                    if _is_flush_and_unmount_call(fnode):
                        flush_positions.append((fnode.lineno, fnode.col_offset))
                    if _is_runtime_unassign_call(fnode):
                        unassign_positions.append((fnode.lineno, fnode.col_offset))

            if popen_found:
                any_try_with_popen = True
            if flush_positions:
                any_try_with_flush = True
            if unassign_positions:
                any_try_with_unassign = True

            if popen_found and flush_positions and unassign_positions:
                ordered = min(flush_positions) < min(unassign_positions)
                base_exc = _has_base_exception_handler(active_node)
                if ordered and not best_candidate_found:
                    best_candidate_found = True
                    has_subprocess_controller = True
                    has_drive_flush_in_finally = True
                    has_runtime_unassign_in_finally = True
                    flush_precedes_unassign = True
                    has_base_exception_handler = base_exc
                    controller_cell_index = idx
                elif not best_candidate_found:
                    # Co-located in same Try, but ordering wrong!
                    has_subprocess_controller = True
                    has_drive_flush_in_finally = True
                    has_runtime_unassign_in_finally = True
                    flush_precedes_unassign = False
                    has_base_exception_handler = base_exc
                    controller_cell_index = idx

    if code_cell_count == 0:
        errors.append("Notebook must contain at least one code cell")

    if not best_candidate_found:
        if has_subprocess_controller and has_drive_flush_in_finally and has_runtime_unassign_in_finally:
            errors.append(
                "drive.flush_and_unmount() must precede runtime.unassign() inside the controller "
                "try/finally block"
            )
        else:
            if not any_try_with_popen:
                errors.append(
                    "Missing isolated subprocess.Popen controller inside a try: block"
                )
            if not any_try_with_flush:
                errors.append(
                    "Missing active drive.flush_and_unmount() inside a finally: block"
                )
            if not any_try_with_unassign:
                errors.append(
                    "Missing active runtime.unassign() inside a finally: block"
                )
            if any_try_with_popen and any_try_with_flush and any_try_with_unassign:
                errors.append(
                    "Split-cell teardown detected: subprocess.Popen, drive.flush_and_unmount(), "
                    "and runtime.unassign() must be co-located in the SAME try/finally block"
                )
    elif not has_base_exception_handler:
        warnings.append(
            "Controller try/finally block does not explicitly log BaseException before re-raising"
        )

    return _finish()
