"""Pure-stdlib unittest regression suite for Windows/POSIX Colab runner compatibility.

Runnable directly with ``python -m unittest tests/unit/test_m5_windows_compat.py -v``
(zero third-party dependencies) as well as automatically discovered by ``pytest``.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from strataq.colab.controller import (  # noqa: E402
    ColabRunConfig,
    RuntimeHooks,
    run_quota_safe_job,
)
from strataq.colab.headless_runner import (  # noqa: E402
    HeadlessJobSpec,
    launch_async_job,
    poll_async_job,
    render_cli_commands,
    render_mcp_launch_snippet,
    render_mcp_poll_snippet,
)
import strataq.colab.notebook_builder as nb_mod  # noqa: E402
from strataq.colab.notebook_builder import (  # noqa: E402
    _workload_00_infra_benchmark,
)

_workload_02_train_strataq = getattr(
    nb_mod, "_workload_02_train_strataq", getattr(nb_mod, "_workload_02_train_memt", None)
)
_workload_03_eval_strataq = getattr(
    nb_mod, "_workload_03_eval_strataq", getattr(nb_mod, "_workload_03_eval_memt", None)
)

CLI_SCRIPT = REPO_ROOT / "scripts" / "colab_headless_run.py"


class TestWindowsPosixColabCompat(unittest.TestCase):
    """Verify POSIX Colab path rendering and Windows-safe process/signal handling."""

    def test_posix_path_rendering_from_posix_and_backslash_inputs(self) -> None:
        cases = (
            ("/content/work", "/content/drive/MyDrive/StrataQ/logs"),
            (r"\content\work", r"\content\drive\MyDrive\StrataQ\logs"),
            ("/content/work/", "/content/drive/MyDrive/StrataQ/logs/"),
        )
        for work_in, drive_in in cases:
            with self.subTest(work_in=work_in, drive_in=drive_in):
                spec = HeadlessJobSpec(
                    job_id="win-posix-01",
                    command=["python3", "-m", "strataq", "eval", "--dry-run"],
                    work_dir=work_in,
                    drive_output_dir=drive_in,
                    gpu_sku="A100_80GB",
                )
                launch_code = render_mcp_launch_snippet(spec)
                ast.parse(launch_code)
                self.assertIn("work_dir='/content/work'", launch_code)
                self.assertIn(
                    "drive_output_dir='/content/drive/MyDrive/StrataQ/logs'",
                    launch_code,
                )
                self.assertNotIn("\\content", launch_code)

                for poll_dir in (
                    "/content/work/win-posix-01",
                    r"\content\work\win-posix-01",
                    PureWindowsPath(r"\content\work\win-posix-01"),
                    PurePosixPath("/content/work/win-posix-01"),
                ):
                    poll_code = render_mcp_poll_snippet(poll_dir, tail_lines=25)
                    ast.parse(poll_code)
                    self.assertIn("Path('/content/work/win-posix-01')", poll_code)
                    self.assertNotIn("\\content", poll_code)

                cmds = render_cli_commands(spec)
                for key in (
                    "google_colab_cli_launch",
                    "google_colab_cli_poll",
                    "colab_terminal_agy",
                ):
                    self.assertNotIn("\\content", " ".join(cmds[key]))
                self.assertIn("/content/work", cmds["google_colab_cli_launch"])
                self.assertIn(
                    "/content/drive/MyDrive/StrataQ/logs",
                    cmds["google_colab_cli_launch"],
                )
                self.assertIn("/content/work/win-posix-01", cmds["google_colab_cli_poll"])
                self.assertIn("/content/work", cmds["colab_terminal_agy"])
                self.assertIn(
                    "/content/drive/MyDrive/StrataQ/logs",
                    cmds["colab_terminal_agy"],
                )

    def test_cli_render_mcp_render_cli_and_dry_run_emit_posix_paths(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        for work_in, drive_in in (
            ("/content/work", "/content/drive/MyDrive/StrataQ/logs"),
            (r"\content\work", r"\content\drive\MyDrive\StrataQ\logs"),
        ):
            with self.subTest(work_in=work_in, drive_in=drive_in):
                cp_mcp = subprocess.run(
                    [
                        sys.executable,
                        str(CLI_SCRIPT),
                        "render-mcp",
                        "--job-id",
                        "cli-posix-01",
                        "--work-dir",
                        work_in,
                        "--drive-output-dir",
                        drive_in,
                        "--gpu-sku",
                        "A100_80GB",
                        "--mode",
                        "both",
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
                self.assertEqual(cp_mcp.returncode, 0, cp_mcp.stdout + cp_mcp.stderr)
                mcp_data = json.loads(cp_mcp.stdout)
                self.assertEqual(mcp_data["job_dir"], "/content/work/cli-posix-01")
                self.assertIn("work_dir='/content/work'", mcp_data["launch_snippet"])
                self.assertIn(
                    "drive_output_dir='/content/drive/MyDrive/StrataQ/logs'",
                    mcp_data["launch_snippet"],
                )
                self.assertIn("Path('/content/work/cli-posix-01')", mcp_data["poll_snippet"])
                ast.parse(mcp_data["launch_snippet"])
                ast.parse(mcp_data["poll_snippet"])

                cp_raw = subprocess.run(
                    [
                        sys.executable,
                        str(CLI_SCRIPT),
                        "render-mcp",
                        "--job-id",
                        "cli-posix-01",
                        "--work-dir",
                        work_in,
                        "--drive-output-dir",
                        drive_in,
                        "--mode",
                        "poll",
                        "--raw",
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
                self.assertEqual(cp_raw.returncode, 0, cp_raw.stdout + cp_raw.stderr)
                self.assertIn("Path('/content/work/cli-posix-01')", cp_raw.stdout)
                ast.parse(cp_raw.stdout)

                cp_cli = subprocess.run(
                    [
                        sys.executable,
                        str(CLI_SCRIPT),
                        "render-cli",
                        "--job-id",
                        "cli-posix-01",
                        "--work-dir",
                        work_in,
                        "--drive-output-dir",
                        drive_in,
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
                self.assertEqual(cp_cli.returncode, 0, cp_cli.stdout + cp_cli.stderr)
                cli_data = json.loads(cp_cli.stdout)
                self.assertIn(
                    "/content/work/cli-posix-01",
                    cli_data["commands"]["google_colab_cli_poll"],
                )
                self.assertIn("/content/work", cli_data["commands"]["google_colab_cli_launch"])

                cp_dry = subprocess.run(
                    [
                        sys.executable,
                        str(CLI_SCRIPT),
                        "run-outer",
                        "--backend",
                        "dry-run",
                        "--job-id",
                        "cli-posix-01",
                        "--work-dir",
                        work_in,
                        "--drive-output-dir",
                        drive_in,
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
                self.assertEqual(cp_dry.returncode, 0, cp_dry.stdout + cp_dry.stderr)
                dry_data = json.loads(cp_dry.stdout)
                self.assertEqual(dry_data["spec"]["work_dir"], "/content/work")
                self.assertEqual(
                    dry_data["spec"]["drive_output_dir"],
                    "/content/drive/MyDrive/StrataQ/logs",
                )
                self.assertIn(
                    "/content/work/cli-posix-01",
                    dry_data["cli_commands"]["google_colab_cli_poll"],
                )

    def test_poll_async_job_live_self_pid_and_detached_lifecycle_safe_on_windows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Stalled live self-PID check (must not hit os.WNOHANG or CTRL_C_EVENT on Windows)
            stall_dir = tmp_path / "stalled_self"
            stall_dir.mkdir()
            (stall_dir / "pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
            (stall_dir / "status.json").write_text(
                json.dumps(
                    {
                        "job_id": "stalled-self",
                        "state": "running",
                        "pid": os.getpid(),
                        "started_at": time.time() - 600.0,
                        "stall_timeout_minutes": 1.0,
                    }
                ),
                encoding="utf-8",
            )
            log_file = stall_dir / "stdout.log"
            log_file.write_text("still hanging\n", encoding="utf-8")
            stale_ts = time.time() - 600.0
            os.utime(log_file, (stale_ts, stale_ts))

            stalled = poll_async_job(stall_dir, tail_lines=10)
            self.assertTrue(stalled.running)
            self.assertTrue(stalled.stalled)
            self.assertFalse(stalled.ok)
            self.assertIn("still hanging", stalled.log_tail)

            # 2. Real detached launch & poll lifecycle to completion
            spec = HeadlessJobSpec(
                job_id="win-detached-ok",
                command=[sys.executable, "-c", "print('detached-win-ok', flush=True)"],
                work_dir=tmp_path / "work",
                drive_output_dir=tmp_path / "drive_out",
                gpu_sku="CPU",
                max_wall_minutes=1.0,
                stall_timeout_minutes=1.0,
                mcp_poll_interval_seconds=0.05,
                auto_unassign=False,
                flush_sleep_seconds=0.0,
            )
            with mock.patch.dict(
                os.environ,
                {
                    "STRATAQ_DISABLE_COLAB_RUNTIME_HOOKS": "1",
                    "MEMT_DISABLE_COLAB_RUNTIME_HOOKS": "1",
                },
            ):
                handle = launch_async_job(spec)
                deadline = time.monotonic() + 10.0
                status = poll_async_job(handle, tail_lines=20)
                while (status.running or not status.done) and time.monotonic() < deadline:
                    time.sleep(0.05)
                    status = poll_async_job(handle.job_dir, tail_lines=20)
            self.assertTrue(status.done)
            self.assertFalse(status.running)
            self.assertTrue(status.ok)
            self.assertEqual(status.returncode, 0)
            self.assertIn("detached-win-ok", status.log_tail)

    def test_controller_watchdog_termination_safe_without_sigkill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            events: list[str] = []
            hooks = RuntimeHooks(
                flush_drive=lambda: events.append("flush"),
                unassign_runtime=lambda: events.append("unassign"),
                sleep=lambda _s: None,
            )
            cfg = ColabRunConfig(
                command=[
                    sys.executable,
                    "-c",
                    "import time; print('tick', flush=True); time.sleep(30)",
                ],
                drive_output_dir=tmp_path / "ctrl_wall",
                max_wall_minutes=0.01,
                stall_timeout_minutes=1.0,
                flush_sleep_seconds=0.0,
                graceful_terminate_seconds=0.1,
            )
            res = run_quota_safe_job(cfg, runtime_hooks=hooks)
            self.assertFalse(res.ok)
            self.assertEqual(res.status, "wall_timeout")
            self.assertTrue(res.timed_out)
            self.assertTrue(res.killed_by_watchdog)
            self.assertTrue(res.flushed)
            self.assertTrue(res.unassigned)
            self.assertEqual(events, ["flush", "unassign"])

    def test_notebook_workloads_handle_missing_nvidia_smi_without_crashing(self) -> None:
        ns00: dict[str, Any] = {"__name__": "workload_00_unittest"}
        exec(compile(_workload_00_infra_benchmark(), "workload_00.py", "exec"), ns00)
        self.assertEqual(ns00["_run_cmd"](["__definitely_missing_binary_memt__"]), (127, ""))
        with mock.patch.object(
            ns00["subprocess"],
            "run",
            side_effect=FileNotFoundError("nvidia-smi"),
        ):
            self.assertEqual(
                ns00["_run_cmd"](
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
                ),
                (127, ""),
            )

        for label, builder_fn in (
            ("workload_02.py", _workload_02_train_strataq),
            ("workload_03.py", _workload_03_eval_strataq),
        ):
            with self.subTest(workload=label):
                ns: dict[str, Any] = {"__name__": f"{label}_unittest"}
                exec(compile(builder_fn(), label, "exec"), ns)
                with mock.patch.object(
                    ns["subprocess"],
                    "run",
                    side_effect=FileNotFoundError("nvidia-smi"),
                ):
                    self.assertEqual(ns["_detect_gpu_sku"](), "CPU")

    def test_colab_runtime_hooks_suppressed_under_test_guards_and_active_in_prod(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sentinel = tmp_path / "colab_hooks.log"
            fake_site = tmp_path / "fake_site"
            pkg_dir = fake_site / "google" / "colab"
            pkg_dir.mkdir(parents=True)
            (pkg_dir / "__init__.py").write_text(
                "from . import drive, runtime\n", encoding="utf-8"
            )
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

            inproc_calls: list[str] = []
            fake_google = types.ModuleType("google")
            fake_colab = types.ModuleType("google.colab")
            fake_drive = types.ModuleType("google.colab.drive")
            fake_runtime = types.ModuleType("google.colab.runtime")
            fake_drive.flush_and_unmount = (  # type: ignore[attr-defined]
                lambda: inproc_calls.append("flush")
            )
            fake_runtime.unassign = (  # type: ignore[attr-defined]
                lambda: inproc_calls.append("unassign")
            )
            fake_colab.drive = fake_drive  # type: ignore[attr-defined]
            fake_colab.runtime = fake_runtime  # type: ignore[attr-defined]
            fake_google.colab = fake_colab  # type: ignore[attr-defined]

            fake_mods = {
                "google": fake_google,
                "google.colab": fake_colab,
                "google.colab.drive": fake_drive,
                "google.colab.runtime": fake_runtime,
            }
            cfg = ColabRunConfig(
                command=[sys.executable, "-c", "print('colab-guard-check')"],
                drive_output_dir=tmp_path / "inproc",
                max_wall_minutes=1.0,
                stall_timeout_minutes=1.0,
                auto_unassign=True,
                flush_sleep_seconds=0.0,
            )

            # Guarded by PYTEST_CURRENT_TEST (in-process + detached worker)
            env_pytest = {
                "TBE_RUNTIME_ADDR": "127.0.0.1:9999",
                "PYTEST_CURRENT_TEST": "test_m5_windows_compat::guarded",
                "MEMT_FAKE_COLAB_LOG": str(sentinel),
                "PYTHONPATH": str(fake_site),
            }
            with (
                mock.patch.dict(sys.modules, fake_mods),
                mock.patch.dict(os.environ, env_pytest, clear=False),
            ):
                os.environ.pop("STRATAQ_DISABLE_COLAB_RUNTIME_HOOKS", None)
                os.environ.pop("MEMT_DISABLE_COLAB_RUNTIME_HOOKS", None)
                res_inproc = run_quota_safe_job(cfg, runtime_hooks=None)
                self.assertTrue(res_inproc.ok)
                self.assertEqual(inproc_calls, [])

                spec_g = HeadlessJobSpec(
                    job_id="guard-detached-pytest",
                    command=[sys.executable, "-c", "print('ok')"],
                    work_dir=tmp_path / "w_pytest",
                    drive_output_dir=tmp_path / "d_pytest",
                    gpu_sku="CPU",
                    max_wall_minutes=1.0,
                    stall_timeout_minutes=1.0,
                    mcp_poll_interval_seconds=0.05,
                    auto_unassign=True,
                    flush_sleep_seconds=0.0,
                )
                handle_g = launch_async_job(spec_g)
                deadline = time.monotonic() + 10.0
                st_g = poll_async_job(handle_g)
                while (st_g.running or not st_g.done) and time.monotonic() < deadline:
                    time.sleep(0.05)
                    st_g = poll_async_job(handle_g)
                self.assertTrue(st_g.done and st_g.ok)
                self.assertFalse(sentinel.exists())

            # Guarded by STRATAQ_DISABLE_COLAB_RUNTIME_HOOKS=1 / MEMT_DISABLE_COLAB_RUNTIME_HOOKS=1 without PYTEST_CURRENT_TEST
            env_disable = {
                "TBE_RUNTIME_ADDR": "127.0.0.1:9999",
                "STRATAQ_DISABLE_COLAB_RUNTIME_HOOKS": "1",
                "MEMT_DISABLE_COLAB_RUNTIME_HOOKS": "1",
                "MEMT_FAKE_COLAB_LOG": str(sentinel),
                "PYTHONPATH": str(fake_site),
            }
            with (
                mock.patch.dict(sys.modules, fake_mods),
                mock.patch.dict(os.environ, env_disable, clear=False),
            ):
                os.environ.pop("PYTEST_CURRENT_TEST", None)
                res_dis = run_quota_safe_job(cfg, runtime_hooks=None)
                self.assertTrue(res_dis.ok)
                self.assertEqual(inproc_calls, [])

            # Production control (neither guard set): flush precedes unassign!
            env_prod = {
                "TBE_RUNTIME_ADDR": "127.0.0.1:9999",
                "MEMT_FAKE_COLAB_LOG": str(sentinel),
                "PYTHONPATH": str(fake_site),
            }
            with (
                mock.patch.dict(sys.modules, fake_mods),
                mock.patch.dict(os.environ, env_prod, clear=False),
            ):
                os.environ.pop("PYTEST_CURRENT_TEST", None)
                os.environ.pop("STRATAQ_DISABLE_COLAB_RUNTIME_HOOKS", None)
                os.environ.pop("MEMT_DISABLE_COLAB_RUNTIME_HOOKS", None)
                res_prod = run_quota_safe_job(cfg, runtime_hooks=None)
                self.assertTrue(res_prod.ok)
                self.assertEqual(inproc_calls, ["flush", "unassign"])

                spec_p = HeadlessJobSpec(
                    job_id="prod-detached-hooks",
                    command=[sys.executable, "-c", "print('ok')"],
                    work_dir=tmp_path / "w_prod",
                    drive_output_dir=tmp_path / "d_prod",
                    gpu_sku="CPU",
                    max_wall_minutes=1.0,
                    stall_timeout_minutes=1.0,
                    mcp_poll_interval_seconds=0.05,
                    auto_unassign=True,
                    flush_sleep_seconds=0.0,
                )
                handle_p = launch_async_job(spec_p)
                deadline = time.monotonic() + 10.0
                st_p = poll_async_job(handle_p)
                while (st_p.running or not st_p.done) and time.monotonic() < deadline:
                    time.sleep(0.05)
                    st_p = poll_async_job(handle_p)
                self.assertTrue(st_p.done and st_p.ok)
                self.assertEqual(
                    sentinel.read_text(encoding="utf-8").splitlines(),
                    ["flush", "unassign"],
                )

    def test_poll_async_job_retries_transient_windows_permission_error_only(self) -> None:
        """poll_async_job retries transient Windows PermissionError during os.replace(),
        but fails immediately on POSIX and on real corrupt JSON."""
        import strataq.colab.headless_runner as hr

        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp) / "job_win_retry"
            job_dir.mkdir()
            status_path = job_dir / "status.json"
            pid_path = job_dir / "pid"
            status_payload = json.dumps(
                {
                    "job_id": "job_win_retry",
                    "state": "succeeded",
                    "returncode": 0,
                    "started_at": time.time() - 1.0,
                    "elapsed_seconds": 1.0,
                }
            )
            status_path.write_text(status_payload, encoding="utf-8")
            pid_path.write_text("999999\n", encoding="utf-8")

            orig_read_text = Path.read_text
            calls = {"status": 0, "pid": 0}
            sleeps: list[float] = []

            def flaky_read_text(self_path: Path, *args: Any, **kwargs: Any) -> str:
                if self_path == status_path:
                    calls["status"] += 1
                    if calls["status"] <= 2:
                        raise PermissionError(13, "Sharing violation", str(self_path))
                elif self_path == pid_path:
                    calls["pid"] += 1
                    if calls["pid"] == 1:
                        raise PermissionError(13, "Sharing violation", str(self_path))
                return orig_read_text(self_path, *args, **kwargs)

            with (
                mock.patch.object(hr, "_is_windows_os", return_value=True),
                mock.patch.object(hr.time, "sleep", side_effect=sleeps.append),
                mock.patch.object(hr, "_is_pid_alive", return_value=False),
                mock.patch.object(Path, "read_text", flaky_read_text),
            ):
                st = poll_async_job(job_dir)
            self.assertTrue(st.done and st.ok)
            self.assertEqual(calls["status"], 3)
            self.assertEqual(calls["pid"], 2)
            self.assertEqual(len(sleeps), 3)

            # On POSIX, PermissionError must NOT sleep or retry.
            posix_calls = {"status": 0}
            posix_sleeps: list[float] = []

            def always_perm_error(self_path: Path, *args: Any, **kwargs: Any) -> str:
                if self_path == status_path:
                    posix_calls["status"] += 1
                    raise PermissionError(13, "Permission denied", str(self_path))
                return orig_read_text(self_path, *args, **kwargs)

            with (
                mock.patch.object(hr, "_is_windows_os", return_value=False),
                mock.patch.object(hr.time, "sleep", side_effect=posix_sleeps.append),
                mock.patch.object(hr, "_is_pid_alive", return_value=False),
                mock.patch.object(Path, "read_text", always_perm_error),
                self.assertRaises(ValueError) as ctx,
            ):
                poll_async_job(job_dir)
            self.assertIn("Corrupt status.json", str(ctx.exception))
            self.assertEqual(posix_calls["status"], 1)
            self.assertEqual(posix_sleeps, [])

            # Real corrupt JSON must fail immediately on Windows too (no retry).
            status_path.write_text("{corrupt json", encoding="utf-8")
            corrupt_sleeps: list[float] = []
            with (
                mock.patch.object(hr, "_is_windows_os", return_value=True),
                mock.patch.object(hr.time, "sleep", side_effect=corrupt_sleeps.append),
                mock.patch.object(hr, "_is_pid_alive", return_value=False),
                self.assertRaises(ValueError) as ctx2,
            ):
                poll_async_job(job_dir)
            self.assertIn("Corrupt status.json", str(ctx2.exception))
            self.assertEqual(corrupt_sleeps, [])


if __name__ == "__main__":
    unittest.main()
