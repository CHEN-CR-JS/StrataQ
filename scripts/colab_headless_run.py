#!/usr/bin/env python3
"""Headless Method 2A CLI runner for Colab Hosted MCP, google-colab-cli, and Colab Terminal agy.

Pure Python 3.11+ standard-library entrypoint. Works identically via:
- ``python3 scripts/colab_headless_run.py <subcommand> ...``
- ``PYTHONPATH=src python3 scripts/colab_headless_run.py <subcommand> ...``
- Editable or wheel-installed ``strataq`` (and legacy ``memt_qwen4`` shim)

Emits deterministic JSON on stdout and accurate exit codes (0=ok, 1=runtime/validation error,
2=CLI usage/input error, 130=interrupted).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_jsonable(obj.to_dict())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_to_jsonable(v) for v in obj]
    return repr(obj)


def _emit_json(payload: Any) -> None:
    sys.stdout.write(
        json.dumps(_to_jsonable(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )
    sys.stdout.flush()


def _clean_command_remainder(raw_cmd: Sequence[str]) -> list[str]:
    cmd = list(raw_cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    return cmd


def _build_job_spec_from_args(args: argparse.Namespace) -> Any:
    from strataq.colab.headless_runner import HeadlessJobSpec

    cmd = _clean_command_remainder(args.command)
    if not cmd:
        raise ValueError("Missing job command; pass command arguments after '--'")
    return HeadlessJobSpec(
        job_id=args.job_id,
        command=cmd,
        work_dir=args.work_dir,
        drive_output_dir=args.drive_output_dir,
        gpu_sku=args.gpu_sku,
        max_wall_minutes=args.max_wall_minutes,
        stall_timeout_minutes=args.stall_timeout_minutes,
        mcp_poll_interval_seconds=args.mcp_poll_interval_seconds,
        mcp_call_budget_seconds=args.mcp_call_budget_seconds,
        auto_unassign=args.auto_unassign,
        outer_delete_runtime=args.outer_delete_runtime,
        flush_sleep_seconds=args.flush_sleep_seconds,
        use_drive_api_commit=args.use_drive_api_commit,
    )


def _add_job_spec_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--job-id", required=True, help="Unique job identifier")
    parser.add_argument("--work-dir", required=True, help="Local/Colab work directory for job state")
    parser.add_argument("--drive-output-dir", required=True, help="Output directory for artifacts")
    parser.add_argument("--gpu-sku", default="A100_80GB", help="Colab SKU (CPU, L4, A100_80GB, G4_96GB...)")
    parser.add_argument("--max-wall-minutes", type=float, default=60.0)
    parser.add_argument("--stall-timeout-minutes", type=float, default=15.0)
    parser.add_argument("--mcp-poll-interval-seconds", type=float, default=20.0)
    parser.add_argument("--mcp-call-budget-seconds", type=float, default=240.0)
    parser.add_argument("--flush-sleep-seconds", type=float, default=5.0)
    parser.add_argument(
        "--auto-unassign",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable inner runtime.unassign() in finally (default: True)",
    )
    parser.add_argument(
        "--outer-delete-runtime",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable outer delete_runtime in finally (default: True)",
    )
    parser.add_argument(
        "--use-drive-api-commit",
        action="store_true",
        default=False,
        help="Also commit status/manifest via Drive REST API",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to execute (prefix with '--')",
    )


def _cmd_launch(args: argparse.Namespace) -> int:
    from strataq.colab.headless_runner import launch_async_job

    spec = _build_job_spec_from_args(args)
    handle = launch_async_job(spec)
    _emit_json({"ok": True, "action": "launch", "handle": handle})
    return 0


def _cmd_poll(args: argparse.Namespace) -> int:
    from strataq.colab.headless_runner import poll_async_job

    status = poll_async_job(args.job_dir, tail_lines=args.tail_lines)
    _emit_json({"ok": status.ok if status.is_terminal else True, "action": "poll", "status": status})
    if args.fail_on_job_error and status.is_terminal and not status.ok:
        return 1
    return 0


def _cmd_run_inner(args: argparse.Namespace) -> int:
    from strataq.colab.controller import ColabRunConfig, run_quota_safe_job

    spec = _build_job_spec_from_args(args)
    cfg = ColabRunConfig(
        command=spec.command,
        drive_output_dir=spec.drive_output_dir,
        max_wall_minutes=spec.max_wall_minutes,
        stall_timeout_minutes=spec.stall_timeout_minutes,
        auto_unassign=spec.auto_unassign,
        flush_sleep_seconds=spec.flush_sleep_seconds,
        use_drive_api_commit=spec.use_drive_api_commit,
    )
    result = run_quota_safe_job(cfg)
    _emit_json({"ok": result.ok, "action": "run-inner", "result": result})
    return 0 if result.ok else 1


def _cmd_run_outer(args: argparse.Namespace) -> int:
    from strataq.colab.headless_runner import (
        COLAB_MCP_ENDPOINT,
        _to_remote_posix_path,
        launch_async_job,
        poll_async_job,
        render_cli_commands,
        run_with_outer_teardown,
    )

    spec = _build_job_spec_from_args(args)
    if args.backend == "dry-run":
        spec_payload = spec.to_dict()
        spec_payload["work_dir"] = _to_remote_posix_path(spec.work_dir)
        spec_payload["drive_output_dir"] = _to_remote_posix_path(spec.drive_output_dir)
        _emit_json(
            {
                "ok": True,
                "action": "run-outer",
                "backend": "dry-run",
                "mcp_endpoint": COLAB_MCP_ENDPOINT,
                "lifecycle": [
                    "create_runtime",
                    "launch_async_job (<5s, bypasses 300s MCP timeout)",
                    "poll_async_job (non-blocking loop)",
                    "finally: delete_runtime + inner runtime.unassign()",
                ],
                "spec": spec_payload,
                "cli_commands": render_cli_commands(spec),
            }
        )
        return 0

    if args.backend == "local-subprocess":
        deleted_runtimes: list[str] = []

        def _create_local(_spec: Any) -> str:
            return f"local-{spec.job_id}"

        def _launch_local(_rid: str, sp: Any) -> Any:
            return launch_async_job(sp)

        def _poll_local(_rid: str, handle: Any) -> Any:
            return poll_async_job(handle, tail_lines=args.tail_lines)

        def _delete_local(rid: str) -> None:
            deleted_runtimes.append(rid)

        result = run_with_outer_teardown(
            spec,
            create_runtime_fn=_create_local,
            launch_fn=_launch_local,
            poll_fn=_poll_local,
            delete_runtime_fn=_delete_local,
            max_polls=args.max_polls,
        )
        _emit_json(
            {
                "ok": result.ok,
                "action": "run-outer",
                "backend": "local-subprocess",
                "deleted_runtimes": deleted_runtimes,
                "result": result,
            }
        )
        return 0 if result.ok else 1

    # google-colab-cli backend
    cli_cmds = render_cli_commands(spec)

    def _run_cli(cmd: Sequence[str]) -> str:
        cp = subprocess.run(list(cmd), capture_output=True, text=True, check=False)
        if cp.returncode != 0:
            raise RuntimeError(f"CLI command failed (rc={cp.returncode}): {cp.stderr.strip()}")
        return cp.stdout.strip()

    def _create_colab(_spec: Any) -> str:
        out = _run_cli(cli_cmds["google_colab_cli_create_runtime"])
        try:
            parsed = json.loads(out)
            if isinstance(parsed, dict) and parsed.get("runtime_id"):
                return str(parsed["runtime_id"])
        except json.JSONDecodeError:
            pass
        return out or f"colab-{spec.job_id}"

    def _launch_colab(_rid: str, _spec: Any) -> str:
        return _run_cli(cli_cmds["google_colab_cli_launch"])

    def _poll_colab(_rid: str, _handle: Any) -> dict[str, Any]:
        out = _run_cli(cli_cmds["google_colab_cli_poll"])
        parsed = json.loads(out)
        if isinstance(parsed, dict) and isinstance(parsed.get("status"), dict):
            return dict(parsed["status"])
        return dict(parsed) if isinstance(parsed, dict) else {"state": "failed", "done": True}

    def _delete_colab(rid: str) -> None:
        del_cmd = [rid if tok == "<RUNTIME_ID>" else tok for tok in cli_cmds["google_colab_cli_delete_runtime"]]
        _run_cli(del_cmd)

    result = run_with_outer_teardown(
        spec,
        create_runtime_fn=_create_colab,
        launch_fn=_launch_colab,
        poll_fn=_poll_colab,
        delete_runtime_fn=_delete_colab,
        max_polls=args.max_polls,
    )
    _emit_json({"ok": result.ok, "action": "run-outer", "backend": "google-colab-cli", "result": result})
    return 0 if result.ok else 1


def _cmd_teardown(args: argparse.Namespace) -> int:
    from strataq.colab.headless_runner import COLAB_MCP_ENDPOINT

    runtime_id = str(args.runtime_id)
    if not runtime_id or not runtime_id.strip() or runtime_id != runtime_id.strip() or runtime_id.startswith("-"):
        _emit_json(
            {
                "ok": False,
                "action": "teardown",
                "error": f"Invalid --runtime-id: {args.runtime_id!r}",
            }
        )
        return 2

    if args.execute_cli:
        cmd = ["google-colab-cli", "runtime", "delete", "--runtime-id", runtime_id]
        cp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        _emit_json(
            {
                "ok": cp.returncode == 0,
                "action": "teardown",
                "mode": "google-colab-cli",
                "runtime_id": args.runtime_id,
                "command": cmd,
                "returncode": cp.returncode,
                "stdout": cp.stdout.strip(),
                "stderr": cp.stderr.strip(),
            }
        )
        return 0 if cp.returncode == 0 else 1

    _emit_json(
        {
            "ok": True,
            "action": "teardown",
            "mode": "mcp_plan",
            "endpoint": args.endpoint or COLAB_MCP_ENDPOINT,
            "mcp_tool": args.action_name,
            "arguments": {"runtime_id": args.runtime_id},
            "cli_equivalent": [
                "google-colab-cli",
                "runtime",
                "delete",
                "--runtime-id",
                args.runtime_id,
            ],
        }
    )
    return 0


def _cmd_render_mcp(args: argparse.Namespace) -> int:
    from strataq.colab.headless_runner import (
        COLAB_MCP_ENDPOINT,
        MCP_EXECUTE_CODE_TIMEOUT_SECONDS,
        _join_remote_posix_path,
        render_mcp_launch_snippet,
        render_mcp_poll_snippet,
    )

    spec = _build_job_spec_from_args(args)
    job_dir = _join_remote_posix_path(spec.work_dir, spec.job_id)
    launch_code = render_mcp_launch_snippet(spec)
    poll_code = render_mcp_poll_snippet(job_dir, tail_lines=args.tail_lines)

    if args.raw:
        if args.mode == "launch":
            sys.stdout.write(launch_code)
        elif args.mode == "poll":
            sys.stdout.write(poll_code)
        else:
            sys.stdout.write("# --- MCP LAUNCH ---\n" + launch_code + "\n# --- MCP POLL ---\n" + poll_code)
        return 0

    payload: dict[str, Any] = {
        "ok": True,
        "action": "render-mcp",
        "endpoint": COLAB_MCP_ENDPOINT,
        "mcp_execute_code_timeout_seconds": MCP_EXECUTE_CODE_TIMEOUT_SECONDS,
        "job_dir": job_dir,
    }
    if args.mode in {"both", "launch"}:
        payload["launch_snippet"] = launch_code
    if args.mode in {"both", "poll"}:
        payload["poll_snippet"] = poll_code
    _emit_json(payload)
    return 0


def _cmd_render_cli(args: argparse.Namespace) -> int:
    from strataq.colab.headless_runner import render_cli_commands

    spec = _build_job_spec_from_args(args)
    cmds = render_cli_commands(spec)
    _emit_json({"ok": True, "action": "render-cli", "job_id": spec.job_id, "commands": cmds})
    return 0


def _cmd_validate_kit(args: argparse.Namespace) -> int:
    from strataq.colab.headless_runner import validate_handoff_kit

    report = validate_handoff_kit(args.repo_root)
    _emit_json(report)
    return 0 if report["valid"] else 1


def _cmd_analyze_benchmark(args: argparse.Namespace) -> int:
    from strataq.colab.benchmark import analyze_benchmark_file

    result = analyze_benchmark_file(args.input, args.output)
    _emit_json({"ok": True, "action": "analyze-benchmark", **result})
    return 0


def _cmd_build_notebooks(args: argparse.Namespace) -> int:
    from strataq.colab.notebook_builder import build_all_notebooks, validate_notebook

    built = build_all_notebooks(
        args.output_dir,
        repo_url=args.repo_url,
        drive_folder_id=args.drive_folder_id,
        colab_notebooks_folder_id=args.colab_notebooks_folder_id,
        verify=False,
    )
    validations: dict[str, Any] = {}
    all_ok = True
    if args.verify:
        for name, nb_path in built.items():
            rep = validate_notebook(nb_path, raise_on_error=False)
            validations[name] = rep.to_dict()
            if not rep.valid:
                all_ok = False
    _emit_json(
        {
            "ok": all_ok,
            "action": "build-notebooks",
            "output_dir": str(Path(args.output_dir).resolve()),
            "notebooks": {k: str(v) for k, v in built.items()},
            "verified": args.verify,
            "validations": validations,
        }
    )
    return 0 if all_ok else 1


def _cmd_sync_drive(args: argparse.Namespace) -> int:
    from strataq.colab.drive_sync import (
        DriveSyncError,
        DriveValidationError,
        run_drive_sync_action,
    )

    try:
        res = run_drive_sync_action(
            action=args.action,
            folder_id=args.folder_id,
            notebooks_folder_id=args.notebooks_folder_id,
            local_dir=args.local_dir,
            local_path=args.local_path,
            remote_subdir=args.remote_subdir,
            file_id=args.file_id,
            overwrite=args.overwrite,
            update_existing=args.update_existing,
            allow_heavy_local_pull=args.allow_heavy_local_pull,
            dry_run=args.dry_run,
            gdrive_bin=args.gdrive_bin,
        )
    except DriveValidationError as exc:
        _emit_json({"ok": False, "action": "sync-drive", "error": str(exc), "error_type": "validation"})
        return 2
    except DriveSyncError as exc:
        _emit_json(
            {
                "ok": False,
                "action": "sync-drive",
                "error": str(exc),
                "error_type": type(exc).__name__,
                "diagnosis": exc.diagnosis.to_dict() if exc.diagnosis is not None else None,
            }
        )
        return 1

    _emit_json(res)
    return 0 if res.get("ok", False) else 1


def _build_parser() -> argparse.ArgumentParser:
    from strataq.colab import (
        COLAB_MCP_ENDPOINT,
        DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
        DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    )
    from strataq.colab.notebook_builder import DEFAULT_REPO_URL

    parser = argparse.ArgumentParser(
        prog="colab_headless_run.py",
        description=(
            "Method 2A headless Colab MCP / google-colab-cli / agy runner "
            "(300s-safe async execution + double-layer GPU teardown)."
        ),
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # 1. launch
    p_launch = subparsers.add_parser("launch", help="Launch a 300s-safe detached async job")
    _add_job_spec_arguments(p_launch)
    p_launch.set_defaults(func=_cmd_launch)

    # 2. poll
    p_poll = subparsers.add_parser("poll", help="Poll a detached async job without blocking")
    p_poll.add_argument("--job-dir", required=True, help="Job directory containing pid/status.json/stdout.log")
    p_poll.add_argument("--tail-lines", type=int, default=40)
    p_poll.add_argument("--fail-on-job-error", action="store_true", default=False)
    p_poll.set_defaults(func=_cmd_poll)

    # 3. run-inner
    p_inner = subparsers.add_parser("run-inner", help="Run inner quota-safe controller directly")
    _add_job_spec_arguments(p_inner)
    p_inner.set_defaults(func=_cmd_run_inner)

    # 4. run-outer
    p_outer = subparsers.add_parser("run-outer", help="Run outer lifecycle with guaranteed delete_runtime")
    _add_job_spec_arguments(p_outer)
    p_outer.add_argument(
        "--backend",
        choices=("dry-run", "local-subprocess", "google-colab-cli"),
        default="dry-run",
    )
    p_outer.add_argument("--tail-lines", type=int, default=40)
    p_outer.add_argument("--max-polls", type=int, default=None)
    p_outer.set_defaults(func=_cmd_run_outer)

    # 5. teardown
    p_td = subparsers.add_parser("teardown", help="Emit or execute outer runtime delete_runtime teardown")
    p_td.add_argument("--runtime-id", required=True)
    p_td.add_argument("--endpoint", default=COLAB_MCP_ENDPOINT)
    p_td.add_argument("--action", dest="action_name", default="delete_runtime")
    p_td.add_argument("--execute-cli", action="store_true", default=False)
    p_td.set_defaults(func=_cmd_teardown)

    # 6. render-mcp
    p_rmcp = subparsers.add_parser("render-mcp", help="Render AST-valid Colab MCP launch/poll snippets")
    _add_job_spec_arguments(p_rmcp)
    p_rmcp.add_argument("--mode", choices=("both", "launch", "poll"), default="both")
    p_rmcp.add_argument("--tail-lines", type=int, default=40)
    p_rmcp.add_argument("--raw", action="store_true", default=False)
    p_rmcp.set_defaults(func=_cmd_render_mcp)

    # 7. render-cli
    p_rcli = subparsers.add_parser("render-cli", help="Render google-colab-cli, agy, and teardown commands")
    _add_job_spec_arguments(p_rcli)
    p_rcli.set_defaults(func=_cmd_render_cli)

    # 8. validate-kit
    p_vk = subparsers.add_parser("validate-kit", help="Validate Method 2A Local Handoff Kit artifacts")
    p_vk.add_argument("--repo-root", default=str(_REPO_ROOT))
    p_vk.set_defaults(func=_cmd_validate_kit)

    # 9. analyze-benchmark
    p_ab = subparsers.add_parser("analyze-benchmark", help="Analyze Colab transfer benchmark JSON")
    p_ab.add_argument("--input", required=True, help="Path to benchmark_results.json")
    p_ab.add_argument("--output", default=None, help="Optional output path for recommendation JSON")
    p_ab.set_defaults(func=_cmd_analyze_benchmark)

    # 10. build-notebooks
    p_bn = subparsers.add_parser("build-notebooks", help="Build and verify all 4 turnkey Colab notebooks")
    p_bn.add_argument("--output-dir", default=str(_REPO_ROOT / "notebooks"))
    p_bn.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    p_bn.add_argument("--drive-folder-id", default=DEFAULT_DRIVE_PROJECT_FOLDER_ID)
    p_bn.add_argument("--colab-notebooks-folder-id", default=DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID)
    p_bn.add_argument("--verify", action="store_true", default=False)
    p_bn.set_defaults(func=_cmd_build_notebooks)

    # 11. sync-drive
    p_sd = subparsers.add_parser("sync-drive", help="Synchronize project assets & notebooks with Google Drive")
    p_sd.add_argument(
        "--action",
        required=True,
        choices=("status", "diagnose", "ensure-layout", "push", "pull", "push-notebooks"),
    )
    p_sd.add_argument("--folder-id", default=DEFAULT_DRIVE_PROJECT_FOLDER_ID)
    p_sd.add_argument("--notebooks-folder-id", default=DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID)
    p_sd.add_argument("--local-dir", default=None)
    p_sd.add_argument("--local-path", default=None)
    p_sd.add_argument("--remote-subdir", default=None)
    p_sd.add_argument("--file-id", default=None)
    p_sd.add_argument("--overwrite", action="store_true", default=False)
    p_sd.add_argument(
        "--update-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p_sd.add_argument("--allow-heavy-local-pull", action="store_true", default=False)
    p_sd.add_argument("--dry-run", action="store_true", default=False)
    p_sd.add_argument("--gdrive-bin", default="gdrive")
    p_sd.set_defaults(func=_cmd_sync_drive)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return code

    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        _emit_json({"ok": False, "error": "Interrupted by user (SIGINT)"})
        return 130
    except ValueError as exc:
        _emit_json({"ok": False, "error": str(exc), "error_type": type(exc).__name__})
        return 1
    except FileNotFoundError as exc:
        _emit_json({"ok": False, "error": str(exc), "error_type": "FileNotFoundError"})
        return 1
    except Exception as exc:
        _emit_json({"ok": False, "error": str(exc), "error_type": type(exc).__name__})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
