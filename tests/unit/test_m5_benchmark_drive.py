"""Unit tests for M5 transfer benchmark recommender and offline mocked Google Drive sync."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import strataq.colab.drive_sync as drive_sync_mod
from strataq.colab.benchmark import (
    BENCHMARK_SCHEMA_VERSION,
    BenchmarkValidationError,
    TransferBenchmarkReport,
    analyze_benchmark_file,
    measure_transfer_mb_s,
    recommend_storage_strategy,
    run_local_transfer_microbench,
)
from strataq.colab.drive_sync import (
    COLAB_NOTEBOOK_MIME_TYPE,
    DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
    DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    DRIVE_FOLDER_MIME_TYPE,
    DRIVE_PROJECT_SUBDIRS,
    CommandResult,
    DriveSyncClient,
    DriveValidationError,
    diagnose_drive_error,
    run_drive_sync_action,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_SCRIPT = REPO_ROOT / "scripts" / "colab_headless_run.py"


def test_benchmark_report_canonical_and_alias_roundtrip(tmp_path: Path) -> None:
    # Construct via short aliases
    rep_short = TransferBenchmarkReport(
        github_clone=35.0,
        drive_fuse_cp=42.0,
        drive_fuse_tar=130.0,
        drive_api=165.0,
        hf_xet=450.0,
        hf_transfer=310.0,
        drive_flush_latency_s=3.5,
        cold_read_verified=True,
        notes=("cold probe",),
    )
    # Construct via canonical *_mb_s names
    rep_long = TransferBenchmarkReport(
        github_clone_mb_s=35.0,
        drive_fuse_cp_mb_s=42.0,
        drive_fuse_tar_mb_s=130.0,
        drive_api_mb_s=165.0,
        hf_xet_mb_s=450.0,
        hf_transfer_mb_s=310.0,
        drive_flush_latency_s=3.5,
        cold_read_verified=True,
        notes=("cold probe",),
    )
    assert rep_short == rep_long
    assert rep_short.hf_xet == 450.0
    assert rep_short.hf_xet_mb_s == 450.0
    assert rep_short.drive_fuse_tar == 130.0

    as_dict = rep_short.to_dict()
    assert as_dict["schema_version"] == BENCHMARK_SCHEMA_VERSION
    assert as_dict["hf_xet_mb_s"] == 450.0
    assert "hf_xet" not in as_dict  # emits canonical keys only

    json_path = tmp_path / "bench.json"
    rep_short.save_json(json_path)
    loaded = TransferBenchmarkReport.from_json_file(json_path)
    assert loaded == rep_short


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"hf_xet_mb_s": -1.0},
        {"hf_xet_mb_s": math.nan},
        {"hf_xet_mb_s": math.inf},
        {"hf_xet_mb_s": True},
        {"drive_flush_latency_s": -0.1},
        {"drive_flush_latency_s": math.nan},
        {"cold_read_verified": "yes"},
        {"hf_xet_mb_s": 100.0, "hf_xet": 200.0},  # conflicting dual values
    ],
)
def test_benchmark_report_validation_rejects_bad_values(bad_kwargs: dict[str, Any]) -> None:
    with pytest.raises(BenchmarkValidationError):
        TransferBenchmarkReport(**bad_kwargs)


def test_benchmark_json_rejects_duplicate_keys_and_nan(tmp_path: Path) -> None:
    dup_file = tmp_path / "dup.json"
    dup_file.write_text('{"hf_xet_mb_s": 100.0, "hf_xet_mb_s": 200.0}\n', encoding="utf-8")
    with pytest.raises(BenchmarkValidationError, match="Duplicate JSON key"):
        TransferBenchmarkReport.from_json_file(dup_file)

    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"hf_xet_mb_s": NaN}\n', encoding="utf-8")
    with pytest.raises(BenchmarkValidationError, match="Non-standard JSON constant"):
        TransferBenchmarkReport.from_json_file(nan_file)


def test_recommend_storage_hf_xet_wins_over_drive() -> None:
    rep = TransferBenchmarkReport(
        github_clone=30.0,
        drive_fuse_cp=40.0,
        drive_fuse_tar=90.0,
        drive_api=110.0,
        hf_xet=450.0,
        hf_transfer=320.0,
        drive_flush_latency_s=4.0,
        cold_read_verified=True,
    )
    rec = recommend_storage_strategy(rep)
    assert rec.base_weights_channel == "hf_xet"
    assert rec.base_weights_source == "huggingface_hub:hf_xet"
    assert rec.code_source == "github:shallow_clone"
    assert rec.datasets_strategy == "drive_tar_stream_to_local_ssd"
    assert rec.checkpoints_strategy == "drive_adapter_only_902mb"
    assert rec.use_drive_api_commit is False
    assert rec.checkpoint_commit_method == "drive_fuse_with_flush_and_unmount"
    assert rec.estimated_70gb_load_minutes is not None and rec.estimated_70gb_load_minutes < 5.0
    assert rec.placement_rules["google_drive_30tb"]["project_folder_id"] == (
        DEFAULT_DRIVE_PROJECT_FOLDER_ID
    )


def test_recommend_storage_drive_wins_when_hf_throttled_and_high_flush_warns() -> None:
    rep = TransferBenchmarkReport(
        github_clone=25.0,
        drive_fuse_cp=35.0,
        drive_fuse_tar=180.0,
        drive_api=160.0,
        hf_xet=20.0,
        hf_transfer=0.0,  # stalled channel excluded from winners
        drive_flush_latency_s=22.0,
        cold_read_verified=False,
    )
    rec = recommend_storage_strategy(rep)
    assert rec.base_weights_channel == "drive_fuse_tar"
    assert rec.base_weights_source == "google_drive:drive_fuse_tar"
    assert rec.use_drive_api_commit is True
    assert rec.checkpoint_commit_method == "drive_api"
    joined_warnings = " ".join(rec.warnings).lower()
    assert "flush latency" in joined_warnings
    assert "throttled" in joined_warnings
    assert "cold_read_verified" in joined_warnings
    assert "0.0 mb/s" in joined_warnings
    assert ".tar" in joined_warnings


def test_local_transfer_microbench_and_analyze_file(tmp_path: Path) -> None:
    assert math.isclose(measure_transfer_mb_s(10 * 1024 * 1024, 2.0), 5.0)
    with pytest.raises(BenchmarkValidationError):
        measure_transfer_mb_s(-1, 1.0)
    with pytest.raises(BenchmarkValidationError):
        measure_transfer_mb_s(1024, 0.0)

    micro = run_local_transfer_microbench(
        tmp_path / "micro", payload_bytes=262_144, small_file_count=16
    )
    assert micro["total_bytes"] == 262_144
    assert micro["cp_mb_s"] > 0.0
    assert micro["tar_extract_mb_s"] > 0.0

    in_file = tmp_path / "in_bench.json"
    out_file = tmp_path / "out_plan.json"
    in_file.write_text(
        json.dumps(
            {
                "github_clone": 40.0,
                "drive_fuse_tar": 140.0,
                "hf_xet": 300.0,
                "drive_flush_latency_s": 5.0,
            }
        ),
        encoding="utf-8",
    )
    analyzed = analyze_benchmark_file(in_file, out_file)
    assert out_file.is_file()
    assert analyzed["recommendation"]["base_weights_channel"] == "hf_xet"


def test_drive_sync_constants_and_oauth_scope_diagnostics() -> None:
    assert DEFAULT_DRIVE_PROJECT_FOLDER_ID == os.environ.get(
        "STRATAQ_DRIVE_FOLDER_ID", "YOUR_STRATAQ_DRIVE_FOLDER_ID"
    )
    assert DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID == os.environ.get(
        "STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID", "YOUR_COLAB_NOTEBOOKS_FOLDER_ID"
    )
    assert COLAB_NOTEBOOK_MIME_TYPE == "application/vnd.google.colaboratory"
    assert len(DRIVE_PROJECT_SUBDIRS) == 10

    # Verbatim survey_infra_3 403 scope error
    d403 = diagnose_drive_error(
        "listing shared drives: googleapi: Error 403: Request had insufficient authentication "
        "scopes., reason: ACCESS_TOKEN_SCOPE_INSUFFICIENT",
        returncode=1,
    )
    assert d403.category == "scope_insufficient_403"
    assert d403.is_scope_issue is True
    assert d403.suspected_scope == "drive.file"

    # Verbatim survey_infra_3 404 on folder while quota works -> drive.file scope issue
    d404_scope = diagnose_drive_error(
        f"getting info: googleapi: Error 404: File not found: {DEFAULT_DRIVE_PROJECT_FOLDER_ID}., notFound",
        returncode=1,
        folder_id=DEFAULT_DRIVE_PROJECT_FOLDER_ID,
        quota_ok=True,
        shared_drives_error="Error 403: ACCESS_TOKEN_SCOPE_INSUFFICIENT",
        full_scope_verified=False,
    )
    assert d404_scope.category == "drive_file_scope_404"
    assert d404_scope.is_scope_issue is True

    # 404 when full scope IS verified -> not_found_404 (wrong folder ID / account)
    d404_real = diagnose_drive_error(
        "Error 404: File not found: badid",
        returncode=1,
        folder_id="badid",
        full_scope_verified=True,
    )
    assert d404_real.category == "not_found_404"
    assert d404_real.is_scope_issue is False

    # 401 auth required & 127 binary missing & healthy 0
    assert diagnose_drive_error("Error 401: Bad credentials", returncode=1).category == "auth_required"
    assert diagnose_drive_error("gdrive binary not found", returncode=127).category == "binary_missing"
    assert diagnose_drive_error("", "", 0).category == "ok"


def test_drive_ensure_layout_idempotent_mocked() -> None:
    remote_folders: list[dict[str, Any]] = [
        {"id": "fid_weights", "name": "weights", "mimeType": DRIVE_FOLDER_MIME_TYPE},
        {"id": "fid_logs", "name": "logs", "mimeType": DRIVE_FOLDER_MIME_TYPE},
    ]
    recorded: list[tuple[str, ...]] = []
    counter = 0

    def _fake_runner(cmd: Sequence[str]) -> CommandResult:
        nonlocal counter
        tcmd = tuple(cmd)
        recorded.append(tcmd)
        if tcmd[1:3] == ("readonly", "ls"):
            return CommandResult(tcmd, 0, stdout=json.dumps(remote_folders))
        if tcmd[1:3] == ("mutate", "mkdir"):
            name = tcmd[3]
            counter += 1
            new_obj = {"id": f"fid_new_{counter}", "name": name, "mimeType": DRIVE_FOLDER_MIME_TYPE}
            remote_folders.append(new_obj)
            return CommandResult(tcmd, 0, stdout=json.dumps(new_obj))
        raise AssertionError(f"Unexpected command: {tcmd}")

    client = DriveSyncClient(runner=_fake_runner)
    res1 = client.ensure_drive_layout()
    assert res1.ok is True
    assert set(res1.existing.keys()) == {"weights", "logs"}
    assert len(res1.created) == 8
    assert set(res1.subdirs.keys()) == set(DRIVE_PROJECT_SUBDIRS)

    # Second call MUST perform ZERO mkdir calls (strictly idempotent)!
    recorded.clear()
    res2 = client.ensure_drive_layout()
    assert res2.ok is True
    assert res2.created == {}
    assert len(res2.existing) == 10
    assert not any(c[1:3] == ("mutate", "mkdir") for c in recorded)


def test_drive_push_notebooks_uses_colab_mime_and_updates_in_place(tmp_path: Path) -> None:
    nb_dir = tmp_path / "nbs"
    nb_dir.mkdir()
    for name in ("00_a.ipynb", "01_b.ipynb"):
        (nb_dir / name).write_text(
            json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": []}),
            encoding="utf-8",
        )

    remote_items: list[dict[str, Any]] = [
        {"id": "nb_existing_00", "name": "00_a.ipynb", "mimeType": COLAB_NOTEBOOK_MIME_TYPE}
    ]
    recorded: list[tuple[str, ...]] = []

    def _fake_runner(cmd: Sequence[str]) -> CommandResult:
        tcmd = tuple(cmd)
        recorded.append(tcmd)
        if tcmd[1:3] == ("readonly", "ls"):
            return CommandResult(tcmd, 0, stdout=json.dumps(remote_items))
        if tcmd[1:3] == ("mutate", "update"):
            return CommandResult(tcmd, 0, stdout=json.dumps({"id": tcmd[3]}))
        if tcmd[1:3] == ("mutate", "upload"):
            return CommandResult(tcmd, 0, stdout=json.dumps({"id": "nb_new_01"}))
        raise AssertionError(f"Unexpected command: {tcmd}")

    client = DriveSyncClient(runner=_fake_runner)
    res = client.push_notebooks(nb_dir)
    assert res.ok is True
    assert res.updated_count == 1
    assert res.uploaded_count == 1

    # Verify exact Colab Notebooks folder ID & MIME type on both commands!
    upd_cmds = [c for c in recorded if c[1:3] == ("mutate", "update")]
    up_cmds = [c for c in recorded if c[1:3] == ("mutate", "upload")]
    assert len(upd_cmds) == 1
    assert "--mime-type" in upd_cmds[0] and COLAB_NOTEBOOK_MIME_TYPE in upd_cmds[0]
    assert len(up_cmds) == 1
    assert "--parent" in up_cmds[0] and DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID in up_cmds[0]
    assert "--mime-type" in up_cmds[0] and COLAB_NOTEBOOK_MIME_TYPE in up_cmds[0]


def test_drive_pull_uses_out_flag_and_enforces_local_zero_bloat_and_path_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[tuple[str, ...]] = []

    def _fake_runner(cmd: Sequence[str]) -> CommandResult:
        tcmd = tuple(cmd)
        recorded.append(tcmd)
        if tcmd[1:3] == ("readonly", "ls"):
            return CommandResult(
                tcmd,
                0,
                stdout=json.dumps(
                    [
                        {"id": "f1", "name": "eval_report.json", "mimeType": "application/json"},
                    ]
                ),
            )
        if tcmd[1:3] == ("readonly", "download"):
            assert "--out" in tcmd
            assert "--output" not in tcmd
            out_idx = tcmd.index("--out") + 1
            Path(tcmd[out_idx]).write_text('{"ok": true}\n', encoding="utf-8")
            return CommandResult(tcmd, 0, stdout="")
        raise AssertionError(f"Unexpected command: {tcmd}")

    client = DriveSyncClient(runner=_fake_runner)
    dst = tmp_path / "pulled"
    res1 = client.pull(dst)
    assert res1.ok is True
    assert res1.downloaded_count == 1
    assert (dst / "eval_report.json").is_file()

    # Overwrite=False skips existing file cleanly
    res2 = client.pull(dst, overwrite=False)
    assert res2.skipped_count == 1
    assert res2.downloaded_count == 0

    # Local Zero-Bloat guard blocks pulling weights/ or hf_cache/ on non-Colab machines!
    # Force non-Colab detection so this check is deterministic even when pytest runs on Colab.
    monkeypatch.setattr(drive_sync_mod, "_is_colab_environment", lambda: False)
    with pytest.raises(DriveValidationError, match="Zero-Bloat"):
        client.pull(dst, remote_subdir="weights")
    with pytest.raises(DriveValidationError, match="Zero-Bloat"):
        client.pull(dst, remote_subdir="hf_cache/hub")

    # Path traversal remote filename blocked!
    def _evil_runner(cmd: Sequence[str]) -> CommandResult:
        tcmd = tuple(cmd)
        return CommandResult(
            tcmd,
            0,
            stdout=json.dumps([{"id": "evil", "name": "../escape.txt", "mimeType": "text/plain"}]),
        )

    evil_client = DriveSyncClient(runner=_evil_runner)
    with pytest.raises(DriveValidationError, match="Unsafe remote filename"):
        evil_client.pull(tmp_path / "safe_dst")

    # Flag injection on folder_id blocked!
    with pytest.raises(DriveValidationError):
        DriveSyncClient(project_folder_id="--help")
    with pytest.raises(DriveValidationError):
        DriveSyncClient(project_folder_id="../evil")


def test_drive_dry_run_executes_zero_subprocesses_and_cli_sync_dry_run(tmp_path: Path) -> None:
    called = False

    def _never_called(_cmd: Sequence[str]) -> CommandResult:
        nonlocal called
        called = True
        raise AssertionError("dry_run=True must NEVER invoke runner!")

    res_status = run_drive_sync_action("status", dry_run=True, runner=_never_called)
    assert res_status["ok"] is True
    assert res_status["dry_run"] is True
    assert len(res_status["planned_commands"]) >= 6
    assert called is False

    res_layout = run_drive_sync_action("ensure-layout", dry_run=True, runner=_never_called)
    assert res_layout["ok"] is True
    assert len(res_layout["commands"]) == 10
    assert called is False

    # CLI sync-drive --dry-run smoke
    cp = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "sync-drive",
            "--action",
            "ensure-layout",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0, cp.stdout + cp.stderr
    out = json.loads(cp.stdout)
    assert out["ok"] is True
    assert out["dry_run"] is True
    assert out["folder_id"] == DEFAULT_DRIVE_PROJECT_FOLDER_ID
