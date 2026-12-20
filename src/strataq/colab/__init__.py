"""Colab quota-safe execution, Method 2A headless MCP/CLI runner, transfer benchmarks & notebooks.

All 6 locked Google Drive & Colab Hosted MCP constants are defined at the top of this module
before any submodule imports so every submodule can safely import them with zero circular imports.
Pure Python 3.11+ standard library only (zero ML/third-party runtime dependencies).
"""

from __future__ import annotations

import os
from typing import Final

# Configurable Google Drive & Colab Hosted MCP constants (defined strictly before submodule imports).
DEFAULT_DRIVE_PROJECT_FOLDER_ID: Final[str] = os.environ.get(
    "STRATAQ_DRIVE_FOLDER_ID", "YOUR_STRATAQ_DRIVE_FOLDER_ID"
)
DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID: Final[str] = os.environ.get(
    "STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID", "YOUR_COLAB_NOTEBOOKS_FOLDER_ID"
)
COLAB_NOTEBOOK_MIME_TYPE: Final[str] = "application/vnd.google.colaboratory"
COLAB_MCP_ENDPOINT: Final[str] = "https://colaboratory.googleapis.com/mcp"
MCP_EXECUTE_CODE_TIMEOUT_SECONDS: Final[int] = 300
DRIVE_PROJECT_SUBDIRS: Final[tuple[str, ...]] = (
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

from strataq.colab.benchmark import (  # noqa: E402
    BASE_WEIGHT_TIE_ORDER,
    BENCHMARK_SCHEMA_VERSION,
    CANONICAL_CHANNEL_FIELDS,
    CHANNEL_ALIASES,
    CRITICAL_FLUSH_LATENCY_S,
    HF_THROTTLE_WARN_MB_S,
    HIGH_FLUSH_LATENCY_WARN_S,
    SMALL_FILE_FUSE_RATIO_THRESHOLD,
    BenchmarkValidationError,
    StorageRecommendation,
    TransferBenchmarkReport,
    analyze_benchmark_file,
    measure_transfer_mb_s,
    recommend_storage_strategy,
    run_local_transfer_microbench,
)
from strataq.colab.controller import (  # noqa: E402
    ColabRunConfig,
    JobResult,
    RuntimeHooks,
    run_quota_safe_job,
)
from strataq.colab.drive_sync import (  # noqa: E402
    COLAB_NOTEBOOKS_FOLDER_URL,
    DRIVE_FOLDER_MIME_TYPE,
    DRIVE_PROJECT_FOLDER_URL,
    HEAVY_LOCAL_SUBDIRS,
    CommandResult,
    CommandRunner,
    DriveItem,
    DriveLayoutResult,
    DriveScopeDiagnosis,
    DriveScopeError,
    DriveSyncClient,
    DriveSyncError,
    DriveSyncResult,
    DriveTransferItem,
    DriveValidationError,
    check_drive_status,
    diagnose_drive_error,
    diagnose_oauth_scope,
    ensure_drive_layout,
    pull_from_drive,
    push_notebooks_to_drive,
    push_to_drive,
    run_drive_sync_action,
)
from strataq.colab.headless_runner import (  # noqa: E402
    REQUIRED_NOTEBOOK_NAMES,
    SUCCESS_JOB_STATES,
    TERMINAL_JOB_STATES,
    AsyncJobHandle,
    AsyncJobStatus,
    HeadlessJobSpec,
    OuterRunResult,
    launch_async_job,
    poll_async_job,
    render_cli_commands,
    render_mcp_launch_snippet,
    render_mcp_poll_snippet,
    run_with_outer_teardown,
    validate_handoff_kit,
)
from strataq.colab.notebook_builder import (  # noqa: E402
    DEFAULT_REPO_SLUG,
    DEFAULT_REPO_URL,
    DRIVE_SUBDIRECTORIES,
    NBFORMAT_MAJOR,
    NBFORMAT_MINOR,
    NOTEBOOK_FILENAMES,
    NotebookValidationError,
    NotebookValidationReport,
    build_all_notebooks,
    build_notebook_dict,
    colab_github_url,
    validate_notebook,
)

__all__ = [
    "AsyncJobHandle",
    "AsyncJobStatus",
    "BASE_WEIGHT_TIE_ORDER",
    "BENCHMARK_SCHEMA_VERSION",
    "BenchmarkValidationError",
    "CANONICAL_CHANNEL_FIELDS",
    "CHANNEL_ALIASES",
    "COLAB_MCP_ENDPOINT",
    "COLAB_NOTEBOOKS_FOLDER_URL",
    "COLAB_NOTEBOOK_MIME_TYPE",
    "CRITICAL_FLUSH_LATENCY_S",
    "ColabRunConfig",
    "CommandResult",
    "CommandRunner",
    "DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID",
    "DEFAULT_DRIVE_PROJECT_FOLDER_ID",
    "DEFAULT_REPO_SLUG",
    "DEFAULT_REPO_URL",
    "DRIVE_FOLDER_MIME_TYPE",
    "DRIVE_PROJECT_FOLDER_URL",
    "DRIVE_PROJECT_SUBDIRS",
    "DRIVE_SUBDIRECTORIES",
    "DriveItem",
    "DriveLayoutResult",
    "DriveScopeDiagnosis",
    "DriveScopeError",
    "DriveSyncClient",
    "DriveSyncError",
    "DriveSyncResult",
    "DriveTransferItem",
    "DriveValidationError",
    "HEAVY_LOCAL_SUBDIRS",
    "HF_THROTTLE_WARN_MB_S",
    "HIGH_FLUSH_LATENCY_WARN_S",
    "HeadlessJobSpec",
    "JobResult",
    "MCP_EXECUTE_CODE_TIMEOUT_SECONDS",
    "NBFORMAT_MAJOR",
    "NBFORMAT_MINOR",
    "NOTEBOOK_FILENAMES",
    "NotebookValidationError",
    "NotebookValidationReport",
    "OuterRunResult",
    "REQUIRED_NOTEBOOK_NAMES",
    "RuntimeHooks",
    "SMALL_FILE_FUSE_RATIO_THRESHOLD",
    "SUCCESS_JOB_STATES",
    "StorageRecommendation",
    "TERMINAL_JOB_STATES",
    "TransferBenchmarkReport",
    "analyze_benchmark_file",
    "build_all_notebooks",
    "build_notebook_dict",
    "check_drive_status",
    "colab_github_url",
    "diagnose_drive_error",
    "diagnose_oauth_scope",
    "ensure_drive_layout",
    "launch_async_job",
    "measure_transfer_mb_s",
    "poll_async_job",
    "pull_from_drive",
    "push_notebooks_to_drive",
    "push_to_drive",
    "recommend_storage_strategy",
    "render_cli_commands",
    "render_mcp_launch_snippet",
    "render_mcp_poll_snippet",
    "run_drive_sync_action",
    "run_local_transfer_microbench",
    "run_quota_safe_job",
    "run_with_outer_teardown",
    "validate_handoff_kit",
    "validate_notebook",
]
