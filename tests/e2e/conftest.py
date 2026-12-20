"""Shared pytest configuration, markers, and fixtures for StrataQ E2E tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from . import harness


def pytest_configure(config: pytest.Config) -> None:
    """Register all custom E2E tier and runtime markers."""
    for marker_spec in (
        "tier1: Tier 1 E2E happy-path feature coverage tests (F1-F18).",
        "tier2: Tier 2 E2E boundary, corner, and adversarial tests (F1-F18).",
        "tier3: Tier 3 E2E cross-feature pairwise combination tests.",
        "tier4: Tier 4 E2E real-world application workflow tests (W1-W10).",
        "torch: Tests requiring PyTorch runtime (auto-skipped if absent).",
        "transformers: Tests requiring Hugging Face transformers runtime.",
    ):
        config.addinivalue_line("markers", marker_spec)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Absolute path to the repository root."""
    return harness.REPO_ROOT


@pytest.fixture(scope="session")
def configs_dir() -> Path:
    """Absolute path to ``configs/``."""
    return harness.CONFIGS_DIR


@pytest.fixture(scope="session")
def notebooks_dir() -> Path:
    """Absolute path to ``notebooks/``."""
    return harness.NOTEBOOKS_DIR


@pytest.fixture(scope="session")
def scripts_dir() -> Path:
    """Absolute path to ``scripts/``."""
    return harness.SCRIPTS_DIR


@pytest.fixture
def e2e_workspace(tmp_path: Path) -> Path:
    """Fresh, isolated per-test temporary working directory."""
    workspace = tmp_path / "e2e_workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


@pytest.fixture
def sample_benchmark_json(e2e_workspace: Path) -> Path:
    """Per-test JSON file containing a valid sample transfer benchmark report."""
    report_path = e2e_workspace / "benchmark_results.json"
    report_path.write_text(
        json.dumps(harness.build_sample_benchmark_report_dict(), indent=2),
        encoding="utf-8",
    )
    return report_path


@pytest.fixture
def hook_recorder() -> harness.RuntimeHookRecorder:
    """Fresh per-test Colab runtime hook recorder."""
    return harness.RuntimeHookRecorder()
