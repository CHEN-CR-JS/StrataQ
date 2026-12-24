"""Unit tests for M5 notebook builder, checked-in .ipynb suite, 10 adversarial AST cases & Method 2A kit."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from strataq.colab import (
    COLAB_MCP_ENDPOINT,
    DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
    DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    DRIVE_PROJECT_SUBDIRS,
)
from strataq.colab.notebook_builder import (
    NOTEBOOK_FILENAMES,
    NotebookValidationError,
    _workload_00_infra_benchmark,
    _workload_02_train_strataq,
    _workload_03_eval_strataq,
    build_all_notebooks,
    colab_github_url,
    validate_notebook,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_SCRIPT = REPO_ROOT / "scripts" / "colab_bootstrap.sh"
MCP_EXAMPLE_PATH = REPO_ROOT / "configs" / "colab_mcp_config.example.json"
SKILL_MD_PATH = REPO_ROOT / ".agents" / "skills" / "colab-autonomous-gpu" / "SKILL.md"
SETUP_DOC_PATH = REPO_ROOT / "docs" / "COLAB_AUTO_SETUP.md"

_CELL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _write_nb(path: Path, nb_obj: dict[str, Any]) -> Path:
    path.write_text(json.dumps(nb_obj, indent=2) + "\n", encoding="utf-8")
    return path


def _make_nb_from_code_cells(code_cells: list[str], *, minor: int = 5) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for idx, src in enumerate(code_cells):
        cid = f"cell-{idx:02d}"
        cell: dict[str, Any] = {
            "cell_type": "code",
            "metadata": {"id": cid},
            "execution_count": None,
            "outputs": [],
            "source": src.splitlines(keepends=True),
        }
        if minor >= 5:
            cell["id"] = cid
        cells.append(cell)
    return {
        "nbformat": 4,
        "nbformat_minor": minor,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "cells": cells,
    }


def _read_nb_all_text(nb_path: Path) -> str:
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    parts: list[str] = []
    for cell in data["cells"]:
        src = cell["source"]
        parts.append("".join(src) if isinstance(src, list) else str(src))
    return "\n".join(parts)


def test_build_all_notebooks_deterministic_and_valid(tmp_path: Path) -> None:
    dir_a = tmp_path / "build_a"
    dir_b = tmp_path / "build_b"
    built_a = build_all_notebooks(dir_a, verify=True)
    built_b = build_all_notebooks(dir_b, verify=True)

    assert tuple(built_a.keys()) == NOTEBOOK_FILENAMES
    for name in NOTEBOOK_FILENAMES:
        bytes_a = built_a[name].read_bytes()
        bytes_b = built_b[name].read_bytes()
        assert bytes_a == bytes_b, f"Non-deterministic notebook build for {name}"

        nb = json.loads(bytes_a.decode("utf-8"))
        assert nb["nbformat"] == 4
        assert nb["nbformat_minor"] == 5
        ids = [c["id"] for c in nb["cells"]]
        assert len(ids) == len(set(ids))
        for cid in ids:
            assert _CELL_ID_RE.match(cid)

        rep = validate_notebook(built_a[name], raise_on_error=True)
        assert rep.valid is True
        assert rep.ok is True
        assert bool(rep) is True
        # Dict-compatible access
        assert rep["valid"] is True
        assert rep["ok"] is True
        assert "errors" in rep
        assert rep.get("flush_precedes_unassign") is True
        assert rep.has_subprocess_controller is True
        assert rep.has_base_exception_handler is True
        assert rep.has_drive_flush_in_finally is True
        assert rep.has_runtime_unassign_in_finally is True
        assert rep.flush_precedes_unassign is True
        assert rep.warnings == ()


def test_repo_checked_in_notebooks_match_builder_and_validate(tmp_path: Path) -> None:
    rebuilt = build_all_notebooks(tmp_path / "fresh", verify=True)
    for name in NOTEBOOK_FILENAMES:
        checked_in = REPO_ROOT / "notebooks" / name
        assert checked_in.is_file(), f"Missing checked-in notebook: {checked_in}"
        rep = validate_notebook(checked_in, raise_on_error=True)
        assert rep.valid is True
        assert checked_in.read_bytes().replace(b"\r\n", b"\n") == rebuilt[name].read_bytes().replace(
            b"\r\n", b"\n"
        ), f"Checked-in notebook {name} drifted from deterministic notebook_builder output!"


def test_all_notebook_code_cells_and_embedded_workloads_parse_pure_python() -> None:
    for name in NOTEBOOK_FILENAMES:
        nb = json.loads((REPO_ROOT / "notebooks" / name).read_text(encoding="utf-8"))
        found_workload = False
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            for line in code.splitlines():
                stripped = line.lstrip()
                assert not stripped.startswith("!"), f"Shell magic '!' in {name} cell {idx}"
                assert not stripped.startswith("%"), f"IPython magic '%' in {name} cell {idx}"
            tree = ast.parse(code, filename=f"{name}:cell[{idx}]")
            # Also parse embedded WORKLOAD_SCRIPT constant via ast.parse!
            for node in tree.body:
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "WORKLOAD_SCRIPT"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    found_workload = True
                    ast.parse(node.value.value, filename=f"{name}:WORKLOAD_SCRIPT")
                    assert "os.sync(" not in node.value.value
        assert found_workload, f"Missing embedded WORKLOAD_SCRIPT in {name}"


def test_notebook_workloads_handle_missing_nvidia_smi_on_cpu_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing_binary(*_args: Any, **_kwargs: Any) -> Any:
        raise FileNotFoundError("No such file or directory: 'nvidia-smi'")

    # 1. Workload 00: _run_cmd returns (127, "") on FileNotFoundError (CPU runtime w/o nvidia-smi)
    ns00: dict[str, Any] = {"__name__": "workload_00_test"}
    exec(compile(_workload_00_infra_benchmark(), "workload_00.py", "exec"), ns00)
    assert ns00["_run_cmd"](["__definitely_missing_binary_memt_00__"]) == (127, "")
    monkeypatch.setattr(ns00["subprocess"], "run", _missing_binary)
    assert ns00["_run_cmd"](
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    ) == (127, "")

    # 2. Workloads 02 & 03: _detect_gpu_sku returns "CPU" when nvidia-smi is absent
    for label, builder_fn in (
        ("workload_02.py", _workload_02_train_strataq),
        ("workload_03.py", _workload_03_eval_strataq),
    ):
        ns: dict[str, Any] = {"__name__": f"{label}_test"}
        exec(compile(builder_fn(), label, "exec"), ns)
        monkeypatch.setattr(ns["subprocess"], "run", _missing_binary)
        assert ns["_detect_gpu_sku"]() == "CPU"


def test_four_notebook_domain_contracts() -> None:
    # 00_infra_benchmark: CPU-only (NO accelerator key!)
    nb00_path = REPO_ROOT / "notebooks" / "00_infra_benchmark.ipynb"
    nb00 = json.loads(nb00_path.read_text(encoding="utf-8"))
    assert "accelerator" not in nb00["metadata"]
    assert "accelerator" not in nb00["metadata"].get("colab", {})
    txt00 = _read_nb_all_text(nb00_path)
    for tok in (
        "git",
        "--depth",
        "drive_fuse_cp_mb_s",
        "drive_fuse_tar_mb_s",
        "drive_api_mb_s",
        "hf_xet_mb_s",
        "hf_transfer_mb_s",
        "benchmark_results.json",
        "benchmarks",
    ):
        assert tok in txt00, f"00_infra_benchmark missing {tok!r}"

    # 01_verify_and_smoke_test: standard GPU
    nb01_path = REPO_ROOT / "notebooks" / "01_verify_and_smoke_test.ipynb"
    nb01 = json.loads(nb01_path.read_text(encoding="utf-8"))
    assert nb01["metadata"]["colab"]["accelerator"] == "GPU"
    assert nb01["metadata"]["colab"]["gpuClass"] == "standard"
    txt01 = _read_nb_all_text(nb01_path)
    for tok in (
        "5.27.1",
        "configs/qwen4_tiny_synthetic_strataq.json",
        "configs/qwen4_35b_a3b_strataq.json",
        "Qwen/Qwen4-35B-A3B",
        "sdpa",
        "output_gate_type",
        "logs",
    ):
        assert tok in txt01, f"01_verify_and_smoke_test missing {tok!r}"

    # 02_train_strataq_qwen4: premium GPU, auto-SKU, CPU PLE offload, resume
    nb02_path = REPO_ROOT / "notebooks" / "02_train_strataq_qwen4.ipynb"
    nb02 = json.loads(nb02_path.read_text(encoding="utf-8"))
    assert nb02["metadata"]["colab"]["accelerator"] == "GPU"
    assert nb02["metadata"]["colab"]["gpuClass"] == "premium"
    txt02 = _read_nb_all_text(nb02_path)
    for tok in (
        "G4_96GB",
        "A100_80GB",
        "H100_80GB",
        "A100_40GB",
        "ple_device",
        "sharded_ple_loader",
        "cpt",
        "distill",
        "memt_block.safetensors",
        "checkpoints",
        "--resume-from",
    ):
        assert tok in txt02, f"02_train_strataq_qwen4 missing {tok!r}"

    # 03_eval_strataq_qwen4: premium GPU, 40 MiB snapshot, eval_reports
    nb03_path = REPO_ROOT / "notebooks" / "03_eval_strataq_qwen4.ipynb"
    nb03 = json.loads(nb03_path.read_text(encoding="utf-8"))
    assert nb03["metadata"]["colab"]["accelerator"] == "GPU"
    assert nb03["metadata"]["colab"]["gpuClass"] == "premium"
    txt03 = _read_nb_all_text(nb03_path)
    for tok in (
        "memt_block.safetensors",
        "checkpoints",
        "kitten_named_memmy",
        "abstention",
        "41_943_040",
        "eval_reports",
        "snapshots",
    ):
        assert tok in txt03, f"03_eval_strataq_qwen4 missing {tok!r}"


# --- 10 Adversarial / Negative AST Validation Tests ---


def test_validate_notebook_neg_01_schema_errors(tmp_path: Path) -> None:
    # Bad JSON
    bad_json = tmp_path / "bad.ipynb"
    bad_json.write_text("{broken", encoding="utf-8")
    with pytest.raises(NotebookValidationError):
        validate_notebook(bad_json)

    # Wrong nbformat
    wrong_fmt = _write_nb(
        tmp_path / "fmt3.ipynb",
        {"nbformat": 3, "nbformat_minor": 0, "metadata": {}, "cells": []},
    )
    with pytest.raises(NotebookValidationError):
        validate_notebook(wrong_fmt)

    # Duplicate cell IDs
    dup_nb = _make_nb_from_code_cells(["x = 1", "y = 2"])
    dup_nb["cells"][1]["id"] = dup_nb["cells"][0]["id"]
    dup_path = _write_nb(tmp_path / "dup.ipynb", dup_nb)
    rep = validate_notebook(dup_path, raise_on_error=False)
    assert rep.valid is False
    assert any("Duplicate cell id" in e for e in rep.errors)

    # Markdown cell with illegal outputs
    md_nb = _make_nb_from_code_cells(
        [
            "import subprocess\n"
            "try:\n"
            "    subprocess.Popen(['echo'])\n"
            "finally:\n"
            "    drive.flush_and_unmount()\n"
            "    runtime.unassign()\n"
        ]
    )
    md_nb["cells"].insert(
        0,
        {
            "id": "md-0",
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# Title\n"],
            "outputs": [],
        },
    )
    with pytest.raises(NotebookValidationError, match="outputs"):
        validate_notebook(_write_nb(tmp_path / "md_outputs.ipynb", md_nb))


def test_validate_notebook_neg_02_ipython_shell_and_magic_rejected(tmp_path: Path) -> None:
    for magic_src in ("!pip install torch\n", "%cd /content\n"):
        p = _write_nb(tmp_path / "magic.ipynb", _make_nb_from_code_cells([magic_src]))
        with pytest.raises(NotebookValidationError, match="pure Python"):
            validate_notebook(p)


def test_validate_notebook_neg_03_comment_and_string_spoofing_rejected(tmp_path: Path) -> None:
    spoof = (
        "# try:\n"
        "#     subprocess.Popen(['python'])\n"
        "# finally:\n"
        "#     drive.flush_and_unmount()\n"
        "#     runtime.unassign()\n"
        "fake = '''try:\n    subprocess.Popen(['x'])\nfinally:\n"
        "    drive.flush_and_unmount()\n    runtime.unassign()\n'''\n"
    )
    p = _write_nb(tmp_path / "spoof.ipynb", _make_nb_from_code_cells([spoof]))
    rep = validate_notebook(p, raise_on_error=False)
    assert rep.valid is False
    assert rep.has_subprocess_controller is False
    assert rep.has_drive_flush_in_finally is False
    assert rep.has_runtime_unassign_in_finally is False


def test_validate_notebook_neg_04_split_cell_teardown_rejected(tmp_path: Path) -> None:
    cell1 = "import subprocess\ntry:\n    subprocess.Popen(['echo', 'hi'])\nfinally:\n    pass\n"
    cell2 = "try:\n    x = 1\nfinally:\n    drive.flush_and_unmount()\n    runtime.unassign()\n"
    p = _write_nb(tmp_path / "split.ipynb", _make_nb_from_code_cells([cell1, cell2]))
    with pytest.raises(NotebookValidationError, match="Split-cell"):
        validate_notebook(p)


def test_validate_notebook_neg_05_unassign_outside_finally_rejected(tmp_path: Path) -> None:
    code = (
        "import subprocess\n"
        "try:\n"
        "    subprocess.Popen(['echo'])\n"
        "    runtime.unassign()\n"
        "except BaseException:\n"
        "    runtime.unassign()\n"
        "finally:\n"
        "    drive.flush_and_unmount()\n"
    )
    p = _write_nb(tmp_path / "outside_finally.ipynb", _make_nb_from_code_cells([code]))
    with pytest.raises(NotebookValidationError, match="runtime.unassign"):
        validate_notebook(p)


def test_validate_notebook_neg_06_missing_flush_even_with_os_sync_rejected(tmp_path: Path) -> None:
    code = (
        "import os, subprocess\n"
        "try:\n"
        "    subprocess.Popen(['echo'])\n"
        "finally:\n"
        "    os.sync()\n"
        "    runtime.unassign()\n"
    )
    p = _write_nb(tmp_path / "os_sync.ipynb", _make_nb_from_code_cells([code]))
    rep = validate_notebook(p, raise_on_error=False)
    assert rep.valid is False
    assert any("os.sync" in e for e in rep.errors)
    assert any("flush_and_unmount" in e for e in rep.errors)


def test_validate_notebook_neg_07_wrong_finally_order_rejected(tmp_path: Path) -> None:
    code = (
        "import subprocess\n"
        "try:\n"
        "    subprocess.Popen(['echo'])\n"
        "finally:\n"
        "    runtime.unassign()\n"
        "    drive.flush_and_unmount()\n"
    )
    p = _write_nb(tmp_path / "wrong_order.ipynb", _make_nb_from_code_cells([code]))
    rep = validate_notebook(p, raise_on_error=False)
    assert rep.valid is False
    assert rep.flush_precedes_unassign is False
    assert any("precede" in e for e in rep.errors)


def test_validate_notebook_neg_08_dead_code_and_uncalled_def_bypass_rejected(
    tmp_path: Path,
) -> None:
    code_if_false = (
        "import subprocess\n"
        "try:\n"
        "    subprocess.Popen(['echo'])\n"
        "finally:\n"
        "    drive.flush_and_unmount()\n"
        "    if False:\n"
        "        runtime.unassign()\n"
    )
    with pytest.raises(NotebookValidationError):
        validate_notebook(_write_nb(tmp_path / "dead_if.ipynb", _make_nb_from_code_cells([code_if_false])))

    code_uncalled_def = (
        "import subprocess\n"
        "try:\n"
        "    subprocess.Popen(['echo'])\n"
        "finally:\n"
        "    drive.flush_and_unmount()\n"
        "    def _cleanup():\n"
        "        runtime.unassign()\n"
    )
    with pytest.raises(NotebookValidationError):
        validate_notebook(
            _write_nb(tmp_path / "dead_def.ipynb", _make_nb_from_code_cells([code_uncalled_def]))
        )


def test_validate_notebook_neg_09_missing_subprocess_popen_rejected(tmp_path: Path) -> None:
    code = (
        "try:\n"
        "    x = 1 + 1\n"
        "finally:\n"
        "    drive.flush_and_unmount()\n"
        "    runtime.unassign()\n"
    )
    p = _write_nb(tmp_path / "no_popen.ipynb", _make_nb_from_code_cells([code]))
    with pytest.raises(NotebookValidationError, match="subprocess.Popen"):
        validate_notebook(p)


def test_validate_notebook_neg_10_hardcoded_auto_unassign_false_rejected(tmp_path: Path) -> None:
    code = (
        "import subprocess\n"
        "AUTO_UNASSIGN = False\n"
        "try:\n"
        "    subprocess.Popen(['echo'])\n"
        "finally:\n"
        "    drive.flush_and_unmount()\n"
        "    if AUTO_UNASSIGN:\n"
        "        runtime.unassign()\n"
    )
    p = _write_nb(tmp_path / "auto_false.ipynb", _make_nb_from_code_cells([code]))
    with pytest.raises(NotebookValidationError, match="AUTO_UNASSIGN = False"):
        validate_notebook(p)


# --- Method 2A Local Handoff Kit & Bootstrap Static Tests ---


def test_colab_mcp_config_example_valid_antigravity_schema() -> None:
    assert MCP_EXAMPLE_PATH.is_file()
    obj = json.loads(MCP_EXAMPLE_PATH.read_text(encoding="utf-8"))
    assert "mcpServers" in obj
    servers = obj["mcpServers"]
    assert isinstance(servers, dict) and len(servers) >= 1
    found = [v for v in servers.values() if isinstance(v, dict) and v.get("serverUrl") == COLAB_MCP_ENDPOINT]
    assert len(found) == 1
    assert "url" not in found[0]
    headers = found[0].get("headers", {})
    assert "${COLAB_OAUTH_ACCESS_TOKEN}" in headers.get("Authorization", "")
    assert "${GOOGLE_CLOUD_QUOTA_PROJECT}" in headers.get("x-goog-user-project", "")


def test_colab_autonomous_gpu_skill_frontmatter_and_rules() -> None:
    assert SKILL_MD_PATH.is_file()
    assert not (REPO_ROOT / "AGENTS.md").exists()
    assert not (REPO_ROOT / "GEMINI.md").exists()

    text = SKILL_MD_PATH.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    fm_end = text.index("\n---\n", 4)
    frontmatter = text[4:fm_end]
    assert "name: colab-autonomous-gpu" in frontmatter
    assert "description:" in frontmatter
    for token in (
        COLAB_MCP_ENDPOINT,
        "serverUrl",
        "google-colab-cli",
        "colaboratory.googleapis.com",
        "300",
        "create_runtime",
        "delete_runtime",
        "runtime.unassign",
        "flush_and_unmount",
        "YOUR_STRATAQ_DRIVE_FOLDER_ID",
        "YOUR_COLAB_NOTEBOOKS_FOLDER_ID",
        "lightweight",
        "transformers>=5.27.1",
        "sdpa",
        "best_strataq_adapter.safetensors",
        *DRIVE_PROJECT_SUBDIRS,
    ):
        assert token in text, f"SKILL.md missing required directive token: {token!r}"


def test_colab_auto_setup_doc_completeness_and_urls() -> None:
    assert SETUP_DOC_PATH.is_file()
    text = SETUP_DOC_PATH.read_text(encoding="utf-8")
    for name in NOTEBOOK_FILENAMES:
        assert colab_github_url(name) in text
    for subdir in DRIVE_PROJECT_SUBDIRS:
        assert f"{subdir}/" in text
    for token in (
        COLAB_MCP_ENDPOINT,
        "serverUrl",
        "google-colab-cli",
        "colaboratory.googleapis.com",
        "application-default",
        "300",
        "create_runtime",
        "delete_runtime",
        "runtime.unassign",
        "flush_and_unmount",
        "os.sync()",
        "YOUR_STRATAQ_DRIVE_FOLDER_ID",
        "YOUR_COLAB_NOTEBOOKS_FOLDER_ID",
        "lightweight",
        "agy",
        "arXiv:2610.26825v3",
    ):
        assert token in text, f"docs/COLAB_AUTO_SETUP.md missing token: {token!r}"


def test_colab_bootstrap_script_syntax_and_zero_bloat_guard() -> None:
    assert BOOTSTRAP_SCRIPT.is_file()
    # 1. Valid bash syntax
    cp_n = subprocess.run(["bash", "-n", str(BOOTSTRAP_SCRIPT)], capture_output=True, text=True, check=False)
    assert cp_n.returncode == 0, cp_n.stderr

    # 2. --help exits 0
    cp_help = subprocess.run(["bash", str(BOOTSTRAP_SCRIPT), "--help"], capture_output=True, text=True, check=False)
    assert cp_help.returncode == 0
    assert "HF_XET_HIGH_PERFORMANCE=1" in cp_help.stdout

    # 3. Non-Colab guard refuses execution with exit 2 (Local Zero-Bloat Hard Constraint!)
    # Explicitly simulate a non-Colab host so this test never mutates /content on a real Colab VM.
    guard_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"STRATAQ_ALLOW_NON_COLAB", "STRATAQ_DRY_RUN", "MEMT_ALLOW_NON_COLAB", "MEMT_DRY_RUN"}
    }
    guard_env["STRATAQ_SIMULATE_NON_COLAB"] = "1"
    guard_env["MEMT_SIMULATE_NON_COLAB"] = "1"
    cp_guard = subprocess.run(
        ["bash", str(BOOTSTRAP_SCRIPT)],
        capture_output=True,
        text=True,
        env=guard_env,
        check=False,
    )
    assert cp_guard.returncode == 2
    assert "Zero-Bloat" in cp_guard.stderr

    # 4. --dry-run --allow-non-colab exits 0 and prints planned steps (default --system-torch)
    cp_dry = subprocess.run(
        ["bash", str(BOOTSTRAP_SCRIPT), "--dry-run", "--allow-non-colab"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp_dry.returncode == 0, cp_dry.stdout + cp_dry.stderr
    for tok in (
        "uv",
        "wheels",
        "HF_XET_HIGH_PERFORMANCE=1",
        "HF_HOME=/content/hf_cache",
        "transformers>=5.27.1",
        "--system-site-packages",
        "--no-deps",
    ):
        assert tok in cp_dry.stdout, f"colab_bootstrap.sh --dry-run missing {tok!r}"

    # 5. --isolated-venv opt-out switches to clean isolated uv venv without --system-site-packages
    cp_iso = subprocess.run(
        ["bash", str(BOOTSTRAP_SCRIPT), "--dry-run", "--allow-non-colab", "--isolated-venv"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp_iso.returncode == 0, cp_iso.stdout + cp_iso.stderr
    assert "--system-site-packages" not in cp_iso.stdout
    assert "uv venv --python " in cp_iso.stdout
    assert "[colab]" in cp_iso.stdout
