---
name: colab-autonomous-gpu
description: Google Colab GPU orchestration guide for StrataQ (Stratified QSA Evolving Tensor Memory for Qwen/Qwen4-35B-A3B, clean-room MIT lineage from MemT-1.0 arXiv:2610.26825v3) via Colab Hosted MCP (https://colaboratory.googleapis.com/mcp) and google-colab-cli with lightweight local checkouts, 300s-safe async launch/poll, Google Drive cloud staging, and two-layer GPU cleanup.
---

# StrataQ Google Colab GPU Orchestration

Operational reference for running **StrataQ** (`strataq`, repository `CHEN-CR-JS/StrataQ`,
clean-room MIT lineage crediting original `MemT-1.0` `arXiv:2610.26825v3` / `MemTensor/MemT-1.0`)
on Google Colab GPUs via Hosted MCP, `google-colab-cli`, Colab Terminal (`agy`), or notebooks.

## 1. Lightweight Local Workspace & Cloud Data Flow
- Keep your local checkout **lightweight**: store only the git repository, optional CLI tooling,
  and compact JSON reports locally.
- Keep large artifacts (`Qwen/Qwen4-35B-A3B` weights, training datasets, `hf_cache/`, and heavy
  checkpoints) in Google Drive or cloud storage and stream them directly to Colab's ephemeral
  `/content` SSD during remote runs (avoid installing heavy CUDA/PyTorch stacks locally unless
  developing on a local GPU workstation).

## 2. Headless Execution via Colab Hosted MCP & `google-colab-cli`
- Configure **Colab Hosted MCP** using the exact case-sensitive key
  `"serverUrl": "https://colaboratory.googleapis.com/mcp"` (see
  `configs/colab_mcp_config.example.json`) alongside **`google-colab-cli`**.
- Enable the GCP API `colaboratory.googleapis.com` and authenticate with the standalone
  **`colaboratory`** OAuth scope (`https://www.googleapis.com/auth/colaboratory`; standard GCP ADC
  tokens omit this scope and fail with HTTP 403).
- **Windows Note:** `google-colab-cli` relies on POSIX `termios`/`pty`, and static MCP Bearer
  tokens expire after ~60 minutes. On Windows, use a stdlib Streamable HTTP JSON-RPC 2.0 client
  backed by a Desktop OAuth credential file (`drive` + `colaboratory` scopes) stored outside the
  git repo, with exponential backoff on proxy `SSLEOFError`.
- **Alternative Paths:** Colab Terminal (`agy` CLI) or the four checked-in `.ipynb` notebooks
  (`00_infra_benchmark.ipynb`, `01_verify_and_smoke_test.ipynb`, `02_train_strataq_qwen4.ipynb`,
  `03_eval_strataq_qwen4.ipynb`).

## 3. 300-Second MCP Timeout Handling (Async Launch & Poll)
- Colab MCP `execute_code` enforces a **300-second (`MCP_EXECUTE_CODE_TIMEOUT_SECONDS = 300`)**
  per-call timeout.
- Run long downloads, benchmarks, training, and evaluations asynchronously via
  `strataq.colab.headless_runner` (legacy alias `memt_qwen4.colab.headless_runner`) /
  `scripts/colab_headless_run.py` with `0 < mcp_call_budget_seconds < 300` (default `240s`):
  1. `launch_async_job(spec)` -> detached `start_new_session=True`, returning in `< 5s` (`pid`,
     `status.json`, `events.jsonl`, `stdout.log`).
  2. `poll_async_job(job_dir, tail_lines=40)` -> non-blocking liveness, stall, and tail inspection.

## 4. Two-Layer GPU Quota Protection
- **Inner Runtime Cleanup:** Wrap remote workloads in `run_quota_safe_job` (or a single-cell
  `subprocess.Popen` controller) with wall-clock and stall watchdogs, atomic `status.json` +
  `DONE.sha256`, `google.colab.drive.flush_and_unmount()` (instead of `os.sync()`), optional Drive
  REST API commit when flush latency `>= 15s`, and unconditional `google.colab.runtime.unassign()`
  in `finally:`.
- **Headless Drive Transport:** In headless MCP sessions, `google.colab.drive.mount()` can block
  waiting for interactive consent. Prefer **Google Drive REST API v3** directly (12-stream HTTP
  Range downloads reach `167–330 MiB/s` with 4 MiB buffers), uploading a short-lived token to
  `drive_access_tok.json` -> `.drive_access_tok` (`0600`) -> `unlink()` into memory, with a
  30-minute refresh loop for jobs exceeding 45 minutes.
- **Outer Caller Cleanup:** Wrap every `create_runtime` session in `run_with_outer_teardown` so
  `delete_runtime` (Colab MCP `delete_runtime` / `google-colab-cli runtime delete`) always executes
  in `finally:` on completion, failure, stall, timeout, or `KeyboardInterrupt`. On Windows hosts,
  acquire `SetThreadExecutionState(ES_SYSTEM_REQUIRED)` during long remote polls so system sleep
  does not leave allocated runtimes orphaned.

## 5. Configurable Google Drive Layout
- Project folder `StrataQ` (configure via `STRATAQ_DRIVE_FOLDER_ID`): **`YOUR_STRATAQ_DRIVE_FOLDER_ID`**
  - Canonical 10 subdirectories: `weights/`, `checkpoints/`, `datasets/`, `hf_cache/`, `wheels/`,
    `logs/`, `eval_reports/`, `snapshots/`, `benchmarks/`, `workspace_mirror/`.
- `Colab Notebooks` folder (configure via `STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID`): **`YOUR_COLAB_NOTEBOOKS_FOLDER_ID`**
  - Upload `.ipynb` files with `--mime-type application/vnd.google.colaboratory`.

## 6. `Qwen/Qwen4-35B-A3B` Hardware & StrataQ Architectural Guards
- Escalate compute progressively:
  1. CPU (`00_infra_benchmark`): measure transfer speeds and pre-stage weights, pre-tokenized
     `.jsonl.gz` datasets (`--build-dataset-only`), and offline delta wheels.
  2. Standard GPU (`L4` / `T4`): `01_verify_and_smoke_test` (`transformers>=5.27.1`, synthetic ~5M
     proxy, live `AutoConfig`).
  3. Premium GPU (`Qwen4-35B-A3B-FP8` & `BF16`):
     - **Preferred (Native FP8):** `G4_96GB` (`sm_120`, 95 GiB VRAM) or `H100_80GB` (`sm_90`).
     - **Fallback:** `A100_80GB` (`SHAPE_HIGHMEM`; `sm_80` dequantizes FP8->BF16 and uses 10-layer
       CPU offload). Supports `--stop-trigger-file` graceful checkpoint migration.
     - **Insufficient for 35B FP8:** `A100 SHAPE_STANDARD` (40 GB) and single-chip Colab TPUs
       (`V5E1` 16 GB / `V6E1` 32 GB).
- Architectural invariants:
  - `transformers>=5.27.1` and `attn_implementation="sdpa"` (never `flash_attention_2`).
  - `ple_device="cpu"`, `sharded_ple_loader=True`, and CPU-resident PLE materialization.
  - Separate `output_gate_type`: backbone GDN `"sigmoid"` vs. StrataQ `"silu"` (`SoftCapSiLU(tau=2.0)`).
  - Pure-tensor L1/L2 invariants: `best_strataq_adapter.safetensors` (`38.77 MiB` BF16, `20,321,460`
    params on 10 QSA layers `{3,7,...,39}`), `<= 320 MiB` active L1 (`strataq-memory-v3` / legacy
    `memt-memory-v3`), zero `.text`/`.token_ids` on `StrataQL2Page`, `lifecycle="evolving"` (`HEAD`
    + Stage A `< 2 ms` anchor thinning + Stage B `Changelog` merge), and legacy ~902 MB / 40 MiB
    `memt-memory-v1` compatibility.

## 7. Quick CLI Recipes
```bash
# Use `python` on Windows PowerShell and `python3` on Linux/Colab.
# Validate Colab automation files & all 4 notebooks
python scripts/colab_headless_run.py validate-kit

# Plan GPU VRAM/RAM/disk requirements for Qwen4-35B-A3B before provisioning
PYTHONPATH=src python -m strataq plan-resources --config configs/qwen4_35b_a3b_fp8_strataq.json --gpu G4_96GB --mode train --json

# Render 300s-safe Colab MCP snippets or google-colab-cli / agy commands
python scripts/colab_headless_run.py render-mcp --job-id bench-01 --work-dir /content/work --drive-output-dir /content/drive/MyDrive/StrataQ/benchmarks --gpu-sku CPU -- python3 -V
python scripts/colab_headless_run.py render-cli --job-id train-01 --work-dir /content/work --drive-output-dir /content/drive/MyDrive/StrataQ/checkpoints --gpu-sku G4_96GB -- python3 -m strataq train --config configs/qwen4_35b_a3b_fp8_strataq.json --stage cpt

# Rebuild & AST-validate all 4 notebooks
python scripts/colab_headless_run.py build-notebooks --output-dir notebooks --verify

# Preview Google Drive layout safely (--dry-run)
python scripts/colab_headless_run.py sync-drive --action ensure-layout --dry-run
```

## 8. Live GPU Runbook
Before provisioning paid GPUs for training, dataset staging, evolving-memory evaluation, or elastic
GPU migration, see [references/real_hardware_runbook.md](./references/real_hardware_runbook.md) for
field-tested recipes covering Drive REST token refresh, 12-stream staging, CPU-resident PLE hooks,
and PyTorch/HF runtime caveats.
