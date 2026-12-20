---
name: colab-autonomous-gpu
description: Method 2A autonomous Google Colab GPU orchestration for StrataQ (Stratified QSA Evolving Tensor Memory for Qwen/Qwen4-35B-A3B, clean-room MIT lineage from MemT-1.0 arXiv:2610.26825v3) via Colab Hosted MCP (https://colaboratory.googleapis.com/mcp) and google-colab-cli with strict local-PC zero-bloat rules, 300s-safe async launch/poll, 30 TB Google Drive storage, and double-layer GPU teardown.
---

# StrataQ Autonomous Google Colab GPU Orchestration (Method 2A)

Follow every rule below strictly whenever operating on **StrataQ** (`strataq`, repository
`CHEN-CR-JS/StrataQ`, clean-room MIT lineage crediting original `MemT-1.0`
`arXiv:2610.26825v3` / `MemTensor/MemT-1.0`) from Local Desktop Antigravity or Colab Terminal (`agy`).

## Rule 1 — Local Machine Zero-Bloat (HARD STOP)
- Keep ONLY the lightweight `git clone` repository (a few MB), lightweight `google-colab-cli`, and
  `mcp_config.json` on the local machine.
- **STRICTLY FORBIDDEN locally (no local weights / zero-bloat):** NEVER download `Qwen/Qwen4-35B-A3B`
  or `Qwen/Qwen4-35B-A3B-FP8` weights, NEVER install heavy PyTorch/CUDA/`transformers` stacks, and
  NEVER store datasets, `hf_cache/`, `best_strataq_adapter.safetensors` (~38.8 MiB), or legacy ~902 MB
  `memt_block.safetensors` checkpoints on the local PC.
- All heavy data MUST flow exclusively between **Google Drive (30 TB) <-> Google Colab ephemeral `/content`**.
  Local Agent only dispatches remote control calls and reads small JSON/text summaries.

## Rule 2 — Method 2A Default Execution Path
- Default execution path: Local Desktop Antigravity (Local Mode — zero GPU burn during coding and
  analysis) + **Colab Hosted MCP** configured with exact case-sensitive key
  `"serverUrl": "https://colaboratory.googleapis.com/mcp"` (see `configs/colab_mcp_config.example.json`)
  and **`google-colab-cli`**.
- Require GCP API `colaboratory.googleapis.com` enabled and standalone **`colaboratory`** OAuth scope
  (`https://www.googleapis.com/auth/colaboratory` via `google-colab-cli`; NEVER use GCP ADC tokens).
- **Windows Local Fallback**: `google-colab-cli` fails on native Windows (`termios`/`pty`), and static MCP
  Bearer tokens expire after 60 minutes. On Windows, drive `https://colaboratory.googleapis.com/mcp` via a
  self-refreshing stdlib Streamable HTTP JSON-RPC 2.0 client backed by Desktop OAuth (`drive` +
  `colaboratory` scopes) with SSL-EOF retries over the system proxy (never modify the user's VPN/TUN app).
- Secondary option: Colab Terminal with pre-installed `agy` CLI. Visual fallback: 4 checked-in `.ipynb`
  notebooks (`00_infra_benchmark.ipynb`, `01_verify_and_smoke_test.ipynb`, `02_train_strataq_qwen4.ipynb`,
  `03_eval_strataq_qwen4.ipynb`).

## Rule 3 — 300-Second MCP Timeout Bypass (Always Async)
- Colab MCP `execute_code` aborts at **300 seconds (`MCP_EXECUTE_CODE_TIMEOUT_SECONDS = 300`)**.
- NEVER run blocking installs, benchmarks, training, or eval commands synchronously inside `execute_code`.
- Always enforce `0 < mcp_call_budget_seconds < 300` (default `240s`) and dispatch via
  `strataq.colab.headless_runner` (legacy shim `memt_qwen4.colab.headless_runner`) / `scripts/colab_headless_run.py`:
  1. `launch_async_job(spec)` -> detached `start_new_session=True`, returns in `< 5s` (`pid`, `status.json`, `events.jsonl`, `stdout.log`).
  2. `poll_async_job(job_dir, tail_lines=40)` -> non-blocking liveness, stall, and tail inspection every 20–60s.

## Rule 4 — Double-Layer GPU Quota-Leak Protection
- **Layer 1 (Inner Runtime):** Wrap every remote workload in `run_quota_safe_job` (or single-cell
  `subprocess.Popen` controller) with wall-clock & stall watchdogs, atomic `status.json` + `DONE.sha256`,
  explicit `google.colab.drive.flush_and_unmount()` (NEVER `os.sync()`!), optional Drive REST API commit
  when flush latency `>= 15s`, and unconditional `google.colab.runtime.unassign()` inside `finally:`.
- **Headless MCP Drive Transport**: In headless Colab MCP sessions, `google.colab.drive.mount()` hangs for
  ~120s. Prefer **Google Drive REST API v3** directly (12-stream Range downloads reach `167–330 MiB/s` with
  4 MiB streaming chunks), injecting short-lived tokens via non-dot `drive_access_tok.json` -> `.drive_access_tok`
  (`0600`) -> `unlink()` into RAM, with a 30-minute proactive refresh loop for jobs > 45 min.
- **Layer 2 (Outer Caller):** Wrap every `create_runtime` session in `run_with_outer_teardown` so
  `delete_runtime` (Colab MCP `delete_runtime` / `google-colab-cli runtime delete`) executes unconditionally
  in `finally:` on completion, failure, stall, timeout, or `KeyboardInterrupt`. Use Windows
  `SetThreadExecutionState(ES_SYSTEM_REQUIRED)` and atomic acquire->launch (`< 15s`) so host sleep never
  orphans GPUs.

## Rule 5 — Configurable Google Drive Hierarchy
- Project folder `StrataQ` (configure via `STRATAQ_DRIVE_FOLDER_ID`): **`YOUR_STRATAQ_DRIVE_FOLDER_ID`**
  - Canonical 10 subdirectories: `weights/`, `checkpoints/`, `datasets/`, `hf_cache/`, `wheels/`,
    `logs/`, `eval_reports/`, `snapshots/`, `benchmarks/`, `workspace_mirror/`.
- `Colab Notebooks` folder (configure via `STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID`): **`YOUR_COLAB_NOTEBOOKS_FOLDER_ID`**
  - Always upload/update `.ipynb` files with `--mime-type application/vnd.google.colaboratory`.

## Rule 6 — `Qwen/Qwen4-35B-A3B` Hardware & StrataQ Architectural Guards
- Escalate compute strictly in order:
  1. CPU (`< 0.01 CU`): `00_infra_benchmark` (Drive FUSE/API vs GitHub vs HF `hf_xet`/`hf_transfer`),
     plus pre-staging weights, pre-tokenized `.jsonl.gz` datasets (`--build-dataset-only`), and offline delta
     wheels to Drive.
  2. Standard GPU (`L4` / `T4`): `01_verify_and_smoke_test` (`transformers>=5.27.1`, synthetic ~5M proxy, live `AutoConfig`).
  3. Premium GPU (live-verified for `Qwen4-35B-A3B-FP8` & `BF16`):
     - **Preferred (Native FP8)**: `G4_96GB` (`sm_120`, 95 GiB VRAM, `~2,600 tok/s`, `40.84 GiB` peak VRAM, `8.7 CU/hr`)
       or `H100_80GB` (`sm_90`).
     - **Fallback**: `A100_80GB` (`SHAPE_HIGHMEM` only; `sm_80` dequantizes FP8->BF16 and requires 10-layer CPU
       offload, `~84 tok/s`). Use two-tier elastic queuing + `--stop-trigger-file` hot migration if A100 lands
       first while probing `G4_96GB`/`H100_80GB`.
     - **Avoid for 35B FP8**: `A100 SHAPE_STANDARD` (40 GB) and single-chip Colab TPUs (`V5E1` 16 GB / `V6E1` 32 GB).
- Always enforce:
  - `transformers>=5.27.1` and `attn_implementation="sdpa"` (NEVER `flash_attention_2`).
  - `ple_device="cpu"`, `sharded_ple_loader=True`, and CPU-resident PLE materialization (prevents ~82 GB BF16
    concat RAM spike and 20.5 GB/step PCIe thrash).
  - Strict `output_gate_type` separation: backbone GDN `"sigmoid"` vs StrataQ `"silu"` (`SoftCapSiLU(tau=2.0)`).
  - Pure-tensor L1/L2 memory invariants: `best_strataq_adapter.safetensors` (`38.8 MiB` BF16, `20,321,460` params on 10 QSA layers `{3,7,...,39}`), `<= 320 MiB` active L1 (`strataq-memory-v3` / legacy `memt-memory-v3`), zero `.text`/`.token_ids` on `StrataQL2Page`, Plan C `lifecycle="evolving"` (`HEAD` + Stage A `<2ms` anchor thinning + Stage B `Changelog` merge), and legacy ~902 MB `memt_block.safetensors` + 40 MiB `strataq-memory-v1` (`memt-memory-v1`) snapshot compatibility.

## Rule 7 — Quick Action Recipes
```bash
# Note: Use `python` on Windows PowerShell and `python3` on Linux/Colab.
# Validate full Method 2A handoff kit & all 4 notebooks
python3 scripts/colab_headless_run.py validate-kit

# Plan GPU VRAM/RAM/disk resources for Qwen4-35B-A3B before provisioning
PYTHONPATH=src python3 -c "from strataq.config import StrataQConfig, plan_colab_resources; c = StrataQConfig.from_json_file('configs/qwen4_35b_a3b_fp8_strataq.json'); print(plan_colab_resources(c, 'G4_96GB', mode='train'))"

# Generate 300s-safe Colab MCP snippets or google-colab-cli / agy commands
python3 scripts/colab_headless_run.py render-mcp --job-id bench-01 --work-dir /content/work --drive-output-dir /content/drive/MyDrive/StrataQ/benchmarks --gpu-sku CPU -- python3 -V
python3 scripts/colab_headless_run.py render-cli --job-id train-01 --work-dir /content/work --drive-output-dir /content/drive/MyDrive/StrataQ/checkpoints --gpu-sku G4_96GB -- python3 -m strataq train --config configs/qwen4_35b_a3b_fp8_strataq.json --stage cpt

# Rebuild & AST-validate all 4 fallback notebooks
python3 scripts/colab_headless_run.py build-notebooks --output-dir notebooks --verify

# Check Google Drive layout / sync plan safely (--dry-run)
python3 scripts/colab_headless_run.py sync-drive --action ensure-layout --dry-run
```

## Rule 8 — Live GPU Runbook (Read Before Provisioning Paid GPUs)
- Before running real Colab GPU training, dataset staging, evolving-memory eval, or elastic GPU migration, read
  [references/real_hardware_runbook.md](./references/real_hardware_runbook.md) for verified recipes covering
  headless Drive token refresh, 12-stream pre-staging, two-tier hot migration, CPU-resident PLE hooks, and
  PyTorch/HF runtime pitfalls.
