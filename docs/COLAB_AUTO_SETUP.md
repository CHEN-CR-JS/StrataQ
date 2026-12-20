# Running StrataQ on Google Colab (Notebooks, CLI & MCP)

> **Clean-Room MIT Notice:** **StrataQ** (*Stratified QSA Evolving Tensor Memory*, package `strataq`,
> repository `CHEN-CR-JS/StrataQ`) is an independent clean-room **MIT** architecture for
> `Qwen/Qwen4-35B-A3B` and `Qwen/Qwen4-35B-A3B-FP8`, crediting the published **MemT-1.0**
> parametric memory specification ([`arXiv:2610.26825v3`](https://arxiv.org/abs/2610.26825),
> [`MemTensor/MemT-1.0`](https://github.com/MemTensor/MemT-1.0)) without copying any upstream
> PolyForm code. Both canonical `strataq-*` and legacy `memt-*` `.safetensors` formats are supported.

---

## 1. Recommended Cloud Workflow (Keeping Your Laptop Lightweight)

Running a 35B MoE model (`~56 GiB` FP8 or `~106 GiB` BF16) is much smoother when you keep your local
machine **lightweight** and let cloud storage handle large artifacts:

- **Keep local development lightweight:** Clone the repository (~a few MB) for editing code, running
  pure-Python unit tests, and inspecting compact JSON reports. You do not need to download
  `Qwen/Qwen4-35B-A3B` weights, training datasets, Hugging Face caches, or CUDA PyTorch onto your
  laptop.
- **Stage heavy artifacts in cloud storage:** Store backbone weights, pre-tokenized `.jsonl.gz`
  datasets, checkpoints, and evaluation snapshots in Google Drive (or another cloud bucket) so Colab
  runtimes can pull them straight into ephemeral `/content` SSD storage.
- **Always release GPUs when finished:** Disconnect Colab runtimes immediately after jobs finish,
  fail, or stall so you never waste compute units on idle GPUs.

---

## 2. Quickest Start — One-Click Colab Notebooks

The simplest way to run StrataQ on Google Colab is through the four self-contained `nbformat` v4.5
notebooks in `notebooks/`. Each notebook runs its workload in an isolated subprocess with
wall-clock/stall watchdogs, flushes Google Drive (`google.colab.drive.flush_and_unmount()`), and
disconnects the runtime (`google.colab.runtime.unassign()`) in a `finally:` block:

| Stage | Notebook | Recommended Runtime | Launch |
|---|---|---|---|
| **Stage 0** | `00_infra_benchmark.ipynb` | CPU | [Open in Colab](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/00_infra_benchmark.ipynb) |
| **Stage 1** | `01_verify_and_smoke_test.ipynb` | L4 / T4 GPU | [Open in Colab](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/01_verify_and_smoke_test.ipynb) |
| **Stage 2** | `02_train_strataq_qwen4.ipynb` | G4 96GB / H100 / A100 | [Open in Colab](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/02_train_strataq_qwen4.ipynb) |
| **Stage 3** | `03_eval_strataq_qwen4.ipynb` | G4 96GB / H100 / A100 | [Open in Colab](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/03_eval_strataq_qwen4.ipynb) |

If you also mirror notebooks into your own Google Drive `Colab Notebooks` folder
(`YOUR_COLAB_NOTEBOOKS_FOLDER_ID`, configured via `STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID`), upload them
with MIME type `application/vnd.google.colaboratory`.

---

## 3. Headless CLI & Colab Hosted MCP Automation

If you prefer launching and monitoring Colab GPUs from your terminal or an MCP-compatible IDE/agent,
StrataQ includes headless helpers for **Google Colab Hosted MCP**
(`https://colaboratory.googleapis.com/mcp`) and **`google-colab-cli`**.

### Step 1 — Enable the Colaboratory API in Google Cloud

Enable `colaboratory.googleapis.com` on the GCP project you use for billing/quota headers:

```bash
gcloud services enable colaboratory.googleapis.com --project="${GOOGLE_CLOUD_QUOTA_PROJECT}"
```

### Step 2 — Install `google-colab-cli` & Authorize the `colaboratory` Scope

Install the lightweight CLI (no ML dependencies required):

```bash
uv tool install google-colab-cli
# or: pipx install google-colab-cli
```

Sign in with the standalone **`colaboratory`** OAuth scope
(`https://www.googleapis.com/auth/colaboratory`):

```bash
google-colab-cli auth login --scope https://www.googleapis.com/auth/colaboratory
```

> **Auth Tip:** Do not use standard `gcloud auth application-default login` tokens with Colab Hosted
> MCP — ADC tokens omit the standalone `colaboratory` OAuth scope and return
> `403 ACCESS_TOKEN_SCOPE_INSUFFICIENT`. Refresh short-lived `COLAB_OAUTH_ACCESS_TOKEN` credentials
> (~1 hour lifetime) through `google-colab-cli` or a Desktop OAuth client with the `colaboratory`
> scope.

### Step 3 — Optional MCP Client Configuration (`serverUrl`)

Merge [`configs/colab_mcp_config.example.json`](../configs/colab_mcp_config.example.json) into your
MCP client configuration:

```json
{
  "mcpServers": {
    "google-colab": {
      "serverUrl": "https://colaboratory.googleapis.com/mcp",
      "headers": {
        "Authorization": "Bearer ${COLAB_OAUTH_ACCESS_TOKEN}",
        "x-goog-user-project": "${GOOGLE_CLOUD_QUOTA_PROJECT}"
      }
    }
  }
}
```

> **Schema Note:** Remote MCP client configs use the exact case-sensitive key **`"serverUrl"`**
> (not `"url"`). Never commit literal OAuth tokens into git.

Once connected, the Colab MCP server exposes `create_runtime`, `list_runtimes`, `delete_runtime`,
`create_session`, and `execute_code`.

### Step 4 — Verify Local Automation Files

```bash
git clone https://github.com/CHEN-CR-JS/StrataQ.git
cd StrataQ
python scripts/colab_headless_run.py validate-kit
```

---

## 4. Organizing Google Drive Storage (Optional)

Set your own Google Drive folder IDs via environment variables so scripts and notebooks point to
your personal cloud workspace:

| Folder | Placeholder / Env Var | Purpose |
|---|---|---|
| `StrataQ` | `YOUR_STRATAQ_DRIVE_FOLDER_ID` (`STRATAQ_DRIVE_FOLDER_ID`) | Project asset root (10 subdirectories below) |
| `Colab Notebooks` | `YOUR_COLAB_NOTEBOOKS_FOLDER_ID` (`STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID`) | Optional `.ipynb` mirror (`application/vnd.google.colaboratory`) |

Recommended subdirectories under `MyDrive/StrataQ/`:

| Subdirectory | Contents | Recommended Usage |
|---|---|---|
| `weights/` | `Qwen4-35B-A3B` / `-FP8` backbone shards | Stream into `/content/weights` on Colab |
| `checkpoints/` | `best_strataq_adapter.safetensors` (`38.77 MiB`), training state, metrics | Persist periodically during long runs |
| `datasets/` | Pre-tokenized `.jsonl.gz` corpora & evaluation suites | Stage on a low-cost CPU runtime before GPU runs |
| `hf_cache/` | Optional Hugging Face cache mirror | Keep active `HF_HOME=/content/hf_cache` on Colab SSD |
| `wheels/` | Optional offline `.whl` delta bundles (`transformers>=5.27.1`, `tiktoken`) | Speed up environment setup while keeping Colab CUDA PyTorch |
| `logs/` | `status.json`, `DONE.sha256`, `stdout.log` | Flushed before runtime disconnect |
| `eval_reports/` | JSON benchmark, ablation & speed reports | Small JSON summaries safe to inspect locally |
| `snapshots/` | `<= 320 MiB` L1 (`strataq-memory-v3`) & `40 MiB` (`strataq-memory-v1`) state files | Stored in cloud storage |
| `benchmarks/` | `benchmark_results.json` from `00_infra_benchmark.ipynb` | Analyzed via `python -m strataq analyze-benchmark` |
| `workspace_mirror/` | Optional release bundles | Synced via `strataq.colab.drive_sync` |

Preview the idempotent directory layout without modifying Drive:

```bash
python scripts/colab_headless_run.py sync-drive --action ensure-layout --dry-run
```

---

## 5. Handling the 300-Second MCP Timeout & Automatic GPU Cleanup

Colab Hosted MCP `execute_code` enforces a **300-second (`MCP_EXECUTE_CODE_TIMEOUT_SECONDS = 300`)**
per-call execution limit. Avoid running long downloads, training loops, or evaluations synchronously
inside a single `execute_code` call.

### 5.1 Async Launch & Non-Blocking Poll

`strataq.colab.headless_runner` enforces `0 < mcp_call_budget_seconds < 300` (default `240s`):

1. **Launch (`< 5s`):** `launch_async_job(spec)` starts a detached background process
   (`start_new_session=True`), records `pid`, `status.json`, `events.jsonl`, and `stdout.log`, and
   returns immediately.
2. **Poll (`< 2s` each):** `poll_async_job(job_dir, tail_lines=40)` checks liveness, stall
   thresholds, and log tails without blocking.

Render ready-to-run MCP snippets or CLI commands directly from the repo:

```bash
python scripts/colab_headless_run.py render-mcp \
  --job-id qwen4-strataq-01 \
  --work-dir /content/work/jobs \
  --drive-output-dir /content/drive/MyDrive/StrataQ/logs/qwen4-strataq-01 \
  --gpu-sku G4_96GB -- python3 -m strataq train --config configs/qwen4_35b_a3b_fp8_strataq.json --stage cpt

python scripts/colab_headless_run.py render-cli \
  --job-id qwen4-strataq-01 \
  --work-dir /content/work/jobs \
  --drive-output-dir /content/drive/MyDrive/StrataQ/logs/qwen4-strataq-01 \
  --gpu-sku G4_96GB -- python3 -m strataq train --config configs/qwen4_35b_a3b_fp8_strataq.json --stage cpt
```

### 5.2 Two-Layer Quota-Safe Teardown

Wrap every GPU job in both inner and outer cleanup guards so crashes, CUDA OOMs, stalls, or
`KeyboardInterrupt` still save outputs and release the GPU:

```text
create_runtime (Colab MCP / google-colab-cli)
  -> clone code (--depth 1) & pull weights/data into /content
  -> launch_async_job (< 5s) -> poll_async_job loop
  -> Inner Runtime finally:
       write status.json + DONE.sha256
       -> google.colab.drive.flush_and_unmount()   (prefer over os.sync())
       -> google.colab.runtime.unassign()
  -> Outer Caller try/finally (run_with_outer_teardown):
       -> delete_runtime (Colab MCP / google-colab-cli runtime delete)
```

---

## 6. Hardware Selection Matrix (`Qwen/Qwen4-35B-A3B`)

Start on the smallest runtime needed for your task:

| Stage | Runtime / SKU | Workload | Key Notes |
|---|---|---|---|
| **Stage 0** | CPU | `00_infra_benchmark` & dataset prep | Measure transfer speeds and pre-tokenize datasets cheaply |
| **Stage 1** | Standard GPU (`L4` / `T4`) | `01_verify_and_smoke_test` | Verify `transformers>=5.27.1`, `attn_implementation="sdpa"`, synthetic proxy |
| **Stage 2** | `G4_96GB` (96 GB VRAM, `sm_120`) | Calibration, evaluation & Sweep A/B | Best native FP8 throughput & VRAM headroom; CPU-resident Layer-2 PLE |
| **Stage 2** | `H100_80GB` / `A100_80GB` | Calibration & evaluation | Native FP8 on `H100_80GB`; `A100_80GB` (`sm_80`) uses CPU offload for BF16 dequant |
| **Stage 2** | `A100_40GB` (40 GB VRAM) | Quantized experiments | Use `backbone_precision="int4"` + `ple_device="cpu"` + `sharded_ple_loader=True` |
| **Stage 3** | Premium GPU | `03_eval_strataq_qwen4` / `serve_strataq_openai.py` | Long-horizon memory suites (`BEAM-10M`, `LoCoMo`, etc.) & evolving L2 eval |

---

## 7. Optional Colab Terminal (`agy`) Workflow

If you work directly inside a Colab Pro/Pro+ Terminal (Ubuntu 24.04 / CUDA) with the `agy` CLI:

```bash
git clone --depth 1 https://github.com/CHEN-CR-JS/StrataQ.git /content/StrataQ
cd /content/StrataQ
bash scripts/colab_bootstrap.sh --repo-dir /content/StrataQ --extra colab,dev
agy run --job-id qwen4-smoke -- python3 scripts/colab_headless_run.py run-inner \
  --job-id qwen4-smoke --work-dir /content/work/jobs \
  --drive-output-dir /content/drive/MyDrive/StrataQ/logs/qwen4-smoke \
  --gpu-sku L4 -- python3 -m pytest -q tests/unit
```

---

## 8. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `403 ACCESS_TOKEN_SCOPE_INSUFFICIENT` on Colab MCP | GCP ADC token lacks the standalone `colaboratory` scope or API is disabled | Enable `colaboratory.googleapis.com` and run `google-colab-cli auth login --scope https://www.googleapis.com/auth/colaboratory` |
| `execute_code` aborts at `300s` | Blocking long command run synchronously over MCP | Launch with `launch_async_job` (`mcp_call_budget_seconds=240 < 300`) and monitor via `poll_async_job` |
| Files missing on Google Drive after `runtime.unassign()` | DriveFS async upload queue had not flushed | Call `google.colab.drive.flush_and_unmount()` before `runtime.unassign()` (or upload via Drive REST API) |
