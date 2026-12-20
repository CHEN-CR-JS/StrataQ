# StrataQ Real Colab GPU Hardware Runbook (`Qwen/Qwen4-35B-A3B` & `-FP8`)

Field-tested operational recipes and runtime caveats for **StrataQ** (`strataq`, scripts
`scripts/train_and_eval_strataq.py`, `scripts/serve_strataq_openai.py`,
`scripts/stage2_real_qwen4_train.py`) gathered from live Colab CPU, `L4`, `A100_80GB`, and
`G4_96GB` runs.

## 1. Windows Host Orchestration & Self-Refreshing MCP Client
- `google-colab-cli` depends on POSIX `termios`/`pty` and does not run natively on Windows.
- Static Colab OAuth Bearer tokens expire after ~60 minutes, and some MCP clients do not expand
  `${ENV_VAR}` placeholders in raw JSON configs.
- **Recommended pattern:** Drive `https://colaboratory.googleapis.com/mcp` with a lightweight
  stdlib Python Streamable HTTP JSON-RPC 2.0 client that refreshes credentials automatically from a
  Desktop OAuth JSON (`drive` + `colaboratory` scopes) stored outside the git repository, with
  exponential backoff on transient `SSLEOFError` / `RemoteDisconnected`.
- **Anti-Sleep & Fast Launch:** Call
  `kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` (released in `finally:`)
  during long remote polls and launch the remote job immediately after `create_runtime` (`< 15s`)
  so Windows sleep cannot leave an allocated GPU idle.

## 2. Headless Google Drive REST API v3 Staging
- Avoid `google.colab.drive.mount()` in headless MCP sessions — it waits ~120s for interactive
  browser OAuth consent.
- **Short-Lived Token Injection:**
  1. Upload a short-lived access token via Jupyter Contents API to a non-dot filename
     (`PUT /api/contents/content/drive_access_tok.json`, avoiding Jupyter's dotfile 404).
  2. Atomically rename to `/content/.drive_access_tok` (`chmod 0600`), load into memory, and
     immediately `unlink()`.
  3. For jobs longer than 45 minutes, refresh and push `drive_access_tok.json` every 25–30 minutes
     so periodic Drive checkpoint uploads never hit HTTP 401.
- **CPU Pre-Staging:**
  - Mirror model weights (`weights/`), pre-tokenized `.jsonl.gz` datasets (`--build-dataset-only`
    into `datasets/`), and offline delta wheel bundles (`wheels/` — keeping Colab's native CUDA
    PyTorch and delta-installing only `transformers>=5.27.1` & lightweight extras in ~12s) on a
    low-cost Colab CPU runtime before starting GPU jobs.
- **12-Stream Streaming Download (`167–330 MiB/s`):**
  - Pull Drive assets into `/content` with 4 concurrent files × 3 HTTP Range streams in **4 MiB**
    chunks so host RAM stays `< 50 MiB` instead of buffering whole multi-GB shards in RAM.

## 3. Elastic GPU Provisioning & Graceful Hot Migration
- **Polling Cadence:** Probe `G4_96GB` -> `H100_80GB` (and optionally `A100_80GB` `SHAPE_HIGHMEM`)
  with a ~5s gap between attempts, and back off 60s on HTTP 429. Only manage runtimes created by
  your own automation scripts.
- **Hot Migration Pattern:**
  1. If `A100_80GB` provisions first, launch training with
     `--stop-trigger-file /content/work/STOP_AND_CHECKPOINT` and periodic Drive checkpointing
     (`--save-steps`, `--drive-sync`).
  2. Probe native-FP8 `G4_96GB`/`H100_80GB` in parallel if needed.
  3. When a native-FP8 GPU becomes available, create `/content/work/STOP_AND_CHECKPOINT` on the A100
     runtime so it finishes the current step, uploads `best_strataq_adapter.safetensors` /
     `train_state.json`, and exits cleanly; disconnect the A100 and resume on `G4_96GB`/`H100_80GB`
     via `--resume-from` + `--resume-state`.

## 4. `Qwen/Qwen4-35B-A3B-FP8` Hardware & PyTorch Caveats
- **Measured SKU Matrix:**
  - `G4_96GB` (`RTX PRO 6000 Blackwell`, `sm_120`, 95 GiB VRAM, 176 GiB RAM): native FP8,
    `40.84 GiB` peak training VRAM (`48.38 GiB` batched `BEAM-10M` eval), `~2,600 tok/s` — best
    throughput and cost efficiency.
  - `H100_80GB` (`sm_90`): native FP8 capable.
  - `A100_80GB` (`SHAPE_HIGHMEM`, `sm_80`): dequantizes FP8 to BF16 (~70 GB -> requires QSA-pinned
    CPU offload on 10 early non-QSA linear layers; `55.4 GiB` peak VRAM, `68–84 tok/s`).
  - `A100 SHAPE_STANDARD` (40 GB) and single-chip Colab TPUs (`V5E1` 16 GB / `V6E1` 32 GB):
    insufficient memory for 35B FP8.
- **CPU-Resident PLE Materialization (`_materialize_cpu_resident_ple`):**
  - `accelerate` may offload the 20.5 GB `embed_tokens_per_layer` table to `meta` with
    `AlignDevicesHook(execution_device="cuda:0", offload=True)`, causing heavy PCIe thrash on every
    forward pass.
  - Snapshot `AlignDevicesHook.weights_map` before calling `remove_hook_from_module()`, set
    `requires_grad=False` before `set_module_tensor_to_device(..., "cpu")` (FP8 tensor safety), and
    attach `AlignDevicesHook(execution_device="cpu", offload=False, io_same_device=True, place_submodules=False)`.
- **Additional Runtime Notes:**
  1. **Gradient Checkpointing:** Keep `model.train()` during training; calling `model.backbone.eval()`
     silently disables Hugging Face `GradientCheckpointingLayer`.
  2. **PyTorch Container ABCs:** Avoid `isinstance(nn.ModuleDict, Mapping)` or
     `isinstance(nn.ModuleList, Sequence)`; use `model.memory_parameter_groups()` and explicit
     iteration/indexing.
  3. **Stall Watchdog Heartbeat:** Redirect child progress logs into `JOB_DIR/stdout.log` so
     `headless_runner`'s stall watchdog (`stall_timeout_minutes`) sees live output on long runs.
  4. **Hugging Face `datasets >= 4.0`:** Omit `trust_remote_code` for Parquet-native datasets
     (`FineWeb-Edu`, `Wikipedia`, `HotpotQA`, `SQuAD v2`).
  5. **Bilingual Eval & Data Extraction:** Preserve `HotpotQA` `supporting_facts` gold paragraphs
     during truncation, and use CJK-aware boundary matching in `_contains_answer_fair` so Chinese
     answers containing ASCII tokens are scored accurately.
  6. **Colab Self-Test Guard:** Guard `google.colab.runtime.unassign()` under `PYTEST_CURRENT_TEST`
     (and `STRATAQ_DISABLE_COLAB_RUNTIME_HOOKS` / `MEMT_DISABLE_COLAB_RUNTIME_HOOKS`) so running
     `pytest` inside a Colab runtime never disconnects the active test session.
