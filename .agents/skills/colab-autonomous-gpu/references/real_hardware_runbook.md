# StrataQ Real Colab GPU Hardware Runbook (`Qwen/Qwen4-35B-A3B` & `-FP8`)

Verified operational procedures and pitfalls for **StrataQ** (`strataq`, scripts `scripts/train_and_eval_strataq.py`, `scripts/serve_strataq_openai.py`, `scripts/stage2_real_qwen4_train.py`) from live Colab CPU, `L4`, `A100_80GB`, and `G4_96GB` runs.

## 1. Windows Local Orchestration & Self-Refreshing MCP Client
- `google-colab-cli` depends on POSIX `termios`/`pty` and crashes on native Windows.
- Antigravity `mcp_config.json` does not expand `${ENV_VAR}` placeholders, and Colab OAuth Bearer tokens expire after ~60 minutes.
- **Verified pattern**: Use a stdlib Python Streamable HTTP JSON-RPC 2.0 client against `https://colaboratory.googleapis.com/mcp` that auto-refreshes from a Desktop OAuth token JSON (`drive` + `colaboratory` scopes) stored outside the repo (`~/.gemini/config/`), with 4-attempt exponential backoff on proxy `SSLEOFError` / `RemoteDisconnected`.
- **Anti-sleep & Atomic Launch**: Always call `kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` (released in `finally:`) during long polls and execute `create_runtime` -> remote job launch atomically within `< 15s` in the same process so laptop S3 sleep cannot orphan an allocated GPU.

## 2. Headless Drive REST API v3 & 30 TB Pre-Staging
- **Do NOT rely on `google.colab.drive.mount()` in headless MCP** (it hangs ~120s waiting for interactive OAuth consent).
- **Secure Token Injection**:
  1. Upload short-lived access token via Jupyter Contents API to a **non-dot** filename (`PUT /api/contents/content/drive_access_tok.json`, avoiding Jupyter's dotfile 404).
  2. Atomically rename to `/content/.drive_access_tok` (`chmod 0600`), read into memory, and immediately `unlink()`.
  3. For jobs > 45 minutes, run a 30-minute background heartbeat calling `get_runtime` + pushing a freshly refreshed `drive_access_tok.json` so periodic Drive checkpoint uploads never hit HTTP 401.
- **Pre-Staging on `< 0.01 CU` Colab CPU**:
  - Mirror model weights (`weights/`), pre-tokenized `.jsonl.gz` datasets (`--build-dataset-only` into `datasets/`), and offline delta wheel bundles (`wheels/` — preserve native Colab CUDA PyTorch; delta-install only `transformers>=5.27.1` & lightweight deps in ~12s).
- **12-Stream Streaming Download (`167–330 MiB/s`)**:
  - Pull Drive assets into `/content` with 4 concurrent files × 3 HTTP Range streams, writing in **4 MiB streaming chunks** (keeps host RAM `< 50 MiB` instead of 20–35 GiB buffer spikes).

## 3. Two-Tier Elastic GPU Queuing & Lossless Hot Migration
- **Polling Cadence**: Probe `G4_96GB` -> `H100_80GB` (optionally `A100_80GB` `SHAPE_HIGHMEM`) with a ~5s gap between rounds, check `list_runtimes` every 5th round (ignoring user browser CPU tabs), and back off 60s on HTTP 429.
- **Hot Migration Pattern**:
  1. If `A100_80GB` lands first, start training with `--stop-trigger-file /content/work/STOP_AND_CHECKPOINT` and periodic Drive checkpointing (`--save-steps`, `--drive-sync`).
  2. Keep probing native-FP8 `G4_96GB`/`H100_80GB` in parallel.
  3. When a native-FP8 GPU is acquired, write `/content/work/STOP_AND_CHECKPOINT` on the A100 runtime so it finishes the current step, uploads `best_strataq_adapter.safetensors` / `memt_block.safetensors` + `train_state.json` to Drive, and exits cleanly; tear down A100 and resume seamlessly on `G4_96GB`/`H100_80GB` with `--resume-from` + `--resume-state`.

## 4. `Qwen/Qwen4-35B-A3B-FP8` Hardware & PyTorch Pitfalls
- **Verified SKU Matrix**:
  - `G4_96GB` (`RTX PRO 6000 Blackwell`, `sm_120`, 95 GiB VRAM, 176 GiB RAM, `8.7 CU/hr`): Native FP8, `40.84 GiB` peak VRAM, `~2,600 tok/s` — **best speed and CU efficiency**.
  - `H100_80GB` (`sm_90`): Native FP8 capable.
  - `A100_80GB` (`SHAPE_HIGHMEM` only, `sm_80`): Forces FP8 -> BF16 dequantization (~70 GB -> OOM without offload); requires QSA-pinned offload placing 10 early non-QSA linear layers on CPU (`55.4 GiB` peak VRAM, `68–84 tok/s`).
  - `A100 SHAPE_STANDARD` (40 GB) and single-chip Colab TPUs (`V5E1` 16 GB / `V6E1` 32 GB): Insufficient memory for 35B FP8.
- **CPU-Resident PLE Materialization (`_materialize_cpu_resident_ple`)**:
  - `accelerate` can offload the 20.5 GB `embed_tokens_per_layer` table to `meta` with `AlignDevicesHook(execution_device="cuda:0", offload=True)`, causing massive PCIe thrash every forward pass.
  - Always snapshot `AlignDevicesHook.weights_map` **before** calling `remove_hook_from_module()`, set `requires_grad=False` before `set_module_tensor_to_device(..., "cpu")` (FP8 tensor safety), and attach `AlignDevicesHook(execution_device="cpu", offload=False, io_same_device=True, place_submodules=False)`.
- **Verified Runtime Pitfalls**:
  1. **Gradient Checkpointing**: Keep `model.train()` during training; never call `model.backbone.eval()`, which silently disables Hugging Face `GradientCheckpointingLayer`.
  2. **PyTorch Container ABCs**: Never rely on `isinstance(nn.ModuleDict, Mapping)` or `isinstance(nn.ModuleList, Sequence)`; use `model.memory_parameter_groups()` and explicit iteration/indexing.
  3. **Stall Watchdog Heartbeat**: Always tee child training/eval progress stderr into `JOB_DIR/stdout.log` so `headless_runner`'s stall watchdog (`stall_timeout_minutes`) never false-kills healthy long runs.
  4. **Hugging Face `datasets >= 4.0`**: Omit `trust_remote_code` for Parquet-native datasets (e.g., `FineWeb-Edu`, `Wikipedia`, `HotpotQA`, `SQuAD v2`).
  5. **Bilingual Eval & Data Extraction**: Preserve `HotpotQA` `supporting_facts` gold paragraphs during truncation, and use CJK-aware boundary matching in `_contains_answer_fair` so Chinese answers with ASCII tokens are scored accurately.
  6. **Colab Self-Test Guard**: Guard `google.colab.runtime.unassign()` under `PYTEST_CURRENT_TEST` (and `STRATAQ_DISABLE_COLAB_RUNTIME_HOOKS` / `MEMT_DISABLE_COLAB_RUNTIME_HOOKS`) so running `pytest` on a Colab GPU never kills the active test runtime.
