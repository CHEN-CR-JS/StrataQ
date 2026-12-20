# Project: StrataQ — Stratified QSA Evolving Tensor Memory for `Qwen/Qwen4-35B-A3B`

> **Authoritative Architecture Specification** — Independent clean-room **MIT** architecture (**StrataQ**, package `strataq`, GitHub repository `CHEN-CR-JS/StrataQ`) targeting **`Qwen/Qwen4-35B-A3B`** and **`Qwen/Qwen4-35B-A3B-FP8`** with Google Colab GPU orchestration (Method 2A), Huawei Ascend DaVinci NPU co-design, and 30 TB Google Drive storage. Explicitly credits the foundational **MemT-1.0** parametric memory specification ([`arXiv:2610.26825v3`](https://arxiv.org/abs/2610.26825), [`MemTensor/MemT-1.0`](https://github.com/MemTensor/MemT-1.0)) while maintaining full backward-compatibility shims (`memt_qwen4`, `memt-qwen4`, and legacy `memt-*` `.safetensors` wire formats).

---

## Architecture

### Core Adaptation Principle & Evolution from MemT-1.0 Foundations
- **Target Backbone**: **`Qwen/Qwen4-35B-A3B`** (Apache-2.0, released Dec 3–4, 2026, `model_type="qwen4_moe"`, `Qwen4MoeForConditionalGeneration`, text-only loadable via `Qwen4MoeForCausalLM`) and official FP8 sibling **`Qwen/Qwen4-35B-A3B-FP8`**. (`MemTensor/MemT-1.0-Nano` targets `Qwen3.6-35B-A3B` / `qwen3_5_moe` and is inference-only with zero training code.)
- **Clean-Room MIT Implementation & Academic Lineage**: All code in `CHEN-CR-JS/StrataQ` (**StrataQ**) is cleanly implemented from scratch under the **MIT License** using only the published mathematical specification (`arXiv:2610.26825v3`) and public Apache-2.0 `Qwen4` / `transformers >= 5.27.1` / `SGLang >= 1.0.0` / `CANN` APIs — copying zero PolyForm Noncommercial 1.0.0 code from `MemTensor/MemT-1.0` and never acting as an upstream fork.
- **StrataQ Stratified Pure-Tensor Architecture (`src/strataq/memory/`)**:
  1. **Lightweight Native QSA Calibration Adapter (`StrataQAdapterStack`, `best_strataq_adapter.safetensors`)**: Zero-initialized trainable overlay across all **10 QSA (`indexed_attention`) layers** (`{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`) with **`20,321,460` trainable parameters (~38.8 MiB BF16)** (`group_salience_scorer`, `indexer_q_adapter`, `readout_adapter`), keeping 100% of frozen backbone weights untouched.
  2. **Bounded L1/L2 Pure-Tensor Memory Hierarchy (`StrataQSessionState`, `StrataQL2PageBank`)**: `<= 320 MiB` active L1 state (salience-tiered Asym-INT4 core + KIVI INT2 background) backed by a pure-tensor L2 QSA page bank (`StrataQL2Page` strictly stores numeric tensors — zero `.text` or `.token_ids`).
  3. **Plan C Dual-Stage Version-Aware Evolving Memory (`lifecycle="evolving"`)**: Real-time **Stage A** (`< 2 ms`) pure-tensor anchor thinning keeping the newest cluster version untouched as full-detail `HEAD` while compacting superseded pages to high-salience 4-token groups, plus idle-time **Stage B** pure-tensor `Changelog` delta merge (`compact_evolving_clusters_idle`) co-loaded with `HEAD`.
  4. **Verified Real-Hardware Results**: Dual-precision (`FP8` & `BF16`) **`BEAM-10M` `70.0%` SOTA**, **Artificial Analysis `14/14` zero capability regression**, **`TurboDecodeEngine`**, `StrataQSmartMemoryRouter`, and **Huawei Ascend DaVinci NPU** co-design (`src/strataq/ascend/`).
- **Classic GDN-2 Parametric Memory Block & Hook Geometry (`src/strataq/backbone/`, `src/strataq/memory/block.py`)**:
  - Inside all **10 QSA layers** (`{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`), `attn_hyper_connection` mixes the 4 HC streams (`hc_count=4`) to a single `(B, T, 2048)` hidden state entering `self_attn`, which emits sigmoid-gated `(B, T, 4096)` immediately before `o_proj(4096 -> 2048)`.
  - `Qwen4MemoryBlock` (`450,931,360` trainable params ≈ ~902 MB BF16 adapter, **40 MiB** FP32 dynamic state `[1, 16, 256, 256] × 10`) attaches in parallel post-`attn_hyper_connection` / pre-`o_proj` with `SoftCapSiLU(τ=2.0)` gating while keeping all ~56B backbone weights frozen.
- **Full Wire-Format & Package Backward Compatibility**:
  - Primary package `src/strataq/` (`strataq`, CLI `strataq` / `strataq-qwen4`) plus thin zero-bloat shim `src/memt_qwen4/` (`memt_qwen4`, CLI `memt-qwen4`) re-exporting exact object-identical classes and functions.
  - Writers emit canonical `strataq-*` formats (`strataq-v1-adapter`, `strataq-memory-v3`, `strataq-adapter-v1`, `strataq-memory-v1`, `strataq-memory-v2`, `strataq-factual-lora-v1`, `strataq-overrefusal-patch-v1`) while all loaders transparently accept both `strataq-*` and legacy `memt-*` checkpoints and `self_attn.(?:strataq|memt).` tensor keys.
- **Autonomous Google Colab GPU Ops (Method 2A) & 30 TB Drive Asset Store**:
  - **Method 2A**: Local Desktop Antigravity (0.00 GPU CU during coding) + **Colab Hosted MCP** (`serverUrl: "https://colaboratory.googleapis.com/mcp"`) / **`google-colab-cli`** (`colaboratory` OAuth scope + GCP `colaboratory.googleapis.com` API), featuring 300s-safe async launch/poll (`launch_async_job` / `poll_async_job`), double-layer GPU teardown (inner `drive.flush_and_unmount()` + `runtime.unassign()` in `finally:` PLUS outer `delete_runtime`), and 4 visual fallback `.ipynb` notebooks.
  - **Google Drive Project Folders (configurable via `STRATAQ_DRIVE_FOLDER_ID` / `STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID`)**:
    - Project artifact folder `StrataQ`: `YOUR_STRATAQ_DRIVE_FOLDER_ID` (10 canonical subdirs: `weights/`, `checkpoints/`, `datasets/`, `hf_cache/`, `wheels/`, `logs/`, `eval_reports/`, `snapshots/`, `benchmarks/`, `workspace_mirror/`).
    - `Colab Notebooks` folder: `YOUR_COLAB_NOTEBOOKS_FOLDER_ID` (`application/vnd.google.colaboratory`).

### Data & Module Flow
```
[M1: Config / Validator / Snapshot Codec / Reference & PyTorch Stable GDN-2 + StrataQ QSA L1/L2 Engine]
        │                                                            │
        ▼                                                            ▼
[M2: Qwen4 Backbone Adapter + Tokenizer/Chat +               [M5: Colab Ops + Watchdog +
     3-State Cache/PLE Isolation + StrataQSession +               Transfer Benchmark + Drive Sync +
     Synthetic 5M Qwen4 Proxy + SGLang/Ascend Adapters]           Turnkey .ipynb Notebook Suite]
        │                                                            │
        ▼                                                            │
[M3: Trajectory Data Pipeline + Production EN/ZH Datasets +          │
     Stage 1 CPT & Stage 2 Top-64 KL + QSA Calibration]              │
        │                                                            │
        └──────────────────────────┬─────────────────────────────────┘
                                   ▼
            [M4: Evaluation Harness + OpenAI Evolving Server + Unified CLI + Docs]
                                   │
                                   ▼
            [M6: E2E Tiers 1-4 + Real-Hardware GPU/NPU Verification & Release]
```

---

## Code Layout

```text
CHEN-CR-JS/StrataQ/  (Project: StrataQ)
├── PROJECT.md                                      # Authoritative architecture specification (this file)
├── TEST_INFRA.md                                   # Opaque-box E2E testing specification
├── .gitignore                                      # Blocks weights, caches, datasets, logs, and internal orchestration state
├── LICENSE                                         # MIT License
├── README.md                                       # StrataQ overview, clean-room MemT-1.0 attribution, CLI & 1-click Colab links
├── pyproject.toml                                  # Package `strataq` (+ `memt_qwen4` compat shim), CLI `strataq`/`strataq-qwen4`/`memt-qwen4`
├── configs/
│   ├── qwen4_35b_a3b_strataq.json                  # Canonical Qwen/Qwen4-35B-A3B StrataQ config (BF16)
│   ├── qwen4_35b_a3b_fp8_strataq.json              # Canonical Qwen/Qwen4-35B-A3B-FP8 StrataQ config
│   ├── qwen4_35b_a3b_bf16_strataq.json             # Canonical BF16 StrataQ config
│   ├── qwen4_35b_a3b_ascend_910b_w8a8_strataq.json # Huawei Ascend 910B 64GB W8A8 config
│   ├── qwen4_35b_a3b_ascend_910c_bf16_strataq.json # Huawei Ascend 910C 128GB BF16 config
│   ├── qwen4_tiny_synthetic_strataq.json           # ~5M-param synthetic Qwen4 config for zero-CU testing
│   ├── qwen4_*_memt*.json                          # Backward-compatible legacy configs (strictly validated)
│   └── colab_mcp_config.example.json               # Hosted Colab MCP https://colaboratory.googleapis.com/mcp template
├── src/strataq/                                    # Primary package (`src/memt_qwen4/` provides thin zero-bloat re-export shim)
│   ├── __init__.py                                 # Public package exports (`StrataQ*` + legacy `MemT*` aliases) & version
│   ├── __main__.py                                 # `python -m strataq`
│   ├── cli.py                                      # Unified CLI (`strataq`, `strataq-qwen4`, legacy `memt-qwen4`)
│   ├── config.py                                   # Qwen4BackboneSpec, StrataQMemoryConfig (`MemTConfig`), StrataQConfig (`MemTQwen4Config`), planner
│   ├── snapshot.py                                 # Pure-Python `strataq-memory-v1` (+ legacy `memt-memory-v1`) .safetensors codec + SHA-256 identity
│   ├── tokenizer.py                                # Dual tokenizer-compat/ & root tiktoken support, reasoning_effort, <think>/tool parser
│   ├── session.py                                  # StrataQSession (`MemTQwen4Session`) lifecycle API
│   ├── memory/
│   │   ├── reference_math.py                       # Pure-Python Stable GDN-2, WY tile=64, SoftCapSiLU, RMSNorm, gradcheck
│   │   ├── state.py                                # Dynamic Local Memory State pool & FP32 [1,H,K,V] manager
│   │   ├── gdn2.py                                 # Differentiable PyTorch Stable GDN-2 chunked WY + StrataQRMSNormGated
│   │   ├── block.py                                # Qwen4MemoryBlock (451M/10L, `strataq-adapter-v1` + legacy `memt-adapter-v1` loader)
│   │   ├── hopfield_bank.py                        # Dual-tier Hopfield episodic bank (`strataq-memory-v2` + legacy `memt-memory-v2`)
│   │   ├── strataq_adapter.py                      # StrataQAdapterStack (38.8 MiB BF16, 20.32M params, `strataq-v1-adapter` + legacy `memt-v3-adapter`)
│   │   ├── memt_v3_adapter.py                      # Thin backward-compat re-export wrapper for `strataq_adapter`
│   │   ├── qsa_parametric_cache.py                 # <= 320 MiB L1 pure-tensor state (`StrataQSessionState`, `strataq-memory-v3` + legacy `memt-memory-v3`)
│   │   ├── qsa_l2_page_bank.py                     # Pure-tensor L2 page bank (`StrataQL2PageBank`) & Plan C `lifecycle="evolving"` (Stage A + Stage B)
│   │   ├── turbo_decode.py                         # TurboDecodeEngine & StrataQSmartMemoryRouter
│   │   ├── factual_lora_patch.py                   # Optional factual LoRA patch (`strataq-factual-lora-v1` + legacy `memt-factual-lora-v1`)
│   │   └── over_refusal_patch.py                   # Optional orthogonal projection patch (`strataq-overrefusal-patch-v1` + legacy `memt-overrefusal-patch-v1`)
│   ├── backbone/
│   │   ├── adapter.py                              # StrataQQwen4MoeForCausalLM (`MemTQwen4MoeForCausalLM`), StrataQHookController
│   │   ├── ple_offload.py                          # CPU PLE `_no_placement_params` + memory-safe sharded PLE loader
│   │   ├── cache_policy.py                         # 3-state DynamicCache chunk reset & isolation
│   │   └── synthetic.py                            # ~5M-param synthetic Qwen4MoeForCausalLM factory
│   ├── ascend/
│   │   ├── engine.py                               # `optimize_qwen4_strataq_for_ascend` DaVinci orchestrator
│   │   ├── hardware_planner.py                     # Ascend 910B/910C/950/310P HBM/DDR & Roofline planner
│   │   ├── npu_runtime.py                          # Accelerator backend detection & ACLGraph runner
│   │   ├── tilelang_kernels.py                     # 64 KiB UB-resident GDN TileLang-Ascend kernel builder
│   │   ├── fused_moe_npu.py                        # Zero-AICPU 256-expert CANN Fused MoE + DeepEP/EPLB
│   │   └── w8a8_quant.py                           # FP8 128x128 -> W8A8 SmoothQuant INT8 + FRACTAL_NZ transcoder
│   ├── sglang_adapter/
│   │   └── qwen4_exp.py                            # SGLang >= 1.0.0 Qwen4ExpForConditionalGeneration serving contract
│   ├── data/
│   │   ├── chunking.py                             # 2048-token chunker & EOS=248046 boundary isolation
│   │   ├── synthetic_datasets.py                   # Deterministic 5-category synthetic memory generator
│   │   ├── production_datasets.py                  # Zero-leakage bilingual EN/ZH generator + Parquet HF streaming
│   │   ├── production_datasets_v2.py               # Extended v2 production & multi-turn dataset builders
│   │   └── private_pseudonymizer.py                # Privacy-preserving session pseudonymizer
│   ├── training/
│   │   ├── losses.py                               # Stage 1 CPT CE + Stage 2 Top-64 (T=1.0) Forward KL distillation
│   │   ├── schedule.py                             # WSD LR schedule & zero-WD decay param groups
│   │   ├── teacher_cache.py                        # Offline Top-64 teacher logit cache
│   │   └── trainer.py                              # Frozen-backbone StrataQTrainer (`MemTTrainer`)
│   ├── eval/
│   │   ├── metrics.py                              # Pure-Python exact/F1/update/abstention/rule/regression scorers
│   │   ├── benchmarks.py                           # Canonical smoke suite ("kitten named memmy") & structured benchmarks
│   │   ├── external_benchmarks.py                  # BEAM-10M, LongMemEval, LoCoMo, PersonaMem, HaluMem loaders
│   │   ├── deepseek_judge.py                       # External judge harness
│   │   └── runner.py                               # Unified evaluation & efficiency profiler
│   └── colab/
│       ├── controller.py                           # Single-cell subprocess runner, watchdogs, Drive flush, runtime.unassign()
│       ├── headless_runner.py                      # Method 2A Colab MCP 300s-safe async launcher/poller + outer delete_runtime + validate_handoff_kit
│       ├── benchmark.py                            # Drive FUSE vs Drive API vs GitHub vs HF Hub transfer benchmark
│       ├── drive_sync.py                           # Dual-folder Google Drive sync (`YOUR_STRATAQ_DRIVE_FOLDER_ID` & `YOUR_COLAB_NOTEBOOKS_FOLDER_ID`)
│       └── notebook_builder.py                     # Deterministic nbformat v4.5 notebook generator & AST safety validator
├── docs/
│   ├── COLAB_AUTO_SETUP.md                         # Method 2A Local Desktop Antigravity + Colab MCP & agy guide
│   └── HUAWEI_ASCEND_NPU_ADAPTATION.md             # Huawei Ascend DaVinci NPU co-design & roofline guide
├── .agents/
│   ├── rules/AGENTS.md                             # Standing workspace guardrails (never placed at repo root!)
│   └── skills/colab-autonomous-gpu/                # Checked-in Antigravity project skill + live GPU hardware runbook
├── notebooks/                                      # Deterministic nbformat v4.5 notebooks (rebuilt via `build_all_notebooks`)
│   ├── 00_infra_benchmark.ipynb                    # <0.01 CU Colab CPU transfer-speed & VM probe
│   ├── 01_verify_and_smoke_test.ipynb              # PyTorch + synthetic Qwen4 + live Qwen4 config verification
│   ├── 02_train_strataq_qwen4.ipynb                # Auto-SKU GPU training + Drive checkpoints + auto-unassign
│   └── 03_eval_strataq_qwen4.ipynb                 # Evaluation + snapshot test + report upload + auto-unassign
├── scripts/
│   ├── train_and_eval_strataq.py                   # Primary StrataQ calibration, BEAM-10M / evolving-memory eval runner (+ `train_and_eval_memt_v3.py` compat wrapper)
│   ├── serve_strataq_openai.py                     # OpenAI-compatible A/B & Universal Memory Sidecar + evolving-memory server (+ `serve_memt_v3_openai.py` compat wrapper)
│   ├── stage2_real_qwen4_train.py                  # Full GDN-2 Stage 2/3 real Qwen4-35B-A3B-FP8 training & HF bundle exporter
│   ├── run_route_b_cpu_harness.py                  # Route B paired A/B client harness (`RemoteStrataQClient`)
│   ├── ascend_bootstrap_and_serve.sh               # Huawei Ascend NPU bootstrap & server launcher
│   ├── colab_bootstrap.sh                          # Colab-native uv bootstrapper (preserves preinstalled CUDA torch by default)
│   └── colab_headless_run.py                       # Headless CLI runner & Method 2A `validate-kit` verifier
└── tests/
    ├── test_strataq_v2_and_datasets.py             # StrataQ v2 + dataset unit checks
    ├── test_strataq_v2_torch.py                    # PyTorch dual-tier Hopfield checks
    ├── test_strataq_v3_torch.py                    # PyTorch StrataQ L1 QSA calibration & snapshot checks
    ├── test_strataq_v4_torch.py                    # PyTorch L2 page bank + Plan C evolving consolidation checks
    ├── unit/                                       # Pure-CPU & PyTorch unit tests (incl. `test_evolving_lifecycle.py` & `test_strataq_backward_compat.py`)
    └── e2e/                                        # Opaque-box E2E suite (Tiers 1–4)
```

---

## Feature Inventory

| # | Feature | Description | Status |
|---|---|---|---|
| F1 | Exact `Qwen/Qwen4-35B-A3B` & `-FP8` Config Schema & Trap Guards | Verified release params (`num_experts=256, top_k=8, hc_count=4, hc_lowrank=256, indexer_head_dim=128, ple_layer_ids=[2], ngram_vocab_size_base=10_000_000, split_ngram_parts=128, output_gate_type="sigmoid"`, `max_position_embeddings=1048576`, `eos_token_id=[248046, 248044]`); rejects `flash_attention_2` and gate-type collisions; accepts both canonical `strataq_qwen4_moe` and legacy `memt_qwen4_moe`. | VERIFIED |
| F2 | Colab GPU/RAM & Ascend NPU Resource Auto-Planner | Exact parameter/VRAM/HBM/host-RAM calculator across Colab SKUs (`T4`/`L4`/`A100_40GB`/`A100_80GB`/`G4_96GB`/`H100_80GB`) and Huawei Ascend DaVinci NPUs (`910B`/`910C`/`950`/`310P`). | VERIFIED |
| F3 | Core Stable GDN-2 `Qwen4MemoryBlock` (Reference + PyTorch) | Exact Stable GDN-2 write/read, chunked WY (`WY_TILE_TOKENS=64`, `chunk_tokens=2048`), `StrataQRMSNormGated` (`SoftCapSiLU(τ=2.0)`), differentiable backward, pure-Python float64 reference oracle. | VERIFIED |
| F4 | Appendix B.1–B.2 Memory Init & Modular Adapter Serialization | Log-uniform $\tau_{1/2} \in [2048, 32768]$ `decay_bias`, zero-WD decay param groups, modular `strataq-adapter-v1` (dual-accepting legacy `memt-adapter-v1` and `self_attn.(?:strataq|memt).` keys). | VERIFIED |
| F5 | `.safetensors` Pure-Tensor Snapshot Codecs & Identity | `strataq-memory-v1` (40 MiB FP32 + SHA-256 identity), `strataq-memory-v2` (dual-tier Hopfield), `strataq-memory-v3` (`<= 320 MiB` salience-tiered L1) — all loaders dual-accept legacy `memt-memory-v{1,2,3}` snapshots. | VERIFIED |
| F6 | `StrataQQwen4MoeForCausalLM` Backbone Wrapper & Hooks | `transformers >= 5.27.1` wrapper supporting `Qwen4MoeForCausalLM` & `Qwen4MoeForConditionalGeneration`, frozen backbone with autograd flow, `"sdpa"` enforcement, non-`Sequence` `nn.ModuleList` support. | VERIFIED |
| F7 | Layer-2 PLE CPU Offload & 3-State Hybrid Cache Isolation | `_no_placement_params` CPU-resident PLE materialization (prevents 82 GB BF16 concat OOM & 20.5 GB/step PCIe thrash) + 3-state hybrid cache `reset_cache_for_chunk()`. | VERIFIED |
| F8 | Dual Qwen4 Tokenizer, Chat Formatting & Response Parser | Supports `tokenizer-compat/` (zero `trust_remote_code`) and root `Qwen4Tokenizer`, `reasoning_effort`, `preserve_thinking`, `eos_token_id=[248046, 248044]`, `<think>` & tool-call parsing. | VERIFIED |
| F9 | Stateful `StrataQSession` Lifecycle API | High-level session manager (`chat`, `ingest`, `commit_history`, `save_state`, `load_state`, `set_memory_read`, `reset`, `get_state_stats`). | VERIFIED |
| F10 | Synthetic ~5M-Param Qwen4 Proxy Factory | Full-mechanism synthetic `Qwen4MoeForCausalLM` (3:1 GDN+QSA, 4-stream HC, Layer-2 PLE, 8-expert MoE, 3-state cache) for zero-CU testing. | VERIFIED |
| F11 | SGLang `>= 1.0.0` & Huawei Ascend DaVinci NPU Backends | `strataq.sglang_adapter.qwen4_exp` serving contract + `strataq.ascend` (`W8A8 SmoothQuant + FRACTAL_NZ`, `TileLang-Ascend` 64 KiB UB GDN, CANN Fused MoE + `DeepEP`/`EPLB`, QSA `FIA`, `ACLGraph`). | VERIFIED |
| F12 | Trajectory, Production Bilingual & Disjoint Eval Data Pipelines | 2048-token chunking, EOS=`248046` isolation, zero-leakage EN/ZH procedural memory + Parquet HF streaming (`FineWeb-Edu`, `Wikipedia EN/ZH`, `SQuAD v2`, `HotpotQA`), CPU-only `--build-dataset-only` `.jsonl.gz` pre-staging. | VERIFIED |
| F13 | Frozen-Backbone CPT, Top-64 KL & StrataQ QSA Calibration | `StrataQTrainer`, `scripts/stage2_real_qwen4_train.py`, and `scripts/train_and_eval_strataq.py` (`20.32M` params / `38.8 MiB` BF16 `best_strataq_adapter.safetensors`), WSD schedule, periodic Drive checkpoints, graceful `--stop-trigger-file` hot GPU migration. | VERIFIED |
| F14 | Evaluation Harness, External Benchmarks & OpenAI Evolving Server | Canonical smoke recall (`"kitten named memmy"`), `BEAM-10M` (`70.0%` SOTA), Artificial Analysis (`14/14` zero regression), `TurboDecodeEngine`, `scripts/serve_strataq_openai.py` (`/v1/chat/completions`, `/v1/memory/{augment,append,consolidate}`). | VERIFIED |
| F15 | Unified CLI & Documentation | `python -m strataq` / `strataq` / `strataq-qwen4` (+ legacy `memt-qwen4` alias) and complete clean-room MIT docs. | VERIFIED |
| F16 | Drive ↔ GitHub ↔ HF Transfer Speed Benchmark Framework | `<0.01 CU` CPU transfer microbenchmark & storage-split recommender (`strataq.colab.benchmark`). | VERIFIED |
| F17 | Double-Layer Quota-Safe Colab Controller & 300s-Safe Headless MCP Runner | `strataq.colab.{controller,headless_runner}`: detached async launch/poll (`< 300s`), inner `drive.flush_and_unmount()` + `runtime.unassign()`, outer `delete_runtime`, and `PYTEST_CURRENT_TEST` self-unassign guard. | VERIFIED |
| F18 | Dual-Folder Drive Sync, Turnkey Notebooks & Method 2A Handoff Kit | `strataq.colab.{drive_sync,notebook_builder}`, `scripts/{colab_bootstrap.sh,colab_headless_run.py}`, 4 deterministic notebooks (`00..03`), `docs/COLAB_AUTO_SETUP.md`, `.agents/skills/colab-autonomous-gpu/SKILL.md`, `configs/colab_mcp_config.example.json`. | VERIFIED |
| F19 | Plan C Dual-Stage Version-Aware Evolving Memory (`lifecycle="evolving"`) | `StrataQL2PageBank` + `EvolvingConsolidationConfig`: Stage A real-time (`< 2 ms`) pure-tensor anchor thinning keeping `HEAD` full-detail + Stage B idle pure-tensor `Changelog` delta merge (`compact_evolving_clusters_idle`) wired into CLI eval and OpenAI server daemon. | VERIFIED |

---

## Interface Contracts

### 1. Configuration & Resource Planner (`strataq.config`, legacy shim `memt_qwen4.config`)
- `Qwen4BackboneSpec`: verified `Qwen/Qwen4-35B-A3B` defaults (`vocab_size=248320`, `hidden_size=2048`, `num_hidden_layers=40`, `full_attention_interval=4`, `num_attention_heads=16`, `num_key_value_heads=2`, `head_dim=256`, `ple_layer_ids=(2,)`, `num_experts=256`, `num_experts_per_tok=8`, `eos_token_id=(248046, 248044)`, `attn_implementation="sdpa"`).
- `StrataQMemoryConfig` (alias `MemTConfig`): 10 QSA layers `(3, 7, 11, 15, 19, 23, 27, 31, 35, 39)`, `output_gate_type="silu"`, `output_gate_softcap_limit=2.0`, `wy_tile_tokens=64`, `chunk_tokens=2048`.
- `StrataQConfig` (alias `MemTQwen4Config`): combines `backbone`, `strataq` (with `.memt` compatibility property), `model_type="strataq_qwen4_moe"` (also accepts `"memt_qwen4_moe"`), `architectures=("StrataQQwen4MoeForCausalLM",)` (also accepts `"MemTQwen4MoeForCausalLM"`).
- `plan_colab_resources(config, gpu_sku, mode="train", seq_len=2048) -> ResourcePlan`.

### 2. Snapshot Codecs & Pure-Tensor Stratified Memory (`strataq.snapshot`, `strataq.memory`)
- **L1/L2 StrataQ Engine**:
  - `strataq.memory.strataq_adapter`: `STRATAQ_ADAPTER_FORMAT = "strataq-v1-adapter"` (loader also accepts `"memt-v3-adapter"`), `StrataQAdapterStack`, `StrataQQSAOverlayBlock`, `expected_strataq_param_count` (`20,321,460`).
  - `strataq.memory.qsa_parametric_cache`: `STRATAQ_SNAPSHOT_FORMAT = "strataq-memory-v3"` (loader also accepts `"memt-memory-v3"`), `StrataQSessionState`, `commit_sessions_to_strataq`, `generate_with_strataq`, `save_strataq_snapshot`, `load_strataq_snapshot`.
  - `strataq.memory.qsa_l2_page_bank`: `EvolvingConsolidationConfig`, `StrataQL2Page` (strictly pure-numeric/tensor — zero `.text`/`.token_ids`), `StrataQL2PageBank`, `commit_sessions_to_strataq_bank`, `append_sessions_to_strataq_bank`, `compact_evolving_clusters_idle`, `route_l2_pages_for_query`, `assemble_l1_cache_for_query`.
  - `strataq.memory.turbo_decode`: `TurboDecodeEngine`, `StrataQSmartMemoryRouter`.
- **Classic GDN-2 Snapshot & Adapter Codecs**:
  - `strataq.snapshot`: `SNAPSHOT_FORMAT = "strataq-memory-v1"` (loader & identity verification also accept legacy `"memt-memory-v1"`), `SNAPSHOT_CODEC = "qwen4-text-raw-v1"`.
  - `strataq.memory.block`: `ADAPTER_FORMAT = "strataq-adapter-v1"` (loader also accepts `"memt-adapter-v1"` and `self_attn.(?:strataq|memt).` keys), `save_strataq_adapter` / `load_strataq_adapter`.

### 3. Unified CLI (`python -m strataq` / `strataq` / `strataq-qwen4` / legacy `memt-qwen4`)
Subcommands: `validate-config`, `plan-resources`, `plan-ascend`, `prepare-data`, `train`, `eval`, `inspect-snapshot`, `benchmark-transfer`, `analyze-benchmark`, `build-notebooks`, `sync-drive`.

### 4. Colab Quota-Safe Controller, Method 2A Headless Runner & Notebooks (`strataq.colab`)
- Configurable constants: `DEFAULT_DRIVE_PROJECT_FOLDER_ID = os.environ.get("STRATAQ_DRIVE_FOLDER_ID", "YOUR_STRATAQ_DRIVE_FOLDER_ID")`, `DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID = os.environ.get("STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID", "YOUR_COLAB_NOTEBOOKS_FOLDER_ID")`, `COLAB_NOTEBOOK_MIME_TYPE = "application/vnd.google.colaboratory"`, `COLAB_MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"`, `MCP_EXECUTE_CODE_TIMEOUT_SECONDS = 300`.
- Locked notebooks (`REQUIRED_NOTEBOOK_NAMES` & `NOTEBOOK_FILENAMES`): `00_infra_benchmark.ipynb`, `01_verify_and_smoke_test.ipynb`, `02_train_strataq_qwen4.ipynb`, `03_eval_strataq_qwen4.ipynb`.
- `validate_handoff_kit(repo_root)` audits `docs/COLAB_AUTO_SETUP.md`, `.agents/skills/colab-autonomous-gpu/SKILL.md`, `configs/colab_mcp_config.example.json` (`serverUrl`), `scripts/colab_headless_run.py`, all 4 notebooks, and rejects root `AGENTS.md` / `GEMINI.md`.

### 5. Canonical Build / Lint / Test Commands
- Syntax check: `PYTHONPATH=src python -m compileall -q src scripts tests`
- Handoff kit check: `python scripts/colab_headless_run.py validate-kit`
- Config check: `PYTHONPATH=src python -m strataq validate-config --config configs/qwen4_35b_a3b_strataq.json --strict`
- Lint & typecheck: `ruff check src scripts tests` & `mypy --ignore-missing-imports src/strataq`
- Tests: `PYTHONPATH=src pytest -q tests/unit` & `PYTHONPATH=src pytest -q tests/e2e`

---

## Known Environment & Architectural Constraints

1. **Zero-Bloat Local Host**: Never install heavy ML stacks (`torch`, `transformers`, `bitsandbytes`) or download model weights/checkpoints locally; keep all non-PyTorch `strataq` modules pure Python 3.11+ stdlib with lazy ML imports.
2. **`Qwen4MoeTextConfig` Default Trap**: Always load/validate explicit `Qwen/Qwen4-35B-A3B` release values (upstream defaults differ).
3. **`layer_types` Remapping**: Accept both `"full_attention"` and `"indexed_attention"`.
4. **No FlashAttention-2**: Always enforce `attn_implementation="sdpa"` or `"eager"`.
5. **CPU-Resident PLE**: Keep the 20.48B Layer-2 PLE table strictly in CPU/Host DDR using `_no_placement_params`, sharded loading, and `_materialize_cpu_resident_ple`.
6. **Tokenizer `trust_remote_code`**: Prefer `tokenizer-compat/` when `allow_remote_code=False`.
7. **`output_gate_type` Separation**: Backbone GDN uses `"sigmoid"`; StrataQ uses `"silu"` (`SoftCapSiLU(τ=2.0)`).
8. **Clean-Room MIT Attribution**: Always credit original **MemT-1.0** (`arXiv:2610.26825v3`, `MemTensor/MemT-1.0`) for foundational parametric memory lineage, copy zero PolyForm code, and never describe this repository as an upstream fork.
9. **GitHub Clean Artifacts Policy**: Never commit large backbone weights, datasets, logs, secrets, or root `AGENTS.md`/`GEMINI.md`; store working assets in Google Drive `StrataQ/` (via `STRATAQ_DRIVE_FOLDER_ID`) and publish compact public adapters to GitHub / Hugging Face Hub.
