# Test Infrastructure & Opaque-Box E2E Specification (`StrataQ` / `CHEN-CR-JS/StrataQ`)

> **Authoritative E2E Testing Architecture** — Requirement-driven opaque-box verification specification for **StrataQ** (*Stratified QSA Evolving Tensor Memory*, package `strataq`, with backward-compatible `memt_qwen4` shim and clean-room MIT lineage from `MemT-1.0`, `arXiv:2610.26825v3`) targeting **`Qwen/Qwen4-35B-A3B`**, derived from `PROJECT.md` across Tiers 1–4.

---

## 1. Test Philosophy

1. **Requirement-Driven, Opaque-Box Design**:
   - Every E2E test is derived exclusively from user requirements and the public API / CLI / binary wire-format contracts in `PROJECT.md § Feature Inventory` & `§ Interface Contracts`.
   - Tests NEVER inspect or depend on private implementation details (`_private` helpers, internal class layouts, undocumented attributes) of `src/strataq/`.
2. **Collection Independence (Lazy Imports Inside Test Bodies)**:
   - Every test module under `tests/e2e/` MUST use **lazy imports inside test functions/fixtures** (NEVER top-level `import strataq`, `import memt_qwen4`, or `from strataq... import ...`).
   - `PYTHONPATH=src pytest --collect-only -q tests/e2e` MUST cleanly collect **100% of test items (`>= 207`)** regardless of whether optional ML dependencies (`torch`, `transformers`, `sglang`) are present.
3. **Zero Mocking of Real Functionality**:
   - Tests NEVER stub out or monkey-patch away production `strataq` behavior, subprocess isolation, watchdog timers, file serialization, or mathematical invariants.
   - Only documented dependency-injection hooks in `PROJECT.md § Interface Contracts` (specifically `runtime_hooks` on `run_quota_safe_job` for Colab runtime `flush_drive`/`unassign_runtime`, where `google.colab` does not exist outside Colab) are passed as explicit test recorders.
4. **Dual-Environment Execution Discipline (Lightweight Pure-Python CPU vs. Colab GPU)**:
   - **Pure-Python CPU Tests**: execute natively on Python 3.11+ stdlib with ZERO ML libraries installed, exercising real config schemas (both `strataq` and legacy `memt` backward compatibility), VRAM/HBM/RAM planners, binary `.safetensors` codecs, reference Stable GDN-2 math & WY chunk equivalence, tokenizer/chat/response parsing, session lifecycle, data chunking/EOS packing/zero-leakage dataset generation, reference Top-64 KL loss, WSD LR schedules, `TeacherTopKCache`, trainer `dry_run`, eval scorers & summaries, Plan C evolving lifecycle pure-Python tests (`tests/unit/test_evolving_lifecycle.py`), backward-compat shim checks (`tests/unit/test_strataq_backward_compat.py`), real CLI subprocesses (`python -m strataq ...` and legacy `memt-qwen4`), real subprocess + watchdog quota-safe Colab controller, transfer benchmark analyzer, Drive scope diagnostics, and nbformat v4 notebook generation + AST/safety verification.
   - **Colab PyTorch / Transformers Runtime Tests**: marked with `@pytest.mark.torch` (and `@pytest.mark.transformers` where applicable) and calling `pytest.importorskip("torch")` (and `pytest.importorskip("transformers")`) inside the test body (`tests/test_strataq_v2_torch.py`, `tests/test_strataq_v3_torch.py`, `tests/test_strataq_v4_torch.py`, and `@pytest.mark.torch` unit/E2E tests). They collect cleanly on local CPU, skip cleanly when `torch` is absent, and execute genuinely against PyTorch/`transformers >= 5.27.1` on Google Colab (`01_verify_and_smoke_test.ipynb`).
5. **Determinism & Workspace Hygiene**:
   - Every test uses `tmp_path` for filesystem outputs, deterministic seeds (`seed=42`, etc.), and short wall-clock/stall intervals (`0.01–0.05` min or fractional seconds) when probing watchdog behavior so the entire CPU suite runs fast, deterministically, and leaves zero stray files in the repository.

---

## 2. Feature Inventory & 4-Tier Coverage Matrix (`F1`–`F19`)

All features from `PROJECT.md § Feature Inventory` are mapped across Tiers 1–4 and dedicated unit suites below:

| ID | Feature | Primary Public Contract (`PROJECT.md`) | Tier 1 (Happy Path, `>=5`/feat) | Tier 2 (Boundary & Edge, `>=5`/feat) | Tier 3 (Pairwise Cross-Feature) | Tier 4 (Real-World Workflows) |
|---|---|---|---|---|---|---|
| **F1** | Exact `Qwen/Qwen4-35B-A3B` & `-FP8` Config Schema & Trap Guards | `strataq.config` (`Qwen4BackboneSpec`, `StrataQMemoryConfig`/`MemTConfig`, `StrataQConfig`/`MemTQwen4Config`, `ConfigValidationError`), `configs/*.json` | `tier1/test_f01_f05_core.py` (6 tests: canonical defaults, FP8/BF16/tiny JSON loads, dict round-trip, `normalize_layer_types`, `validate()`) | `tier2/test_f01_f05_core_edges.py` (6 tests: `transformers` class-default traps, `flash_attention_2` reject, `output_gate_type` `"sigmoid"` collision, bad memory layers, `top_k > num_experts`, malformed JSON) | T3-01, T3-02, T3-03, T3-06 | W1, W2, W4, W10 |
| **F2** | Colab GPU/RAM & Ascend NPU Resource Budget Planner | `strataq.config.plan_colab_resources`, `strataq.ascend.hardware_planner`, `memory_param_count()`, `state_bytes_fp32()` | `tier1/test_f01_f05_core.py` (5 tests: `450_931_360` params & `41_943_040` B state, T4/A100-40/A100-80/G4-96/H100 plans, train vs infer) + `tests/test_ascend_npu_backend.py` | `tier2/test_f01_f05_core_edges.py` (5 tests: 82GB BF16 PLE concat spike warning on A100-40GB/L4, unknown SKU, invalid mode, non-positive/1M `seq_len`, MoS `E>1` state scaling) | T3-01, T3-06, T3-13 | W1, W2, W7 |
| **F3** | Core Stable GDN-2 `Qwen4MemoryBlock` (Reference + PyTorch) | `strataq.memory.{reference_math,state,gdn2,block}` | `tier1/test_f01_f05_core.py` (6 tests: `l2norm`, `softcap_silu`, `rms_norm_gated`, `stable_gdn2_step`, `stable_gdn2_chunk_wy` parity `<=1e-5`, `memory_read_snapshot` + torch `Qwen4MemoryBlock`) | `tier2/test_f01_f05_core_edges.py` (6 tests: zero vector `l2norm`, extreme logits stability/spectral bound `<=1`, negative/huge `softcap_silu` saturation `|y|<=tau`, zero-state read, non-divisible WY chunk tail, torch invalid rank/state shape guards) | T3-02, T3-04, T3-07 | W3, W5, W10 |
| **F4** | Appendix B.1–B.2 Memory Init & Adapter Serialization | `compute_decay_bias_init`, `Qwen4MemoryBlock.{init_from_qwen4_attention,parameter_groups}`, `save_strataq_adapter`/`load_strataq_adapter` (+ `memt` aliases) | `tier1/test_f01_f05_core.py` (5 tests: log-uniform half-life bias init `[2048,32768]`, seed determinism, adapter key pattern & ~902MB BF16 size, torch init Q/KV tiling + zero `f_down` + wd=0 param groups + adapter round-trip) | `tier2/test_f01_f05_core_edges.py` (5 tests: inverted half-life bounds, zero/negative half-life, different seeds diverge, narrow half-life `min==max`, torch wrong projection shape/corrupted adapter load) | T3-02, T3-08 | W4, W5 |
| **F5** | `.safetensors` Pure-Tensor Snapshot Codecs & Identity | `strataq.snapshot` (`SNAPSHOT_FORMAT`, `SNAPSHOT_CODEC`, `compute_snapshot_identity`, `save_memory_snapshot`, `load_memory_snapshot`, `unpack_fp32_tensor`, `SnapshotError`) | `tier1/test_f01_f05_core.py` (5 tests: constants & SHA-256 identity determinism, full 10-layer FP32 save/load round-trip, empty zero-memory snapshot, binary `.safetensors` header layout check, `unpack_fp32_tensor` accuracy) | `tier2/test_f01_f05_core_edges.py` (6 tests: identity mismatch `SnapshotError`, truncated binary payload, invalid header length/JSON, wrong `format` metadata, non-FP32 dtype reject, missing file `SnapshotError`) | T3-02, T3-05, T3-12 | W3, W5, W9 |
| **F6** | `StrataQQwen4MoeForCausalLM` Backbone Wrapper & Hooks | `strataq.backbone.adapter.StrataQQwen4MoeForCausalLM` (alias `MemTQwen4MoeForCausalLM`) | `tier1/test_f06_f09_backbone_session.py` (5 tests: clean CPU import & API surface, config-driven QSA hook target layers, torch synthetic `from_backbone_model` frozen backbone + trainable memory, `set_memory_read` toggle, `commit_memory_states` + adapter save/load) | `tier2/test_f06_f09_backbone_edges.py` (5 tests: reject `flash_attention_2` backbone config, reject non-QSA memory layer hook target, missing `torch` clear error behavior, torch zero-read parity vs base backbone, invalid adapter path error) | T3-04, T3-09 | W3, W5 |
| **F7** | Layer-2 PLE CPU Offload & 3-State Hybrid Cache Isolation | `strataq.backbone.{ple_offload,cache_policy}` | `tier1/test_f06_f09_backbone_session.py` (5 tests: clean CPU import & exports, PLE offload config invariants `_no_placement_params`/CPU/sharded loader, 3-state cache policy contract, sharded vs concat host RAM comparison, torch cache reset across chunks) | `tier2/test_f06_f09_backbone_edges.py` (5 tests: PLE placed on non-`linear_attention` layer rejected, empty `eos_token_id` with PLE rejected, unsharded BF16 PLE on <=83.5GB RAM warning, invalid `linear_attention_state_policy`, torch missing `ple_input_ids` / stale state leak guard) | T3-04, T3-07 | W2, W4 |
| **F8** | Dual Qwen4 Tokenizer, Chat Formatting & Response Parser | `strataq.tokenizer.Qwen4ChatAdapter` | `tier1/test_f06_f09_backbone_session.py` (5 tests: `format_messages` across `xhigh/high/low/off`, `preserve_thinking` True/False, `parse_response` `<think>` + content, tool-call parsing, `resolve_tokenizer_source` preferring `tokenizer-compat/` when `allow_remote_code=False`) | `tier2/test_f06_f09_backbone_edges.py` (5 tests: invalid `reasoning_effort`, unclosed/nested `<think>` tag, malformed tool-call block, empty message list / missing `tokenizer-compat/` dir, `allow_remote_code=True` root resolution) | T3-05, T3-10 | W3, W6 |
| **F9** | Stateful `StrataQSession` Lifecycle API | `strataq.session.StrataQSession` (alias `MemTQwen4Session`) | `tier1/test_f06_f09_backbone_session.py` (5 tests: `chat` + `get_state_stats`, `ingest` + `commit_history`, `save_state` / `load_state` round-trip, `set_memory_read` toggle, `reset` clears state & advances epoch) | `tier2/test_f06_f09_backbone_edges.py` (5 tests: `load_state` identity mismatch error, `load_state` missing/corrupt file, empty `ingest`/`commit_history`, repeated `reset` idempotency, state stats after `commit=False` vs `commit=True`) | T3-05, T3-10, T3-12 | W3, W5, W9 |
| **F10** | Synthetic ~5M-Param Qwen4 Proxy Factory | `configs/qwen4_tiny_synthetic_strataq.json`, `strataq.backbone.synthetic` | `tier1/test_f10_f13_proxy_sglang_train.py` (5 tests: tiny synthetic config schema & 3:1 GDN/QSA + 4-stream HC + Layer-2 PLE + 8-expert MoE invariants, zero-CU T4 feasibility plan, clean CPU import of `synthetic`, param/state scale vs 35B, torch synthetic proxy instantiation & forward pass) | `tier2/test_f10_f13_train_edges.py` (5 tests: tiny proxy config mutated with `hc_count=1` rejected, `indexer_budget % compress_ratio != 0` rejected, `rotary_dim > indexer_head_dim` rejected, zero layers rejected, torch tiny proxy invalid vocab/seq bounds) | T3-01, T3-04, T3-08 | W4, W5 |
| **F11** | SGLang `>= 1.0.0` Serving Adapter Contract | `strataq.sglang_adapter.qwen4_exp` | `tier1/test_f10_f13_proxy_sglang_train.py` (5 tests: clean CPU import without `sglang`, `sglang >= 1.0.0` version contract acceptance, `qwen4_moe`/`qwen4_exp` config normalization, BF16/FP8 quantization acceptance, `qkv_proj`/`o_proj` hook + `alt_stream` sync contract metadata) | `tier2/test_f10_f13_train_edges.py` (5 tests: reject legacy `sglang==0.5.16`, reject unsupported quantization / invalid dtype, reject invalid `model_type`, reject disallowed flags / broken layer indices, missing `sglang` runtime instantiation guard) | T3-06, T3-14 | W6, W10 |
| **F12** | Trajectory Data Pipeline & Packed-Sequence EOS Isolation | `strataq.data.{chunking,synthetic_datasets,production_datasets}` | `tier1/test_f10_f13_proxy_sglang_train.py` (5 tests: `chunk_token_sequence` 2048-token chunking, `pack_trajectories` EOS=`248046` & `seq_idx` isolation, `generate_synthetic_memory_dataset` all 5 categories, deterministic seed reproducibility, unified `(history, query, response)` sample structure) | `tier2/test_f10_f13_train_edges.py` (5 tests: empty token sequence, single-token & exact-multiple-of-2048 chunks, oversized trajectory > `max_pack_tokens`, invalid `chunk_tokens <= 0`, `num_samples=0` or invalid category error) | T3-07, T3-08, T3-11 | W4, W6 |
| **F13** | Frozen-Backbone Stage 1 CPT & Stage 2 Top-64 KL Distillation Trainer | `strataq.training.{losses,schedule,teacher_cache,trainer}` | `tier1/test_f10_f13_proxy_sglang_train.py` (6 tests: `top_k_forward_kl_loss_ref`, `WSDSchedule`, `TeacherTopKCache`, `StrataQTrainer` CPT & distill `dry_run()`, torch KL parity & step) | `tier2/test_f10_f13_train_edges.py` (6 tests: `k > vocab_size` / `temperature <= 0`, all-masked KL, `WSDSchedule` bounds, `TeacherTopKCache` corrupt batch, invalid trainer `stage`, nonexistent `--resume-from`) | T3-07, T3-08, T3-09, T3-11 | W4, W5, W7 |
| **F14** | Evaluation Harness, Memory Benchmarks & Efficiency Profiler | `strataq.eval.{metrics,benchmarks,runner}` | `tier1/test_f14_f18_eval_cli_colab.py` (5 tests: `exact_match` & `token_f1`, `score_abstention`, `score_update_tracking` & `score_rule_application`, `summarize_eval_report` with baseline regression delta, benchmark smoke suite `"kitten named memmy"` & 40 MiB state profile) | `tier2/test_f14_f18_eval_colab_edges.py` (5 tests: empty/whitespace strings & punctuation normalization, false-positive vs true abstention, outdated vs updated fact tracking, empty `results` summary, missing baseline metrics edge) | T3-10, T3-11, T3-12 | W5, W6, W9 |
| **F15** | Unified CLI & Project Documentation | `python -m strataq` (`cli.py`, `__main__.py`), `README.md` | `tier1/test_f14_f18_eval_cli_colab.py` (6 tests: `validate-config`, `plan-resources --json`, `prepare-data`, `train --dry-run` + `eval --dry-run`, `inspect-snapshot` + `analyze-benchmark` + `build-notebooks`, `README.md` Colab launch URLs & Qwen4 docs) | `tier2/test_f14_f18_eval_colab_edges.py` (5 tests: unknown subcommand, broken JSON/invalid config, invalid GPU SKU, mismatched `--expected-identity`, missing input file) | T3-03, T3-11, T3-13, T3-15 | W1, W2, W4, W6, W8, W10 |
| **F16** | Drive ↔ GitHub ↔ HF Transfer Speed Benchmark Framework | `strataq.colab.benchmark` | `tier1/test_f14_f18_eval_cli_colab.py` (5 tests: `TransferBenchmarkReport` serialization/parsing, HF Hub vs Drive recommendations, small-file FUSE warning & `.tar` recommendation, flush latency reporting) | `tier2/test_f14_f18_eval_colab_edges.py` (5 tests: zero/negative throughput, missing optional channels, extreme `drive_flush_latency_s` -> Drive API commit, malformed JSON, tie-breaking determinism) | T3-13, T3-16 | W7, W8 |
| **F17** | Double-Layer Quota-Safe Colab Controller & 300s-Safe Headless MCP/CLI Runner | `strataq.colab.controller` (`ColabRunConfig`, `run_quota_safe_job`), `strataq.colab.headless_runner` (`COLAB_MCP_ENDPOINT`, `MCP_EXECUTE_CODE_TIMEOUT_SECONDS=300`, `HeadlessJobSpec`, `launch_async_job`, `poll_async_job`, `run_with_outer_teardown`, `render_mcp_*`, `render_cli_commands`) | `tier1/test_f14_f18_eval_cli_colab.py` (7 tests: inner controller `status.json` + `DONE.sha256`, `flush_drive` BEFORE `unassign_runtime`, `auto_unassign=False`, detached `<5s` launch + poll, outer `delete_runtime_fn`, snippet rendering) | `tier2/test_f14_f18_eval_colab_edges.py` (8 tests: child crash/exit flush+unassign, wall/stall watchdogs, `flush_drive` exception still unassigns, `mcp_call_budget_seconds >= 300` rejected, outer error/stall/`KeyboardInterrupt` still invokes `delete_runtime_fn`, missing/corrupt job dir) | T3-15, T3-16, T3-17, T3-18 | W7, W8, W9, W10 |
| **F18** | Google Drive Dual-Folder Sync, Turnkey Notebooks & Colab Automation Kit | `strataq.colab.{drive_sync,notebook_builder,headless_runner}`, `notebooks/00..03*.ipynb` (`02_train_strataq_qwen4.ipynb`, `03_eval_strataq_qwen4.ipynb`), `scripts/{colab_bootstrap.sh,colab_headless_run.py}`, `docs/COLAB_AUTO_SETUP.md`, `.agents/skills/colab-autonomous-gpu/SKILL.md`, `configs/colab_mcp_config.example.json` | `tier1/test_f14_f18_eval_cli_colab.py` (6 tests: `build_all_notebooks`, `validate_notebook`, configurable Drive folder IDs & `application/vnd.google.colaboratory`, offline `drive_sync`, `colab_bootstrap.sh` `bash -n`, `validate_handoff_kit`) | `tier2/test_f14_f18_eval_colab_edges.py` (7 tests: `validate_notebook` negative AST cases, offline `drive_sync` 404/403 scope diagnostics, `validate_handoff_kit` incomplete/corrupt repo rejection) | T3-14, T3-15, T3-16, T3-18 | W7, W8, W9, W10 |
| **F19** | StrataQ L1/L2 Stratification, Plan C Evolving Memory & Backward-Compat Shim | `strataq.memory.{strataq_adapter,qsa_parametric_cache,qsa_l2_page_bank}`, `memt_qwen4` compat shim | `tests/unit/test_evolving_lifecycle.py` (pure CPU), `tests/unit/test_strataq_backward_compat.py` (pure CPU), `tests/test_strataq_v3_torch.py`, `tests/test_strataq_v4_torch.py` | Pure-tensor `not hasattr(pg, "text") and not hasattr(pg, "token_ids")`, negation-protection guard, Stage A + Stage B changelog compaction, legacy `memt-*` config/wire-format acceptance | — | — |

---

## 3. Test Architecture

### Directory Layout (`tests/`)
```text
tests/
├── test_ascend_npu_backend.py                     # Huawei Ascend DaVinci NPU co-design tests
├── test_factual_lora_patch_torch.py               # Optional factual LoRA patch tests
├── test_over_refusal_patch_torch.py               # Optional over-refusal projection patch tests
├── test_stage_a_eval_and_pseudonymizer.py         # External eval + pseudonymizer tests
├── test_strataq_v2_and_datasets.py                # StrataQ v2 + dataset pipeline tests
├── test_strataq_v2_torch.py                       # Dual-tier Hopfield PyTorch tests
├── test_strataq_v3_torch.py                       # StrataQ QSA calibration & <=320 MiB L1 snapshot tests
├── test_strataq_v4_torch.py                       # StrataQ L2 page bank + Plan C evolving lifecycle PyTorch tests
├── unit/
│   ├── test_evolving_lifecycle.py                 # Pure-Python CPU Plan C Stage A/B evolving memory tests
│   ├── test_strataq_backward_compat.py            # Pure-Python `strataq` <-> `memt_qwen4` & dual config compat tests
│   ├── test_m1_*.py .. test_m5_*.py               # Modular unit suites (incl. `test_m5_stage2_runner.py`, `test_m5_windows_compat.py`)
└── e2e/
    ├── __init__.py
    ├── conftest.py                                # Shared fixtures, pytest markers, repo/config paths, deterministic tmp dirs
    ├── harness.py                                 # Opaque-box CLI runner (`python -m strataq`), canonical config dicts, snapshot corrupter, hook recorder
    ├── tier1/                                     # Feature Coverage (>=95 tests, >=5 per F1–F18)
    ├── tier2/                                     # Boundary & Corner Cases (>=95 tests, >=5 per F1–F18)
    ├── tier3/                                     # Cross-Feature Pairwise Combinations (>=22 tests)
    └── tier4/                                     # Real-World Application Scenarios (10 workflows)
```

### Harness & Fixtures Contract (`tests/e2e/harness.py` & `tests/e2e/conftest.py`)
- **Constants**:
  - `REPO_ROOT`, `SRC_DIR`, `CONFIGS_DIR`, `NOTEBOOKS_DIR`, `SCRIPTS_DIR`
  - `DRIVE_FOLDER_ID = DEFAULT_DRIVE_PROJECT_FOLDER_ID` (`"YOUR_STRATAQ_DRIVE_FOLDER_ID"`), `COLAB_NOTEBOOKS_FOLDER_ID = DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID` (`"YOUR_COLAB_NOTEBOOKS_FOLDER_ID"`), `COLAB_NOTEBOOK_MIME_TYPE = "application/vnd.google.colaboratory"`
  - `CANONICAL_MEMORY_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)`
  - `CANONICAL_MEMT_PARAMS = 450_931_360`, `CANONICAL_STATE_BYTES_FP32 = 41_943_040`, `CANONICAL_EOS_TOKEN_IDS = (248046, 248044)`
- **CLI Opaque-Box Runner**:
  - `run_cli(args, ...)` executes `[sys.executable, "-m", "strataq", *args]` via `subprocess.run` with `PYTHONPATH=str(SRC_DIR)` prepended cleanly (never modifies repo files).
- **Hook Recorder & Snapshot Helpers**:
  - `RuntimeHookRecorder`, `make_deterministic_state_tensors`, binary `.safetensors` mutators, `build_sample_benchmark_report_dict`, `build_tiny_config_dict`, `extract_field`.

---

## 4. Real-World Application Scenarios (Tier 4 — 10 Workflows)

1. **W1 — New Qwen4-35B-A3B StrataQ Onboarding & Config Audit**: Validate shipped StrataQ and backward-compatible legacy configs via CLI `validate-config --strict`, verify exact parameter & state counts, and confirm rejection of misconfigured `flash_attention_2` / class-default configs.
2. **W2 — Multi-Tier Colab GPU SKU Resource Planning**: Compare `plan-resources --json` across all 6 Colab SKUs (`T4`..`H100_80GB`) for BF16 vs FP8 vs tiny configs.
3. **W3 — Stateful Multi-Turn Memory Commit, Snapshot Persistence & Identity-Verified Reload**: Format Qwen4 chat messages, commit history into `StrataQSession`, export & verify `.safetensors` snapshot (`strataq-memory-v1` / legacy `memt-memory-v1`), reload into a fresh session, test `memory_read=False` ablation, and reject cross-config identity mismatch.
4. **W4 — Synthetic Memory Dataset Generation, EOS-Isolated Packing & Training Dry-Run**: Run CLI `prepare-data`, verify 2048-token chunking & EOS=`248046` isolation, test `TeacherTopKCache`, WSD LR & Top-64 KL math, and run `train --stage cpt --dry-run` and `train --stage distill --dry-run`.
5. **W5 — Memory Engine Mathematical End-to-End Verification**: Appendix B.2 init → sequential vs WY-chunked Stable GDN-2 parity (`<= 1e-5`) & spectral stability (`<= 1`) → `SoftCapSiLU(τ=2.0)` snapshot read → `.safetensors` round-trip → structured memory scoring.
6. **W6 — Qwen4 Dual-Tokenizer Chat Parsing, SGLang Contract Check & Evaluation Pipeline**: Resolve `tokenizer-compat/` without `trust_remote_code`, parse `<think>` + `<tool_call>`, validate SGLang `>= 1.0.0` `qwen4_exp` contract, and run CLI `eval --dry-run`.
7. **W7 — Low-Cost CPU Transfer Benchmark Analysis → Storage-Split Decision Plan**: Simulate HF Hub fast vs throttled scenarios and run CLI `analyze-benchmark`.
8. **W8 — Double-Layer Quota-Safe Colab Execution**: Exercise inner `run_quota_safe_job` AND headless Colab MCP/CLI `launch_async_job` + `poll_async_job` + `run_with_outer_teardown`, guaranteeing `<5s` launch, `flush_drive` BEFORE `unassign_runtime`, and unconditional `delete_runtime_fn`.
9. **W9 — Turnkey Colab Notebook Suite, Automation Kit Audit & Dual-Folder Drive Sync Diagnostics**: Run CLI `build-notebooks --output-dir <tmp> --verify`, inspect all 4 generated notebooks (`00_infra_benchmark.ipynb`..`03_eval_strataq_qwen4.ipynb`), run `validate_handoff_kit(repo_root)`, check `scripts/colab_bootstrap.sh`, and verify offline Drive sync targeting `DEFAULT_DRIVE_PROJECT_FOLDER_ID` (`YOUR_STRATAQ_DRIVE_FOLDER_ID`) and `DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID` (`YOUR_COLAB_NOTEBOOKS_FOLDER_ID`).
10. **W10 — Full Repository Operational Readiness Gate**: End-to-end check tying together configs, `README.md` 1-click Colab URLs pointing to `CHEN-CR-JS/StrataQ`, committed `notebooks/00..03*.ipynb`, Colab automation kit (`validate_handoff_kit`), `scripts/colab_bootstrap.sh`, CLI `--help` + core subcommands, and optional PyTorch synthetic proxy smoke path (`@pytest.mark.torch`).

---

## 5. Coverage Thresholds & Verification Gates

| Metric | Required Minimum | Target |
|---|---|---|
| Tier 1 (Feature Coverage, F1–F18) | `>= 5` tests/feature (`>= 90` total) | `>= 97` tests |
| Tier 2 (Boundary & Corner Cases, F1–F18) | `>= 5` tests/feature (`>= 90` total) | `>= 99` tests |
| Tier 3 (Cross-Feature Pairwise Combinations) | `>= 18` tests | `>= 22` tests |
| Tier 4 (Real-World Application Scenarios) | `>= 9` workflows | `10` workflows |
| **Total E2E Test Cases** | **`>= 207`** | **`>= 228`** |
| Top-level `strataq` / `memt_qwen4` / `torch` imports in `tests/e2e/` | `0` | `0` |
| Trivial / vacuous assertions (`assert True`, `assert x is not None` only) | `0` | `0` |
| Static checks (`compileall`, `ruff check tests/e2e`, `pytest --collect-only`) | 100% clean (exit 0) | 100% clean |
