---
description: Standing workspace guardrails for StrataQ (CHEN-CR-JS/StrataQ) — zero local bloat, complete Drive backup, GPU quota hygiene, MIT clean-room lineage from MemT-1.0, and zero-leakage evaluation.
---

# StrataQ (`CHEN-CR-JS/StrataQ`) Standing Guardrails

## 1. Local Zero-Bloat & Complete 30 TB Drive Mirror
- Keep ONLY this lightweight git repo on the local PC. NEVER download model weights, datasets, HF caches, wheels, `best_strataq_adapter.safetensors` (~38.8 MiB), or legacy ~902 MB `memt_block.safetensors` checkpoints locally, and NEVER install heavy ML stacks (`torch`/CUDA/`transformers`) locally.
- Maintain a complete backup of ALL non-secret project assets inside Google Drive `StrataQ/` (configure via `STRATAQ_DRIVE_FOLDER_ID`) across its 10 canonical subdirectories (`weights/`, `checkpoints/`, `datasets/`, `hf_cache/`, `wheels/`, `logs/`, `eval_reports/`, `snapshots/`, `benchmarks/`, `workspace_mirror/`).
- Pre-stage heavy assets (weights, pre-tokenized `.jsonl.gz` datasets, offline delta wheels) on `< 0.01 CU` Colab CPU runtimes before provisioning paid GPUs.

## 2. Colab GPU Quota Hygiene
- Enforce double-layer teardown (inner `runtime.unassign()` + outer `delete_runtime`) and verify `list_runtimes() == {}` after every job finishes, fails, or aborts.
- Never terminate or interfere with the user's own interactive browser CPU Colab tabs; only manage agent-created runtimes.

## 3. Repository, License & Validation Discipline
- Keep **StrataQ** (`strataq`, with backward-compatible `memt_qwen4` shim) 100% clean-room **MIT** with explicit academic credit to original **MemT-1.0** (`arXiv:2610.26825v3`, `MemTensor/MemT-1.0`); never copy upstream PolyForm code or describe this repository as a fork.
- NEVER place `AGENTS.md` or `GEMINI.md` at the repository root (explicitly rejected by `validate_handoff_kit` in `src/strataq/colab/headless_runner.py`).
- Never commit secrets, logs, or heavy binary artifacts. Keep commits local until the user explicitly approves `git push`.

## 4. Data & Evaluation Integrity
- Maintain strict entity/topic disjointness between training corpora and held-out Stage 3 evaluation suites.
- Verify zero-leakage pure-tensor memory evaluation (conversation history cleared, relying exclusively on StrataQ's `<= 320 MiB` L1 + L2 pure-tensor state or 40 MiB FP32 state, with zero `.text` / `.token_ids` stored on L2 pages) before claiming recall metrics.
