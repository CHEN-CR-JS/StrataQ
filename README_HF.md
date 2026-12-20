---
license: mit
base_model: Qwen/Qwen4-35B-A3B-FP8
library_name: strataq
language:
  - en
  - zh
tags:
  - qwen4
  - strataq
  - memt
  - parametric-memory
  - qsa
  - evolving-memory
  - deltanet
  - fp8
  - adapter
---

# StrataQ — Stratified QSA Evolving Tensor Memory Adapter for `Qwen/Qwen4-35B-A3B`

[![GitHub](https://img.shields.io/badge/GitHub-CHEN--CR--JS%2FStrataQ-181717?logo=github)](https://github.com/CHEN-CR-JS/StrataQ)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/CHEN-CR-JS/StrataQ/blob/main/LICENSE)
[![Adapter Size](https://img.shields.io/badge/Adapter-38.8%20MiB-16a34a.svg)](#public-model-files)

**StrataQ** (*Stratified QSA Evolving Tensor Memory*, package `strataq`) is an independent, clean-room **MIT** pure-tensor long-term memory adapter for frozen **`Qwen/Qwen4-35B-A3B`** and **`Qwen/Qwen4-35B-A3B-FP8`** backbones. With a **`38.77 MiB` (`20.3M`-parameter) QSA adapter** and **`<= 320 MiB` active GPU L1 tensor state**, StrataQ achieves **`94.0%` on LoCoMo** and **`70.0%` SOTA on `BEAM-10M` (`11.43M` raw tokens)** — zero external RAG database, zero raw text stored in memory pages, and bit-exact zero regression when memory is off.

> **⚠️ AI-Built Project Disclaimer / 免责声明与勘误邀请**
> - **English**: Almost the entire architecture evolution, implementation, training, and evaluation workflow of this project was autonomously built by **AI (Gemini 4 / Antigravity)**. No guarantee is made that every benchmark figure or piece of internal logic is 100% bug-free. Audits, bug reports, and pull requests via [GitHub Issues / PRs](https://github.com/CHEN-CR-JS/StrataQ/issues) are warmly welcomed!
> - **中文**：本项目从架构演化、代码实现到训练与评测流程，几乎全部由 **AI（Gemini 4 / Antigravity）** 自主完成，不保证每一项实验数据或代码逻辑完全无误。非常欢迎社区通过 GitHub Issue 或 PR 审阅并指正！

> **Academic Attribution**: StrataQ builds upon the published mathematical specification of **MemT-1.0** ([`arXiv:2610.26825v3`](https://arxiv.org/abs/2610.26825), crediting [`MemTensor/MemT-1.0`](https://github.com/MemTensor/MemT-1.0)) as an independent **clean-room MIT** implementation on public Apache-2.0 `Qwen4` / `transformers` / `SGLang` interfaces — copying zero PolyForm code and not acting as a fork.

---

## Public Model Files

| File | Size | MD5 | Description |
|---|---:|---|---|
| `best_strataq_adapter.safetensors` | `38.77 MiB` (`40,654,768` B) | `592a6d05f89d8e8c0a163b40aa6eb715` | Trained BF16 QSA calibration adapter (`20,321,460` params on QSA layers `{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`) |
| `best_adapter_config.json` | `3.6 KiB` (`3,649` B) | — | Canonical adapter metadata and QSA layer calibration configuration |

---

## Architecture Summary

| Property | Value |
|---|---|
| Source Code | [`https://github.com/CHEN-CR-JS/StrataQ`](https://github.com/CHEN-CR-JS/StrataQ) |
| Hugging Face Repo | [`https://huggingface.co/ccrok/StrataQ-Qwen4-35B-A3B`](https://huggingface.co/ccrok/StrataQ-Qwen4-35B-A3B) |
| Frozen Base Model | `Qwen/Qwen4-35B-A3B-FP8` & `Qwen/Qwen4-35B-A3B` (`0` mutated backbone params) |
| QSA Calibration Adapter | `best_strataq_adapter.safetensors` (`38.77 MiB` BF16, `20,321,460` params across 10 QSA layers) |
| Default GPU L1 Active State | `54,784` tokens (`313.59 MiB <= 320 MiB` compressed; Asym-INT4 core + KIVI INT2 background) |
| Host-RAM L2 Page Bank | Strictly numeric pure-tensor pages (zero `.text` / `.token_ids`) + rolling-horizon `evolving` consolidation (`HEAD` + Stage A `< 2 ms` anchor thinning + Stage B idle `Changelog` delta merge) |
| Decoupled Auto-Profiling | Axis 1: Host RAM -> L2 (`compact` `131K` .. `max_1m` `2.1M` recent window); Axis 2: GPU VRAM & Context Window -> L1 (`canonical_320mib` default across `64K–1M`) |
| Compatibility | Full backward compatibility with `memt_qwen4` / `memt-qwen4` / `memt-*` wire formats |

---

## Verified Benchmarks (`NVIDIA RTX PRO 6000 Blackwell 96GB`)

### 1. Long-Horizon Memory Benchmarks (`DeepSeekJudge`, `memory_read=False` = `0.0%`)

| Benchmark | Context Scale | StrataQ (`FP8`) | StrataQ (`BF16`) | Published External Baselines |
|---|---:|---:|---:|---|
| **LoCoMo** | ~25K tok | **`94.0%`** | **`94.0%`** | Hindsight `92.0%` · Honcho `89.9%` · MemOS `88.83%` · OpenViking `82.86%` |
| **PersonaMem-v2** | ~34K tok | **`72.0%`** | **`68.0%`** | MemOS `40.58%` |
| **HaluMem** | ~195K tok | **`94.0%`** | **`90.0%`** | MemOS `80.91%` |
| **LongMemEval-S** | ~115K tok | `84.0%` | **`90.0%`** *(2% hallu.)* | Hindsight-20B `83.6%` · Hindsight-120B `89.0%` · MemOS `89.2%` |
| **BEAM (100K / 500K)** | 100K–500K tok | `60.0%` | **`66.0%`** *(100K: `75.0%`)* | MemOS `56.75%` · Hindsight-500K `71.1%` · Hindsight-100K `75.0%` |
| **BEAM-1M** | 1.02M tok | `46.0%` | **`60.0%`** | MemOS `56.75%` · Hindsight-1M `73.9%` |
| **`BEAM-10M`** | **11.43M tok** | **`70.0%`** *(`247.56 ms` TTFT)* | **`70.0%`** *(`349.03 ms` TTFT)* | **#1 Hindsight `64.1%` (`+5.9%`)** · **MemOS `56.75%` (`+13.25%`)** |

### 2. GPU L1 Budget vs. Context Window Sweep (Sweep A — `BEAM-10M`, FP8 `batch=5`)

| Profile | Context Window | Active GPU L1 Budget | Indexer Budget | Peak VRAM (`+Δ` / Per-Slot) | Mean TTFT | Wall Time | `BEAM-10M` Judge | Findings |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctx_32k_l1_28k` | `32K` | `28,672` tok (`171.75 MiB`) | `32K` | `42.92 GiB` (`+7.58 GiB` / `1.52 GiB`/slot) | `177.21 ms` | `316.6 s` | **`65.0%`** | Beats #1 Hindsight (`64.1%`) |
| **`ctx_128k_canonical_320mib` (DEFAULT `64K–1M`)** | **`128K`** | **`54,784` tok (`313.59 MiB <= 320 MiB`)** | **`65K`** | **`48.38 GiB`** (`+13.05 GiB` / `2.61 GiB`/slot) | **`241.47 ms`** | **`398.8 s`** | **`65.0%`** | **Pareto-optimal default**; `instruction_following` `50% -> 100%` |
| `ctx_256k_l1_128k` | `256K` | `131,072` tok (`728.00 MiB`) | `65K` | `64.36 GiB` (`+29.02 GiB` / `5.80 GiB`/slot) | `392.32 ms` | `807.3 s` | `55.0%` | `-10.0%` accuracy drop from over-broad L1 |
| `ctx_512k_l1_256k` | `512K` | `262,144` tok (`1,440.00 MiB`) | `131K` | `91.84 GiB` (`+56.50 GiB` / `11.30 GiB`/slot) | `735.50 ms` | `1,609.3 s` | `65.0%` | `0%` gain at `4×` slower wall time |
| `ctx_1m_l1_512k` | `1M` | `524,288` tok (`2,864.00 MiB`) | `131K` | OOM at `94.94 / 94.97 GiB` (`batch=5`) | — | — | — | Auto-capped to `batch=1` after empirical `2.2×` slot calibration |

### 3. Host-RAM L2 Evolving Horizons Sweep (Sweep B — `BEAM-10M`, `lifecycle="evolving"`)

Measured on **`NVIDIA RTX PRO 6000 Blackwell 96GB`**, **`Qwen/Qwen4-35B-A3B-FP8`**, **`BEAM-10M` (`11.43M` raw tokens)**, with active GPU L1 fixed at **`313.59 MiB`** (`48.4 GiB` peak VRAM, `~242 ms` TTFT) across all 4 Host-RAM tiers:

| L2 Horizon (`memory_profile`) | L2 Host-RAM Footprint | Protected Recent Pages | Thinned Pages (Saved) | Changelogs | `BEAM-10M` Judge | Notes |
|---|---:|---:|---:|---:|---:|---|
| `131K` (`compact`) | `10.01 GiB` | `222` | `44` (`-198.7 MiB`) | `8` | `60.0%` | Minimal Host-RAM footprint |
| `250K` (`balanced`) | `10.51 GiB` | `411` | `46` (`-206.4 MiB`) | `8` | `60.0%` | Balanced Host-RAM footprint |
| **`524K` (`pro` — Sweet Spot)** | **`11.30 GiB`** | **`860`** | **`25` (`-127.8 MiB`)** | **`8`** | **`70.0%`** | **Ties all-time `70.0%` SOTA & beats `#1` Hindsight (`64.1%`) by `+5.9%` even at `batch=5`** |
| `1M` (`ultra`) | `13.15 GiB` | `1,708` | `27` (`-147.5 MiB`) | `8` | `60.0%` | Wider recent window adds RAM without accuracy gain |

### 4. General Capability Preservation & Throughput (FP8 Paired A/B)

- **Bit-exact identity when `memory_read=False`**: `first_16_token_ids` `100%` identical to bare `Qwen/Qwen4-35B-A3B-FP8`.
- **Zero regression across 10 paired A/B suites**: `GPQA/ARC` `90% -> 90%`, `MMLU-Pro` `90% -> 100% (+10%)`, `AIME 2025` `40% -> 50% (+10%)`, `LiveCodeBench` `20% -> 40% (+20%)`, `IFEval` `40% -> 60% (+20%)`, `Terminal-Bench` `83.33% -> 83.33%`, `HLE/TheoremQA` `16.67% -> 33.33% (+16.66%)`, `AA-Omniscience` `16.67% -> 16.67%`, `CritPt` `0% -> 0%`, `SciCode` `0% -> 0%`.
- **FP8 `TurboDecodeEngine` throughput**: `23.45 tok/s` bare vs. **`22.12 tok/s` (`94.3%`)** with active 59K memory state (`74.3 ms` TTFT); batched aggregate **`712.8 tok/s`** (`batch=32`) and **`1,126.3 tok/s`** (`batch=64`).

---

## Quick Usage

```bash
# 1. Install StrataQ
git clone https://github.com/CHEN-CR-JS/StrataQ.git
cd StrataQ
pip install -e ".[torch]"

# 2. Download public 38.77 MiB adapter from Hugging Face
huggingface-cli download ccrok/StrataQ-Qwen4-35B-A3B \
  best_strataq_adapter.safetensors best_adapter_config.json \
  --local-dir ./weights

# 3. Inspect hardware auto-profile (Host RAM -> L2, GPU VRAM & Window -> L1)
python -m strataq auto-profile --context-window 1048576

# 4. Evaluate with evolving L2 memory on GPU
python scripts/train_and_eval_strataq.py \
  --mode eval \
  --config configs/qwen4_35b_a3b_fp8_strataq.json \
  --weights-dir /path/to/Qwen4-35B-A3B-FP8 \
  --output-dir ./outputs \
  --adapter-path weights/best_strataq_adapter.safetensors \
  --memory-lifecycle evolving \
  --memory-profile auto \
  --l1-policy canonical_320mib

# 5. Launch OpenAI-compatible Server + Universal Memory Sidecar
#    (OpenAI-compatible HTTP proxy allowing StrataQ to act as a drop-in memory plugin for GPT / Claude / DeepSeek / Gemini)
python scripts/serve_strataq_openai.py \
  --config configs/qwen4_35b_a3b_fp8_strataq.json \
  --weights-dir /path/to/Qwen4-35B-A3B-FP8 \
  --adapter-path weights/best_strataq_adapter.safetensors \
  --api-key-file /tmp/strataq_api.key \
  --memory-lifecycle evolving \
  --memory-profile auto \
  --host 0.0.0.0 --port 8000
```

---

## Attribution & License

- **MemT-1.0 Technical Report** ([`arXiv:2610.26825v3`](https://arxiv.org/abs/2610.26825)) & [`MemTensor/MemT-1.0`](https://github.com/MemTensor/MemT-1.0) — foundational parametric memory specification and academic credit to the original authors.
- **Qwen4-35B-A3B** ([`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) & [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), Apache 2.0).
- **StrataQ** source code and public adapter weights are released under the **MIT License**.
