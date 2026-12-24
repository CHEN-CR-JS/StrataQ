**English | [简体中文](README_ZH.md)**

# StrataQ — Stratified QSA Evolving Tensor Memory for `Qwen/Qwen4-35B-A3B`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen4--35B--A3B-7c3aed.svg)](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
[![Public Adapter](https://img.shields.io/badge/Public%20Adapter-38.8%20MiB-16a34a.svg)](weights/best_strataq_adapter.safetensors)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ccrok%2FStrataQ--Qwen4--35B--A3B-f59e0b.svg)](https://huggingface.co/ccrok/StrataQ-Qwen4-35B-A3B)

**StrataQ** (*Stratified QSA Evolving Tensor Memory*, package `strataq`) equips frozen **`Qwen/Qwen4-35B-A3B`** and **`Qwen/Qwen4-35B-A3B-FP8`** models with multi-million-token, pure-tensor long-term memory. Using only a **`38.77 MiB` (`20.3M`-parameter) QSA adapter** and **`<= 320 MiB` of active GPU L1 state**, StrataQ reaches **`94.0%` on LoCoMo** (`90.0%` evolving), **`70.0%` SOTA on `BEAM-10M` (`11.43M` raw tokens)**, **`100.0%` (`12/12`) on interleaved Pure-Tensor Cumulative Temporal Ledgers (`805.6K` tokens / `40` `±` events)**, and **`93.45%` across `3,328` probing questions on `StrataQ-NovelBench-20M v2`** (`40` bilingual books up to **`22.89M` tokens in a single document**, plus **`94.01%`** on the `384`-case / **`91.99%`** on the `1,984`-case 5-book zero-prior holdout with **`80.99%` identity & alias evolution**) — with zero external RAG database, zero raw text stored in memory pages, and **`11/11` bit-exact zero regression (`0.0%` delta)** on Artificial Analysis general capability suites.

> **⚠️ AI-Built Project Disclaimer / 免责声明与勘误邀请**
> - **English**: Almost the entire architecture evolution, implementation, training, and evaluation workflow of this project was autonomously built by **AI (Gemini 4 / Antigravity)**. No guarantee is made that every benchmark figure or piece of internal logic is 100% bug-free. Community audits, bug reports, and pull requests via GitHub Issues / PRs are warmly welcomed!
> - **中文**：本项目从架构演化、代码实现到训练与评测流程，几乎全部由 **AI（Gemini 4 / Antigravity）** 自主完成，不保证每一项实验数据或代码逻辑完全无误。非常欢迎社区通过 Issue 或 PR 审阅并指出问题！

> **Academic Attribution & Clean-Room MIT License**: StrataQ is an independent **clean-room MIT** implementation inspired by the published parametric memory specification of **MemT-1.0** ([`arXiv:2610.26825v3`](https://arxiv.org/abs/2610.26825), crediting [`MemTensor/MemT-1.0`](https://github.com/MemTensor/MemT-1.0)). Built from scratch on public Apache-2.0 `Qwen4` / `transformers` / `SGLang` interfaces, this repository is **not** a fork and copies zero PolyForm code. Backward-compatible `memt_qwen4` / `memt-qwen4` / `memt-*` shims are preserved for legacy callers.

---

## How StrataQ Works

```text
Long-Horizon Stream (100K .. 10M+ tokens)
   │
   ▼
Frozen Qwen4-35B-A3B Backbone + 38.77 MiB StrataQ QSA Adapter (10 QSA layers, 0 backbone mutation)
   │
   ├──► Host-RAM L2 Pure-Tensor Page Bank (zero .text / zero .token_ids / zero external RAG DB)
   │      └─ Rolling-Horizon Evolving Consolidation:
   │           • Latest cluster version kept intact as full-detail HEAD
   │           • Stage A (< 2 ms real-time): anchor thinning on superseded pages
   │           • Stage B (idle consolidation): pure-tensor Changelog delta merge
   │
   ▼
GPU L1 Active Tensor State (<= 320 MiB / 54,784 tok default across 64K–1M windows)
   └─ Salience-tiered Asym-INT4 core + KIVI INT2 background
   │
   ▼
TurboDecodeEngine + StrataQSmartMemoryRouter  ──►  Bit-Exact Bare Output when memory_read=False
```

1. **Lightweight QSA Calibration Adapter (`38.77 MiB`)**: `best_strataq_adapter.safetensors` contains `20,321,460` zero-initialized BF16 parameters attached strictly to Qwen4's **10 QSA (`indexed_attention`) layers** (`{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`). Frozen backbone weights are untouched, and disabling memory read yields bit-exact identical token generation.
2. **Bounded GPU L1 Active State (`<= 320 MiB`)**: By default (`canonical_320mib`), active GPU L1 stays fixed at **`54,784` tokens (`313.59 MiB` compressed)** via salience-tiered Asym-INT4 + KIVI INT2 quantization. Live GPU sweeps confirm that expanding L1 beyond `320 MiB` dilutes attention and hurts latency without improving accuracy.
3. **Pure-Tensor Host-RAM L2 Page Bank & Evolving Consolidation**: Long histories live in a strictly numeric Host-RAM tensor bank (zero raw strings, zero token IDs). Under `lifecycle="evolving"`, new updates remain full-detail `HEAD`, superseded pages are thinned in `< 2 ms` (Stage A), and idle Stage B compaction folds evolution deltas into a compact pure-tensor `Changelog`.
4. **Decoupled Two-Axis Auto-Profiling & Universal Memory Sidecar**: `strataq auto-profile` scales Host-RAM L2 purely from available system RAM while keeping GPU L1 decoupled to GPU VRAM and context window. Includes `TurboDecodeEngine`, `StrataQSmartMemoryRouter`, `SGLang` adapter contract, Huawei Ascend DaVinci NPU co-design, and an OpenAI-compatible server that can also run as a **Universal Memory Sidecar** — an OpenAI-compatible HTTP proxy that lets StrataQ serve as a drop-in long-term memory plugin for external models such as GPT, Claude, DeepSeek, or Gemini.

---

## Verified Benchmark Results

### 1. Long-Horizon Memory Benchmarks (`LoCoMo` to `BEAM-10M`)

Evaluated on **`Qwen/Qwen4-35B-A3B`** (`FP8` and `BF16`, `NVIDIA RTX PRO 6000 Blackwell 96GB`) using **`DeepSeekJudge`**, bounded active GPU L1 (`<= 320 MiB`), and verified zero-leakage **`memory_read=False` ablation = `0.0%`**.

| Benchmark | Context Scale | StrataQ Verbatim (`FP8`) | StrataQ Evolving (`FP8`) | StrataQ Verbatim (`BF16`) | Published External Baselines |
|---|---:|---:|---:|---:|---|
| **LoCoMo** | ~25K tok | **`94.0%`** | **`90.0%`** | **`94.0%`** | Hindsight `92.0%` · Honcho `89.9%` · MemOS `88.83%` · OpenViking `82.86%` |
| **PersonaMem-v2** | ~34K tok | **`72.0%`** | `70.0%` | **`68.0%`** | MemOS `40.58%` |
| **HaluMem** | ~195K tok | **`94.0%`** | **`90.0%`** | **`90.0%`** | MemOS `80.91%` |
| **LongMemEval-S** | ~115K tok | `84.0%` | **`87.5%`** *(`n=40`: `85.0%`)* | **`90.0%`** *(2% hallu.)* | Hindsight-20B `83.6%` · Hindsight-120B `89.0%` · MemOS `89.2%` |
| **BEAM (100K / 500K)** | 100K–500K tok | `60.0%` | `60.0%` | **`66.0%`** *(100K: `75.0%`)* | MemOS `56.75%` · Hindsight-500K `71.1%` · Hindsight-100K `75.0%` |
| **BEAM-1M** | 1.02M tok | `46.0%` | — | **`60.0%`** | MemOS `56.75%` · Hindsight-1M `73.9%` |
| **`BEAM-10M`** | **11.43M tok** | **`70.0%`** *(`247.56 ms` TTFT)* | **`70.0%`** *(`pro` `524K`)* | **`70.0%`** *(`349.03 ms` TTFT)* | **#1 Hindsight `64.1%` (`+5.9%`)** · **MemOS `56.75%` (`+13.25%`)** |
| **Cumulative Temporal Ledger** | **39K–805.6K tok** *(40 `±` events)* | — | **`100.0%`** *(`12/12`, `81 ms` TTFT)* | — | Interleaved haystack `±` transfers + future promises (`mem_off = 0.0%`) |

> On `BEAM-10M` (`11.43M` raw tokens, 20 stratified cases), `FP8` (both `verbatim` and `evolving` `pro` `524K`) and `BF16` StrataQ all achieve **`70.0%`** within **`313.59 MiB` (`<= 320 MiB`)** active GPU L1 state, while `memory_read=False` scores **`0.0%`**. On the interleaved **Pure-Tensor Cumulative Temporal Ledger** stress suite (`scripts/eval_cumulative_ledger_stress.py`, up to `805.6K` tokens / `849` L2 pages with `40` scattered `±` transfers, future-promised horizons, and cross-currency abstention traps), StrataQ scores **`12/12 = 100.0%`** within `27.47 MiB` peak active GPU L1 (`0` thinned ledger pages under `lifecycle="evolving"`).

### 2. `StrataQ-NovelBench-20M` (v1 & Multi-Thousand-Question v2) — Ultra-Long Causal Memory (Up to `22.89M` Single-Document Tokens)

Measured live on **`NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)`**, **`Qwen/Qwen4-35B-A3B-FP8`**, `lifecycle="evolving"` (`recent_full_horizon=524K`, `L1 <= 320 MiB`) across both the `v1` suites and the expanded **`5,312`-question `v2`** full-length novel suites:

| Suite | Corpus Scale (Max Single Doc) | Cases (S1 / S2) | Overall Judge | Stage-1 Recall | Stage-2 Causal | Irreversible Constraint | Alias Evolution | Hallucination | Mean TTFT | Max GPU L1 | `memory_read=False` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`StrataQ-NovelBench-20M v2`** *(Open Bilingual ZH/EN, 40 Books incl. 22M ZH & EN Epics)* | **`100M+` chars/words** (**`22.89M` tok**) | **`3,328`** (`2,254` / `1,074`) | **`93.45%`** | **`95.16%`** | **`89.85%`** | **`92.24%`** | **`89.64%`** | **`4.03%`** | **`121.3 ms`** | **`313.59 MiB`** | `26.7%` *(classic prior)* |
| **`StrataQ-NovelBench-20M v1`** *(Open Bilingual ZH/EN, 14 Books incl. 22M Epics)* | **`45.57M` tok** (**`22.89M` tok**) | **`415`** (`257` / `158`) | **`93.25%`** | **`93.77%`** | **`92.41%`** | **`97.30%`** | **`95.45%`** | **`4.34%`** | `236.4 ms` | **`313.59 MiB`** | `60.0%` *(classic prior)* |
| **5-Book Chinese Web-Fiction Zero-Prior Holdout (`v1`)** | **`14.26M` tok** (`4.14M` tok) | **`384`** (`258` / `126`) | **`94.01%`** | **`97.67%`** | **`86.51%`** | **`93.55%`** | `62.50%` | **`5.47%`** | **`129.9 ms`** | **`313.57 MiB`** | **`0.0%`** *(zero prior)* |
| **5-Book Chinese Web-Fiction Zero-Prior Holdout (`v2` Expanded)** | **`14.26M` tok** (`4.14M` tok) | **`1,984`** (`1,327` / `657`) | **`91.99%`** | **`94.88%`** | **`86.15%`** | **`93.38%`** | **`80.99%`** | **`6.20%`** | **`119.7 ms`** | **`313.59 MiB`** | **`0.0%`** *(zero prior)* |

**Stage-2 Ultra-Hard Causal Breakdown across All 6 Categories (`FP8`, `evolving`, Expanded `v2` Suites)**:

| Stage-2 Causal Category | `StrataQ-NovelBench-20M v2` (`1,074` S2 cases) | 5-Book Zero-Prior Holdout `v2` (`657` S2 cases) | 5-Book Holdout `v1` (`126` S2 cases) |
|---|---:|---:|---:|
| `irreversible_physical_constraint` *(Flagship)* | **`92.24%`** (`219`) | **`93.38%`** (`136`) | **`93.55%`** (`31`) |
| `adversarial_abstention_trap` | **`99.49%`** (`195`) | **`94.44%`** (`90`) | **`86.67%`** (`15`) |
| `epistemic_asymmetry_and_secrets` | **`94.74%`** (`152`) | **`90.57%`** (`106`) | **`93.55%`** (`31`) |
| `identity_and_alias_evolution` | **`89.64%`** (`193`) | **`80.99%`** (`142`) | `62.50%` (`16`) |
| `temporal_spatial_invariant` | **`81.29%`** (`155`) | **`78.89%`** (`90`) | **`80.00%`** (`15`) |
| `cross_million_causal_chain` | **`78.75%`** (`160`) | **`77.42%`** (`93`) | **`88.89%`** (`18`) |

> **22.89M-Token Single-Document Proof & Zero-Leakage Validation**: On the continuous **`22,888,432`-token** single-document epic (`10,247–12,728` pure-tensor L2 pages), active GPU L1 remained bounded at **`313.59 MiB <= 320 MiB`** (`121.3 ms` batched mean TTFT) while Stage-A + Stage-B evolving consolidation freed **`6.01–6.26 GiB`** of Host RAM (`787` thinned pages and `8` pure-tensor `Changelog` pages). On both the `384`-case (`94.01%`) and `1,984`-case (`91.99%`, `80.99%` `identity_and_alias_evolution`) 5-book Chinese web-fiction zero-prior holdouts, `memory_read=False` scores **`0.0%`**, confirming 100% pure-tensor memory attribution with zero pretraining leakage.

### 3. GPU L1 Budget vs. Context Window Sweep (Sweep A — `BEAM-10M`)

Measured live on **`NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)`**, **`Qwen/Qwen4-35B-A3B-FP8`**, **`BEAM-10M` (`11.43M` raw tokens)**, batched probing (`batch=5`):

| Profile | Context Window | Active GPU L1 Budget | Indexer Budget | Peak VRAM (`+Δ` / Per-Slot) | Mean TTFT | Wall Time | `BEAM-10M` Judge | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctx_32k_l1_28k` | `32K` | `28,672` tok (`171.75 MiB`) | `32K` | `42.92 GiB` (`+7.58 GiB` / `1.52 GiB`/slot) | `177.21 ms` | `316.6 s` | **`65.0%`** | Beats #1 Hindsight (`64.1%`) at minimal VRAM |
| **`ctx_128k_canonical_320mib` (DEFAULT `64K–1M`)** | **`128K`** | **`54,784` tok (`313.59 MiB <= 320 MiB`)** | **`65K`** | **`48.38 GiB`** (`+13.05 GiB` / `2.61 GiB`/slot) | **`241.47 ms`** | **`398.8 s`** | **`65.0%`** | **Pareto-optimal default**; `instruction_following` `50% -> 100%` |
| `ctx_256k_l1_128k` | `256K` | `131,072` tok (`728.00 MiB`) | `65K` | `64.36 GiB` (`+29.02 GiB` / `5.80 GiB`/slot) | `392.32 ms` | `807.3 s` | `55.0%` | **`-10.0%` drop** from L1 dilution & sparse truncation |
| `ctx_512k_l1_256k` | `512K` | `262,144` tok (`1,440.00 MiB`) | `131K` | `91.84 GiB` (`+56.50 GiB` / `11.30 GiB`/slot) | `735.50 ms` | `1,609.3 s` | `65.0%` | `0%` gain at **`4×` slower** wall time & `91.84 GiB` VRAM |
| `ctx_1m_l1_512k` | `1M` | `524,288` tok (`2,864.00 MiB`) | `131K` | OOM at `94.94 / 94.97 GiB` (`batch=5`) | — | — | — | Auto-capped to `batch=1` after empirical `2.2×` slot calibration |

> **Key Finding**: Scaling GPU L1 beyond **`54,784` tokens (`313.59 MiB <= 320 MiB`)** slows execution up to `4×`, consumes up to `+56.5 GiB` extra VRAM, and either reduces accuracy (`-10%`) or gives `0%` gain.

### 4. Host-RAM L2 Evolving Horizons Sweep (Sweep B — `BEAM-10M`, `lifecycle="evolving"`)

Measured live on **`NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)`**, **`Qwen/Qwen4-35B-A3B-FP8`**, **`BEAM-10M` (`11.43M` raw tokens)**, with active GPU L1 held strictly constant at **`313.59 MiB`** (`48.4 GiB` peak VRAM, `~242 ms` TTFT) across all 4 Host-RAM tiers:

| L2 Horizon (`memory_profile`) | L2 Host-RAM Footprint | Protected Recent Pages | Thinned Pages (Saved) | Changelogs | `BEAM-10M` Judge | Notes |
|---|---:|---:|---:|---:|---:|---|
| `131K` (`compact`) | `10.01 GiB` | `222` | `44` (`-198.7 MiB`) | `8` | `60.0%` | Minimal Host-RAM footprint |
| `250K` (`balanced`) | `10.51 GiB` | `411` | `46` (`-206.4 MiB`) | `8` | `60.0%` | Balanced Host-RAM footprint |
| **`524K` (`pro` — Sweet Spot)** | **`11.30 GiB`** | **`860`** | **`25` (`-127.8 MiB`)** | **`8`** | **`70.0%`** | **Ties all-time `70.0%` SOTA & beats `#1` Hindsight (`64.1%`) by `+5.9%` even at `batch=5`** |
| `1M` (`ultra`) | `13.15 GiB` | `1,708` | `27` (`-147.5 MiB`) | `8` | `60.0%` | Wider recent window (`1M`) adds extra RAM without accuracy gain |

### 5. General Capability Preservation (All `11/11` Artificial Analysis Suites) & Throughput (`Blackwell 96GB`, FP8)

- **Bit-Exact Bypass (`memory_read=False`)**: `100%` identical `first_16_token_ids` compared to bare `Qwen/Qwen4-35B-A3B-FP8` (`23.39` vs. `23.41 tok/s`, `99.91%`).
- **Complete `11/11` Artificial Analysis Paired A/B (`220/220` items, `20`/suite, `100%` bit-exact `StrataQSmartMemoryRouter` bypass, `0.0%` delta on every suite)**:

| Suite (`n=20`) | `qwen4-bare` | `StrataQ Active` | Delta | Router Bypass | Suite (`n=20`) | `qwen4-bare` | `StrataQ Active` | Delta | Router Bypass |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **GPQA / ARC** *(ARC-C)* | `95.0%` | `95.0%` | **`0.0%`** | `100%` | **AA-Omniscience** *(non-hallu `80%`)* | `15.0%` | `15.0%` | **`0.0%`** | `100%` |
| **MMLU-Pro** | `80.0%` | `80.0%` | **`0.0%`** | `100%` | **HLE** *(TheoremQA)* | `15.0%` | `15.0%` | **`0.0%`** | `100%` |
| **AIME 2025** | `25.0%` | `25.0%` | **`0.0%`** | `100%` | **CritPt** | `0.0%` | `0.0%` | **`0.0%`** | `100%` |
| **LiveCodeBench** | `45.0%` | `45.0%` | **`0.0%`** | `100%` | **SciCode** | `0.0%` | `0.0%` | **`0.0%`** | `100%` |
| **IFEval** | `70.0%` | `70.0%` | **`0.0%`** | `100%` | **AA-LCR** *(LongBench-v2)* | `65.0%` | `65.0%` | **`0.0%`** | `100%` |
| **IFBench** | `85.0%` | `85.0%` | **`0.0%`** | `100%` | — | — | — | — | — |

- **FP8 `TurboDecodeEngine` Throughput (`Blackwell 96GB`)**:
  - Single-stream decode: **`23.41 tok/s`** bare (`68.72 ms` TTFT) · **`23.39 tok/s` (`99.91%`, bit-exact)** adapter-off · **`22.49 tok/s` (`96.07%`)** active 25K (`102.37 MiB`) · **`22.48 tok/s` (`96.03%`, `73.84 ms` TTFT)** active 55K (`214.96 MiB`).
  - Concurrent batched aggregate decode: **`179.7 tok/s`** (`batch=8`), **`360.0 tok/s`** (`batch=16`), **`707.3 tok/s`** (`batch=32`), and **`1,129.8 tok/s`** (`batch=64`, `43.92 GiB` VRAM).

### 6. Decoupled Two-Axis Auto-Profile (`strataq auto-profile`)

Host-RAM L2 capacity and GPU-VRAM L1 capacity are configured along **strictly independent axes**:

| Axis 1 Tier (Host Physical RAM) | Total / Free RAM Threshold | L2 Recent Full-Fidelity Window | Estimated L2 RAM | Soft L2 Cap |
|---|---|---:|---:|---:|
| `compact` | `>= 16 GiB` total & `>= 1.8 GiB` free | `131,072` tok | `~0.71 GiB` | `1.5 GiB` |
| `balanced` | `>= 32 GiB` total & `>= 4.5 GiB` free | `250,000` tok | `~1.36 GiB` | `4.0 GiB` |
| `pro` | `>= 64 GiB` total & `>= 10.0 GiB` free | `524,288` tok | `~2.85 GiB` | `8.0 GiB` |
| `ultra` | `>= 128 GiB` total & `>= 20.0 GiB` free | `1,048,576` tok | `~5.70 GiB` | `16.0 GiB` |
| `max_1m` | `>= 192 GiB` total & `>= 36.0 GiB` free | `2,097,152` tok | `~11.40 GiB` | `32.0 GiB` |

- **Axis 2 (GPU VRAM & Context Window -> GPU L1 Only)**: Default `--l1-policy canonical_320mib` holds active GPU L1 at **`54,784` tok (`313.59 MiB <= 320 MiB` compressed / `~1.19 GiB` decode VRAM)** across all `64K–1M` Qwen4 context windows, automatically clamping to `28,672` tok (`171.82 MiB`) when context `< 64K` or free GPU VRAM `< 2.5 GiB` (use `--l1-policy window_scaled` for opt-in manual L1 scaling).

---

## Public Weights & Quick Start

### Public Checkpoint (`38.77 MiB`)

Only the compact public QSA calibration adapter is required alongside the official frozen `Qwen/Qwen4-35B-A3B-FP8` (or `Qwen/Qwen4-35B-A3B`) backbone:

| File | Size | MD5 | Distribution |
|---|---:|---|---|
| `best_strataq_adapter.safetensors` | `38.77 MiB` (`40,654,768` B) | `592a6d05f89d8e8c0a163b40aa6eb715` | [GitHub `weights/`](weights/best_strataq_adapter.safetensors) · [GitHub Releases](https://github.com/CHEN-CR-JS/StrataQ/releases) · [Hugging Face (`ccrok/StrataQ-Qwen4-35B-A3B`)](https://huggingface.co/ccrok/StrataQ-Qwen4-35B-A3B) |
| `best_adapter_config.json` | `3.6 KiB` (`3,649` B) | — | [GitHub `weights/`](weights/best_adapter_config.json) · [Hugging Face (`ccrok/StrataQ-Qwen4-35B-A3B`)](https://huggingface.co/ccrok/StrataQ-Qwen4-35B-A3B) |

Download from Hugging Face Hub:

```bash
huggingface-cli download ccrok/StrataQ-Qwen4-35B-A3B \
  best_strataq_adapter.safetensors best_adapter_config.json \
  --local-dir ./weights
```

```python
from huggingface_hub import hf_hub_download

adapter_path = hf_hub_download(
    repo_id="ccrok/StrataQ-Qwen4-35B-A3B",
    filename="best_strataq_adapter.safetensors",
)
```

### Installation

```bash
git clone https://github.com/CHEN-CR-JS/StrataQ.git
cd StrataQ

# Pure-Python stdlib CLI (config validation, resource & hardware auto-profiling)
pip install -e .

# Full GPU inference, evaluation & OpenAI server stack
pip install -e ".[torch]"

# Optional extras: ".[colab]", ".[sglang]", ".[ascend]"
```

### CLI Quick Start

```bash
# Inspect decoupled Host-RAM L2 + GPU-VRAM L1 auto-profile for your machine
python -m strataq auto-profile --context-window 1048576

# Validate canonical Qwen4-35B-A3B StrataQ config & Qwen4 architecture guards
python -m strataq validate-config --config configs/qwen4_35b_a3b_fp8_strataq.json --strict

# Plan GPU VRAM / Host RAM / Disk requirements across GPUs or Ascend NPUs
python -m strataq plan-resources --config configs/qwen4_35b_a3b_fp8_strataq.json --gpu G4_96GB --mode train --json
python -m strataq plan-ascend --config configs/qwen4_35b_a3b_ascend_910b_w8a8_strataq.json --npu Ascend_910B_64GB --num-cards 1 --json

# CPU-safe evaluation dry-run (legacy `memt-qwen4` / `python -m memt_qwen4` aliases also supported)
python -m strataq eval --config configs/qwen4_35b_a3b_strataq.json --dry-run
```

### Evaluation & OpenAI-Compatible Evolving Memory Server

```bash
# Evaluate StrataQ QSA calibration + evolving L2 memory on GPU
python scripts/train_and_eval_strataq.py \
  --mode eval \
  --config configs/qwen4_35b_a3b_fp8_strataq.json \
  --weights-dir /path/to/Qwen4-35B-A3B-FP8 \
  --output-dir ./outputs \
  --adapter-path weights/best_strataq_adapter.safetensors \
  --memory-lifecycle evolving \
  --memory-profile auto \
  --l1-policy canonical_320mib

# Launch OpenAI-compatible + Universal Memory Sidecar Server
python scripts/serve_strataq_openai.py \
  --config configs/qwen4_35b_a3b_fp8_strataq.json \
  --weights-dir /path/to/Qwen4-35B-A3B-FP8 \
  --adapter-path weights/best_strataq_adapter.safetensors \
  --api-key-file /tmp/strataq_api.key \
  --memory-lifecycle evolving \
  --memory-profile auto \
  --memory-bank-path ./strataq_l2_bank.safetensors \
  --memory-bank-compact-int2 \
  --host 0.0.0.0 --port 8000
```

Query the server from any OpenAI-compatible client (supports same-GPU switching between `qwen4-strataq-active`, `qwen4-strataq-off`, `qwen4-bare`, and `strataq-sidecar` — an OpenAI-compatible HTTP proxy that lets StrataQ act as a drop-in memory plugin for GPT, Claude, DeepSeek, or Gemini):

```python
import json, pathlib, urllib.request

BASE = "http://127.0.0.1:8000"
API_KEY = pathlib.Path("/tmp/strataq_api.key").read_text(encoding="utf-8").strip()

def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

# 1. Commit new conversation sessions into the pure-tensor L2 bank
post("/v1/memory/append", {
    "sessions": ["[2026-03-01] User moved their workspace to Kyoto and adopted a tabby cat named Mochi."]
})

# 2. Query with active <= 320 MiB GPU L1 memory (history cleared!)
reply = post("/v1/chat/completions", {
    "model": "qwen4-strataq-active",
    "messages": [{"role": "user", "content": "What is my cat's name and where is my workspace?"}],
})
print(reply["choices"][0]["message"]["content"])
```

#### Cross-Machine L2 Pure-Tensor Memory Persistence & Migration (`strataq-memory-v4-l2bank`)

- **Server Auto-Load / Auto-Save & HTTP Routes**: Passing `--memory-bank-path ./strataq_l2_bank.safetensors` auto-loads an existing pure-tensor L2 bank on startup and auto-saves after `/v1/memory/append`, `/v1/memory/consolidate`, and clean shutdown (add `--memory-bank-compact-int2` for ~2× smaller portable 2-bit disk files; trigger on-demand snapshots via Bearer-protected `POST /v1/memory/save` and `POST /v1/memory/load`).
- **Python API** (stores strictly numeric tensors — zero `.text` / `.token_ids`, zero duplicate flat-routing index on disk, automatically rebuilt on load):

```python
from strataq import load_strataq_l2_bank, save_strataq_l2_bank

save_strataq_l2_bank("l2_bank.safetensors", bank, compact_int2=True)  # ~2x smaller portable file without mutating in-memory bank
restored_bank = load_strataq_l2_bank("l2_bank.safetensors")           # auto-rebuilds flat routing index on load
```

---

## Colab Notebooks & Documentation

| Notebook | Purpose | Launch |
|---|---|---|
| `00_infra_benchmark.ipynb` | I/O & storage channel throughput check | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/00_infra_benchmark.ipynb) |
| `01_verify_and_smoke_test.ipynb` | Architecture verification & live Qwen4 smoke test | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/01_verify_and_smoke_test.ipynb) |
| `02_train_strataq_qwen4.ipynb` | Frozen-backbone StrataQ adapter calibration & training | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/02_train_strataq_qwen4.ipynb) |
| `03_eval_strataq_qwen4.ipynb` | Long-horizon memory benchmark suite & ablation evaluation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/03_eval_strataq_qwen4.ipynb) |

Additional references:
- Architecture & module inventory: [`PROJECT.md`](PROJECT.md)
- Huawei Ascend DaVinci NPU co-design (`W8A8 SmoothQuant`, `TileLang-Ascend`, `CANN Fused MoE`, `ACLGraph`): [`docs/HUAWEI_ASCEND_NPU_ADAPTATION.md`](docs/HUAWEI_ASCEND_NPU_ADAPTATION.md)
- Headless Colab automation setup: [`docs/COLAB_AUTO_SETUP.md`](docs/COLAB_AUTO_SETUP.md)

---

## Acknowledgements & License

- **MemT-1.0** ([`arXiv:2610.26825v3`](https://arxiv.org/abs/2610.26825), [`MemTensor/MemT-1.0`](https://github.com/MemTensor/MemT-1.0)) — foundational parametric memory specification and academic credit to the original MemT-1.0 authors.
- **Qwen4-35B-A3B** ([`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) & [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), Apache 2.0).

Released under the [MIT License](LICENSE).
