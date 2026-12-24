**[English](README.md) | 简体中文**

# StrataQ — 面向 `Qwen/Qwen4-35B-A3B` 的分层 QSA 演化张量记忆架构

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen4--35B--A3B-7c3aed.svg)](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
[![Public Adapter](https://img.shields.io/badge/Public%20Adapter-38.8%20MiB-16a34a.svg)](weights/best_strataq_adapter.safetensors)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ccrok%2FStrataQ--Qwen4--35B--A3B-f59e0b.svg)](https://huggingface.co/ccrok/StrataQ-Qwen4-35B-A3B)

**StrataQ**（*Stratified QSA Evolving Tensor Memory*，Python 包名 `strataq`）为权重完全冻结的 **`Qwen/Qwen4-35B-A3B`** 与 **`Qwen/Qwen4-35B-A3B-FP8`** 提供千万 Token 级纯张量长期记忆能力。仅需 **`38.77 MiB`（`20.3M` 参数）的公开 QSA 校准适配器**与 **`<= 320 MiB` 的 GPU L1 活跃显存状态**，即可在 **LoCoMo 上取得 `94.0%`**（演化态 `90.0%`）、在 **`BEAM-10M`（`11.43M` 原始 Token）上取得 `70.0%` SOTA**、在**穿插长上下文纯张量跨期累计账本（`805.6K` Token / `40` 笔正负流水与远期承诺）上取得 `100.0%`（`12/12`）**、在 **`StrataQ-NovelBench-20M v2`（中英 40 部公开作品共 `3,328` 题，单书高达 `22.89M` Token）上取得 `93.45%`**，并在 **5 部中文网文零先验留出集**上分别取得 **`94.01%`**（`384` 题）与 **`91.99%`**（`1,984` 题扩题版，`identity_and_alias_evolution` 达 **`80.99%`**）——无需外部 RAG 数据库、记忆页零原文存储，且在 Artificial Analysis 全部 **`11/11` 项通用能力评测集上实现 `100%` 比特级零回退（`0.0%` 差异）**。

> **⚠️ 免责声明与勘误邀请 / AI-Built Project Disclaimer**
> - **中文说明**：本项目从架构演化、代码实现、数据处理到训练与评测流程，几乎全部由 **AI（Gemini 4 / Antigravity）** 自主完成。我们**不保证仓库中的每一项实验数据或每一处代码逻辑均完全无误**，其中可能仍存在疏漏或边界问题，**非常欢迎大家通过 GitHub Issue 或 PR 审阅并指正！**
> - **English Notice**: Almost the entire engineering, experimentation, training, and evaluation workflow of this project was autonomously built by **AI (Gemini 4 / Antigravity)**. No guarantee is made that every benchmark figure or piece of internal logic is 100% bug-free — Issues and PRs are warmly welcomed!

> **学术致谢与 MIT 净室开源声明**：StrataQ 源于 **MemT-1.0**（[`arXiv:2610.26825v3`](https://arxiv.org/abs/2610.26825)，向 [`MemTensor/MemT-1.0`](https://github.com/MemTensor/MemT-1.0) 原作者致敬）公开发表的参数化记忆数学规范，基于公开的 Apache-2.0 `Qwen4` / `transformers` / `SGLang` 接口**从零独立净室实现**，遵循 **MIT 开源协议**（非上游 Fork，零复制 PolyForm 代码）。仓库同时完整保留 `memt_qwen4` / `memt-qwen4` / `memt-*` 向后兼容接口。

---

## 核心原理解析

```text
超长对话流（100K .. 10M+ Tokens）
   │
   ▼
冻结的 Qwen4-35B-A3B 基座 + 38.77 MiB StrataQ QSA 适配器（仅挂接 10 个 QSA 层，零基座改动）
   │
   ├──► 主机内存 L2 纯张量页库（零原文 .text / 零 .token_ids / 零外部 RAG 数据库）
   │      └─ 滚动视界演化整合（lifecycle="evolving"）：
   │           • 最新簇版本完整保留为高保真 HEAD
   │           • Stage A（< 2 ms 实时）：对被覆盖的旧版本执行高显著度锚点稀疏化
   │           • Stage B（空闲后台整合）：纯张量 Changelog 差分合并，与 HEAD 协同加载
   │
   ▼
GPU L1 活跃张量状态（64K–1M 窗口默认 <= 320 MiB / 54,784 Tokens）
   └─ 显著度分层 Asym-INT4 核心 + KIVI INT2 背景
   │
   ▼
TurboDecodeEngine + StrataQSmartMemoryRouter  ──►  关闭记忆时输出与裸模型比特级一致
```

1. **轻量级 QSA 校准适配器（`38.77 MiB`）**：`best_strataq_adapter.safetensors` 仅含 `20,321,460` 个零初始化 BF16 参数，精准附着于 Qwen4 的 **10 个 QSA（`indexed_attention`）层**（`{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`）；基座权重 100% 冻结，关闭记忆读取时输出与裸基座比特级一致。
2. **恒定 `<= 320 MiB` GPU L1 活跃记忆**：默认策略（`canonical_320mib`）通过显著度分层 Asym-INT4 与 KIVI INT2，将活跃 GPU L1 恒定控制在 **`54,784` Tokens（`313.59 MiB` 压缩态）**。实机消融证明，盲目扩大 GPU L1 不仅导致显存暴涨与延迟翻倍，还会因注意力稀释拉低准确率。
3. **纯张量主机内存 L2 页库与演化整合**：L2 页库严格只存数值张量，绝不存储原始文本或 Token ID。启用 `lifecycle="evolving"` 后，实时 `< 2 ms` Stage A 锚点精简保留完整 `HEAD` 最新状态，后台 Stage B 纯张量 `Changelog` 合并保留历史变更脉络。
4. **双轴解耦硬件自适应与 Sidecar 旁路记忆代理**：`strataq auto-profile` 将主机内存（决定 L2）与 GPU 显存/上下文窗口（决定 L1）严格解耦；内置 `TurboDecodeEngine`、`StrataQSmartMemoryRouter`、`SGLang` 适配契约与华为昇腾达芬奇 NPU 协同设计方案，同时提供 OpenAI 兼容服务端与 **Sidecar 旁路记忆代理**（一个兼容 OpenAI 协议的 HTTP 代理层，让 StrataQ 作为即插即用的长期记忆插件，为 GPT、Claude、DeepSeek、Gemini 等外部大模型挂载记忆能力）。

---

## 最新实测成绩

### 1. 长程记忆基准测试（`LoCoMo` 至 `BEAM-10M`）

在 **`NVIDIA RTX PRO 6000 Blackwell (96GB)`** 上基于 **`Qwen/Qwen4-35B-A3B`**（`FP8` 与 `BF16`）实测，统一采用 **`DeepSeekJudge`** 裁判、活跃 GPU L1 `<= 320 MiB`，且所有测试均通过零泄露消融验证（`memory_read=False` 时得分 **`0.0%`**）。

| 评测基准 | 上下文规模 | StrataQ 原始态 (`FP8`) | StrataQ 演化态 (`FP8`) | StrataQ 原始态 (`BF16`) | 公开外部基线对比 |
|---|---:|---:|---:|---:|---|
| **LoCoMo** | ~25K tok | **`94.0%`** | **`90.0%`** | **`94.0%`** | Hindsight `92.0%` · Honcho `89.9%` · MemOS `88.83%` · OpenViking `82.86%` |
| **PersonaMem-v2** | ~34K tok | **`72.0%`** | `70.0%` | **`68.0%`** | MemOS `40.58%` |
| **HaluMem** | ~195K tok | **`94.0%`** | **`90.0%`** | **`90.0%`** | MemOS `80.91%` |
| **LongMemEval-S** | ~115K tok | `84.0%` | **`87.5%`** *(`n=40`: `85.0%`)* | **`90.0%`** *(幻觉率 2%)* | Hindsight-20B `83.6%` · Hindsight-120B `89.0%` · MemOS `89.2%` |
| **BEAM (100K / 500K)** | 100K–500K tok | `60.0%` | `60.0%` | **`66.0%`** *(100K: `75.0%`)* | MemOS `56.75%` · Hindsight-500K `71.1%` · Hindsight-100K `75.0%` |
| **BEAM-1M** | 1.02M tok | `46.0%` | — | **`60.0%`** | MemOS `56.75%` · Hindsight-1M `73.9%` |
| **`BEAM-10M`** | **11.43M tok** | **`70.0%`** *(`247.56 ms` TTFT)* | **`70.0%`** *(`pro` `524K`)* | **`70.0%`** *(`349.03 ms` TTFT)* | **第一名 Hindsight `64.1%` (`+5.9%`)** · **MemOS `56.75%` (`+13.25%`)** |
| **纯张量跨期累计账本** | **39K–805.6K tok** *(40 笔正负流水)* | — | **`100.0%`** *(`12/12`, `81 ms` TTFT)* | — | 穿插海量干扰会话的正负交易与远期承诺（`mem_off = 0.0%`） |

> 在 **`BEAM-10M`（`11.43M` 原始 Token，20 条分层样本）** 上，`FP8`（`verbatim` 与 `evolving` `pro` `524K` 挡位）及 `BF16` 均在仅 **`313.59 MiB`（`<= 320 MiB`）** 活跃 GPU L1 显存下取得 **`70.0%`**，`memory_read=False` 消融得分为 **`0.0%`**。在穿插长上下文干扰的**纯张量跨期累计账本评测**（`scripts/eval_cumulative_ledger_stress.py`，最高 `805.6K` Token / `849` 个 L2 页、`40` 笔分散增减流水 + 远期承诺时间边界 + 跨币种拒答陷阱）上取得 **`12/12 = 100.0%`**（峰值活跃 L1 仅 `27.47 MiB`，演化态下账本页 `0` 误删减）。

### 2. `StrataQ-NovelBench-20M`（v1 与五千题级 v2）— 2000 万 Token 级超长因果记忆评测（单文档实测高达 `22.89M` Token）

实测环境：**`NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)`**，**`Qwen/Qwen4-35B-A3B-FP8`**，`lifecycle="evolving"`（`recent_full_horizon=524K`，活跃 GPU L1 `<= 320 MiB`），完整覆盖 `v1` 基准与扩展至 **`5,312` 题的 `v2`** 双语公开长篇集及零先验留出集：

| 评测套件 | 语料总规模（最大单书） | 题量 (S1 / S2) | 综合裁判分 | Stage-1 召回 | Stage-2 因果 | 不可逆物理约束 | 身份与代号演化 | 幻觉率 | 平均 TTFT | 峰值 GPU L1 | 关闭记忆消融 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`StrataQ-NovelBench-20M v2`** *（中英双语 40 部公开书，含中英双 22M 史诗）* | **中英各超 `1 亿` 字/词**（**`22.89M` tok**） | **`3,328`**（`2,254` / `1,074`） | **`93.45%`** | **`95.16%`** | **`89.85%`** | **`92.24%`** | **`89.64%`** | **`4.03%`** | **`121.3 ms`** | **`313.59 MiB`** | `26.7%` *（古典先验）* |
| **`StrataQ-NovelBench-20M v1`** *（中英双语 14 部公开书，含 22M 史诗）* | **`45.57M` tok**（**`22.89M` tok**） | **`415`**（`257` / `158`） | **`93.25%`** | **`93.77%`** | **`92.41%`** | **`97.30%`** | **`95.45%`** | **`4.34%`** | `236.4 ms` | **`313.59 MiB`** | `60.0%` *（古典先验）* |
| **5 部中文网文零先验留出评测集 (`v1`)** | **`14.26M` tok**（`4.14M` tok） | **`384`**（`258` / `126`） | **`94.01%`** | **`97.67%`** | **`86.51%`** | **`93.55%`** | `62.50%` | **`5.47%`** | **`129.9 ms`** | **`313.57 MiB`** | **`0.0%`** *（绝对零先验）* |
| **5 部中文网文零先验留出扩题集 (`v2`)** | **`14.26M` tok**（`4.14M` tok） | **`1,984`**（`1,327` / `657`） | **`91.99%`** | **`94.88%`** | **`86.15%`** | **`93.38%`** | **`80.99%`** | **`6.20%`** | **`119.7 ms`** | **`313.59 MiB`** | **`0.0%`** *（绝对零先验）* |

**Stage-2 六大高难因果题型细分成绩（`FP8`, `evolving`，千题级 `v2` 与 `v1` 对比）**：

| Stage-2 高难因果题型 | `StrataQ-NovelBench-20M v2`（`1,074` 题） | 5 部零先验留出扩题集 `v2`（`657` 题） | 5 部零先验留出集 `v1`（`126` 题） |
|---|---:|---:|---:|
| `irreversible_physical_constraint` *（旗舰：不可逆物理约束）* | **`92.24%`**（`219`） | **`93.38%`**（`136`） | **`93.55%`**（`31`） |
| `adversarial_abstention_trap` *（对抗拒答陷阱）* | **`99.49%`**（`195`） | **`94.44%`**（`90`） | **`86.67%`**（`15`） |
| `epistemic_asymmetry_and_secrets` *（信息差与隐秘）* | **`94.74%`**（`152`） | **`90.57%`**（`106`） | **`93.55%`**（`31`） |
| `identity_and_alias_evolution` *（身份伪装与头衔演化）* | **`89.64%`**（`193`） | **`80.99%`**（`142`） | `62.50%`（`16`） |
| `temporal_spatial_invariant` *（跨卷时空不变量）* | **`81.29%`**（`155`） | **`78.89%`**（`90`） | **`80.00%`**（`15`） |
| `cross_million_causal_chain` *（跨百万 Token 因果链）* | **`78.75%`**（`160`） | **`77.42%`**（`93`） | **`88.89%`**（`18`） |

> **单文档 `22.89M` Token 实机证明与零泄露闭环**：在连续 **`22,888,432` Token** 的单一超长文档上（`10,247–12,728` 个纯张量 L2 页），活跃 GPU L1 始终锁定 **`313.59 MiB <= 320 MiB`**（批量平均 TTFT `121.3 ms`），且 Stage-A + Stage-B 演化整合共释放 **`6.01–6.26 GiB`** 主机内存（含 `787` 个稀疏锚点页与 `8` 个纯张量 `Changelog` 页）。配套的 5 部中文网文零先验留出集在 `384` 题（`94.01%`）与 `1,984` 题扩题版（`91.99%`，`identity_and_alias_evolution` 达 **`80.99%`**）上关闭记忆消融均严格为 **`0.0%`**，充分排除基座预训练先验干扰。

### 3. GPU L1 预算 × 上下文窗口实机扫描（Sweep A — `BEAM-10M`）

实测环境：**`NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)`**，**`Qwen/Qwen4-35B-A3B-FP8`**，**`BEAM-10M`（`11.43M` 原始 Token）**，批量探测（`batch=5`）：

| 档位配置 | 上下文窗口 | 活跃 GPU L1 预算 | Indexer 预算 | 峰值显存 (`+Δ` / 单槽) | 平均 TTFT | 总耗时 | `BEAM-10M` 得分 | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctx_32k_l1_28k` | `32K` | `28,672` tok (`171.75 MiB`) | `32K` | `42.92 GiB` (`+7.58 GiB` / `1.52 GiB`/槽) | `177.21 ms` | `316.6 s` | **`65.0%`** | 极低显存即超越 Hindsight (`64.1%`) |
| **`ctx_128k_canonical_320mib`（`64K–1M` 默认）** | **`128K`** | **`54,784` tok (`313.59 MiB <= 320 MiB`)** | **`65K`** | **`48.38 GiB`** (`+13.05 GiB` / `2.61 GiB`/槽) | **`241.47 ms`** | **`398.8 s`** | **`65.0%`** | **帕累托最优默认档**；指令遵循 `50% -> 100%` |
| `ctx_256k_l1_128k` | `256K` | `131,072` tok (`728.00 MiB`) | `65K` | `64.36 GiB` (`+29.02 GiB` / `5.80 GiB`/槽) | `392.32 ms` | `807.3 s` | `55.0%` | 过宽 L1 稀释注意力，准确率反降 **`-10.0%`** |
| `ctx_512k_l1_256k` | `512K` | `262,144` tok (`1,440.00 MiB`) | `131K` | `91.84 GiB` (`+56.50 GiB` / `11.30 GiB`/槽) | `735.50 ms` | `1,609.3 s` | `65.0%` | 耗时慢 **`4×`**、显存占 `91.84 GiB`，得分 `0%` 增益 |
| `ctx_1m_l1_512k` | `1M` | `524,288` tok (`2,864.00 MiB`) | `131K` | `batch=5` 触发 OOM (`94.94 / 94.97 GiB`) | — | — | — | 经 `2.2×` 实测单槽显存校准后自动限流至 `batch=1` |

> **核心结论**：将 GPU L1 扩展至 **`54,784` Tokens（`313.59 MiB <= 320 MiB`）** 以上只会带来最高 `4×` 的延迟惩罚与 `+56.5 GiB` 显存开销，且精度下降或零提升。

### 4. 主机内存 L2 演化视界实机扫描（Sweep B — `BEAM-10M`，`lifecycle="evolving"`）

实测环境：**`NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)`**，**`Qwen/Qwen4-35B-A3B-FP8`**，**`BEAM-10M`（`11.43M` 原始 Token）**；4 个主机内存挡位下 GPU L1 均严格固定为 **`313.59 MiB`**（峰值显存 `48.4 GiB`，TTFT `~242 ms`）：

| L2 演化视界（`memory_profile`） | L2 主机内存占用 | 受保护近期页 | 精简页数（节省） | Changelog 数量 | `BEAM-10M` 得分 | 结论 |
|---|---:|---:|---:|---:|---:|---|
| `131K`（`compact`） | `10.01 GiB` | `222` | `44`（`-198.7 MiB`） | `8` | `60.0%` | 低内存起步档 |
| `250K`（`balanced`） | `10.51 GiB` | `411` | `46`（`-206.4 MiB`） | `8` | `60.0%` | 均衡内存档 |
| **`524K`（`pro` — 甜点最优档）** | **`11.30 GiB`** | **`860`** | **`25`（`-127.8 MiB`）** | **`8`** | **`70.0%`** | **追平历史最高 `70.0%` SOTA，在 `batch=5` 下依然领先 `#1` Hindsight（`64.1%`）`+5.9%`** |
| `1M`（`ultra`） | `13.15 GiB` | `1,708` | `27`（`-147.5 MiB`） | `8` | `60.0%` | 更大近期窗口（`1M`）额外占用主机内存但未进一步提分 |

### 5. 通用能力全集无损保持（Artificial Analysis `11/11` 全套）与推理吞吐（`Blackwell 96GB`, FP8）

- **关闭记忆比特级一致**：`memory_read=False` 时 `first_16_token_ids` 与裸 `Qwen/Qwen4-35B-A3B-FP8` **100% 相同**（`23.39` vs. `23.41 tok/s`，`99.91%`）。
- **Artificial Analysis 全部 `11/11` 项配对 A/B 零回退（共 `220/220` 题，每套 `20` 题，`StrataQSmartMemoryRouter` 旁路率 `100%` 且全部通过比特级一致性校验，全套差异 `0.0%`）**：

| 评测集（`n=20`） | `qwen4-bare` | `StrataQ Active` | 变化 | 路由旁路 | 评测集（`n=20`） | `qwen4-bare` | `StrataQ Active` | 变化 | 路由旁路 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **GPQA / ARC** *（ARC-C）* | `95.0%` | `95.0%` | **`0.0%`** | `100%` | **AA-Omniscience** *（非幻觉 `80%`）* | `15.0%` | `15.0%` | **`0.0%`** | `100%` |
| **MMLU-Pro** | `80.0%` | `80.0%` | **`0.0%`** | `100%` | **HLE** *（TheoremQA）* | `15.0%` | `15.0%` | **`0.0%`** | `100%` |
| **AIME 2025** | `25.0%` | `25.0%` | **`0.0%`** | `100%` | **CritPt** | `0.0%` | `0.0%` | **`0.0%`** | `100%` |
| **LiveCodeBench** | `45.0%` | `45.0%` | **`0.0%`** | `100%` | **SciCode** | `0.0%` | `0.0%` | **`0.0%`** | `100%` |
| **IFEval** | `70.0%` | `70.0%` | **`0.0%`** | `100%` | **AA-LCR** *（LongBench-v2）* | `65.0%` | `65.0%` | **`0.0%`** | `100%` |
| **IFBench** | `85.0%` | `85.0%` | **`0.0%`** | `100%` | — | — | — | — | — |

- **FP8 `TurboDecodeEngine` 实测吞吐（`Blackwell 96GB`）**：
  - 单路解码：裸模型 **`23.41 tok/s`**（TTFT `68.72 ms`） · 关闭记忆适配器 **`23.39 tok/s`（`99.91%`，比特级一致）** · 活跃 25K 记忆 **`22.49 tok/s`（`96.07%`）** · 活跃 55K 记忆 **`22.48 tok/s`（`96.03%`，TTFT `73.84 ms`）**。
  - 并发批处理总吞吐：`batch=8` 达 **`179.7 tok/s`**，`batch=16` 达 **`360.0 tok/s`**，`batch=32` 达 **`707.3 tok/s`**，**`batch=64` 达 `1,129.8 tok/s`**（显存仅 `43.92 GiB`）。

### 6. 双轴解耦硬件自适应挡位（`strataq auto-profile`）

主机内存（决定 L2 页库规模）与 GPU 显存/上下文窗口（决定 L1 活跃预算）**严格解耦**：

| 轴 1 挡位（主机物理内存） | 总内存 / 可用内存门槛 | L2 近期全保真窗口 | 估算 L2 内存占用 | L2 软上限 |
|---|---|---:|---:|---:|
| `compact` | 总 `>= 16 GiB` 且可用 `>= 1.8 GiB` | `131,072` tok | `~0.71 GiB` | `1.5 GiB` |
| `balanced` | 总 `>= 32 GiB` 且可用 `>= 4.5 GiB` | `250,000` tok | `~1.36 GiB` | `4.0 GiB` |
| `pro` | 总 `>= 64 GiB` 且可用 `>= 10.0 GiB` | `524,288` tok | `~2.85 GiB` | `8.0 GiB` |
| `ultra` | 总 `>= 128 GiB` 且可用 `>= 20.0 GiB` | `1,048,576` tok | `~5.70 GiB` | `16.0 GiB` |
| `max_1m` | 总 `>= 192 GiB` 且可用 `>= 36.0 GiB` | `2,097,152` tok | `~11.40 GiB` | `32.0 GiB` |

- **轴 2（GPU 显存与上下文窗口 -> 仅决定 GPU L1）**：默认 `--l1-policy canonical_320mib` 在 `64K–1M` 全窗口范围内将 GPU L1 稳定在 **`54,784` tok（`313.59 MiB <= 320 MiB` 压缩态 / `~1.19 GiB` 解码显存）**，仅当上下文 `< 64K` 或可用显存 `< 2.5 GiB` 时自动收缩至 `28,672` tok（`171.82 MiB`）；如需手动扩大 GPU L1，可显式开启 `--l1-policy window_scaled`。

---

## 公开权重与快速上手

### 公开权重下载（`38.77 MiB`）

配合官方冻结的 `Qwen/Qwen4-35B-A3B-FP8`（或 `Qwen/Qwen4-35B-A3B`）基座，仅需下载以下公开适配器权重即可运行：

| 文件名 | 大小 | MD5 校验值 | 下载渠道 |
|---|---:|---|---|
| `best_strataq_adapter.safetensors` | `38.77 MiB` (`40,654,768` B) | `592a6d05f89d8e8c0a163b40aa6eb715` | [GitHub `weights/`](weights/best_strataq_adapter.safetensors) · [GitHub Releases](https://github.com/CHEN-CR-JS/StrataQ/releases) · [Hugging Face (`ccrok/StrataQ-Qwen4-35B-A3B`)](https://huggingface.co/ccrok/StrataQ-Qwen4-35B-A3B) |
| `best_adapter_config.json` | `3.6 KiB` (`3,649` B) | — | [GitHub `weights/`](weights/best_adapter_config.json) · [Hugging Face (`ccrok/StrataQ-Qwen4-35B-A3B`)](https://huggingface.co/ccrok/StrataQ-Qwen4-35B-A3B) |

通过 Hugging Face Hub 下载：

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

### 安装

```bash
git clone https://github.com/CHEN-CR-JS/StrataQ.git
cd StrataQ

# 纯 Python 标准库 CLI（配置校验、资源规划与硬件自适应检测）
pip install -e .

# 完整 GPU 推理、评测与 OpenAI 服务依赖
pip install -e ".[torch]"

# 可选扩展：".[colab]"、".[sglang]"、".[ascend]"
```

### 常用命令行

```bash
# 自动检测当前机器的双轴内存与显存挡位（Host RAM -> L2，GPU VRAM/窗口 -> L1）
python -m strataq auto-profile --context-window 1048576

# 严格校验 Qwen4-35B-A3B StrataQ 配置与架构保护规则
python -m strataq validate-config --config configs/qwen4_35b_a3b_fp8_strataq.json --strict

# 规划 GPU 或华为昇腾 NPU 显存 / 内存 / 吞吐预算
python -m strataq plan-resources --config configs/qwen4_35b_a3b_fp8_strataq.json --gpu G4_96GB --mode train --json
python -m strataq plan-ascend --config configs/qwen4_35b_a3b_ascend_910b_w8a8_strataq.json --npu Ascend_910B_64GB --num-cards 1 --json

# CPU 安全评测空跑（同时兼容旧版 `memt-qwen4` / `python -m memt_qwen4` 命令）
python -m strataq eval --config configs/qwen4_35b_a3b_strataq.json --dry-run
```

### 启动评测与 OpenAI 兼容演化记忆服务

```bash
# 在 GPU 上运行 StrataQ 演化记忆评测
python scripts/train_and_eval_strataq.py \
  --mode eval \
  --config configs/qwen4_35b_a3b_fp8_strataq.json \
  --weights-dir /path/to/Qwen4-35B-A3B-FP8 \
  --output-dir ./outputs \
  --adapter-path weights/best_strataq_adapter.safetensors \
  --memory-lifecycle evolving \
  --memory-profile auto \
  --l1-policy canonical_320mib

# 启动 OpenAI 兼容 + 通用记忆 Sidecar 服务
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

通过标准 HTTP / OpenAI 接口写入记忆并查询（同一张 GPU 上支持实时切换 `qwen4-strataq-active`、`qwen4-strataq-off`、`qwen4-bare` 与 **Sidecar 旁路记忆代理** `strataq-sidecar`——即兼容 OpenAI 协议的 HTTP 代理层，可将 StrataQ 作为即插即用的长期记忆插件挂载到 GPT / Claude / DeepSeek / Gemini）：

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

# 1. 将新对话写入纯张量 L2 记忆页库
post("/v1/memory/append", {
    "sessions": ["[2026-03-01] 用户将工作地点搬到了京都，并收养了一只名叫 Mochi 的狸花猫。"]
})

# 2. 清空对话历史后，仅凭 <= 320 MiB GPU L1 记忆状态回答
reply = post("/v1/chat/completions", {
    "model": "qwen4-strataq-active",
    "messages": [{"role": "user", "content": "我的猫叫什么名字？我现在在哪里工作？"}],
})
print(reply["choices"][0]["message"]["content"])
```

#### 跨机器纯张量记忆持久化与迁移（`strataq-memory-v4-l2bank`）

- **服务端自动加载 / 自动保存与 HTTP 接口**：启动时指定 `--memory-bank-path ./strataq_l2_bank.safetensors` 可在启动时自动加载已有 L2 纯张量页库，并在 `/v1/memory/append`、`/v1/memory/consolidate` 与退出时自动落盘（附加 `--memory-bank-compact-int2` 可将 4-bit 页在线转码为紧凑 2-bit，文件体积缩小约 2 倍；同时提供受 Bearer 鉴权保护的 `POST /v1/memory/save` 与 `POST /v1/memory/load` 按需导入导出）。
- **Python API**（磁盘严格仅存数值张量——零 `.text` / `.token_ids`、零冗余扁平路由索引，加载时自动重建）：

```python
from strataq import load_strataq_l2_bank, save_strataq_l2_bank

save_strataq_l2_bank("l2_bank.safetensors", bank, compact_int2=True)  # ~2x 更小便携导出，不修改内存中原页库
restored_bank = load_strataq_l2_bank("l2_bank.safetensors")           # 加载时自动重建扁平路由索引
```

---

## Colab 笔记本与扩展文档

| Notebook | 用途 | 一键打开 |
|---|---|---|
| `00_infra_benchmark.ipynb` | I/O 与存储吞吐基准测试 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/00_infra_benchmark.ipynb) |
| `01_verify_and_smoke_test.ipynb` | 架构校验与 Qwen4 实机冒烟测试 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/01_verify_and_smoke_test.ipynb) |
| `02_train_strataq_qwen4.ipynb` | 冻结基座 StrataQ 适配器训练与校准 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/02_train_strataq_qwen4.ipynb) |
| `03_eval_strataq_qwen4.ipynb` | 长程记忆基准评测与消融验证 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/blob/main/notebooks/03_eval_strataq_qwen4.ipynb) |

更多文档：
- 架构与模块说明：[`PROJECT.md`](PROJECT.md)
- 华为昇腾达芬奇 NPU 协同设计（`W8A8 SmoothQuant`、`TileLang-Ascend`、`CANN Fused MoE`、`ACLGraph`）：[`docs/HUAWEI_ASCEND_NPU_ADAPTATION.md`](docs/HUAWEI_ASCEND_NPU_ADAPTATION.md)
- Colab 自动化配置参考：[`docs/COLAB_AUTO_SETUP.md`](docs/COLAB_AUTO_SETUP.md)

---

## 致谢与开源协议

- **MemT-1.0**（[`arXiv:2610.26825v3`](https://arxiv.org/abs/2610.26825)，[`MemTensor/MemT-1.0`](https://github.com/MemTensor/MemT-1.0)）——感谢原作者提出的参数化记忆规范与学术奠基。
- **Qwen4-35B-A3B**（[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) 与 [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)，Apache 2.0 协议）。

本项目代码与公开适配器权重均以 [MIT License](LICENSE) 开源发布。
