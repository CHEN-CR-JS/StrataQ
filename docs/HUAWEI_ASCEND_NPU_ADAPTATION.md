# Huawei Ascend DaVinci NPU Co-Design for `Qwen4-35B-A3B + StrataQ`

Clean-room **MIT** Huawei Ascend NPU (`Ascend 910B`, `Ascend 910C`, `Ascend 950`, `Ascend 310P Duo`) adaptation for **StrataQ** (*Stratified QSA Evolving Tensor Memory*, package `strataq.ascend`; academic lineage from `MemT-1.0`, `arXiv:2610.26825v3`) inspired by DeepSeek's open-source Ascend stack (`DeepInfer`, `TileLang-Ascend`, `DeepEP-Ascend`, `EPLB`) and Huawei `CANN 8.0+` / `torch_npu` / `torchair`.

---

## 1. Hardware Co-Design Highlights (Why `Qwen4-35B-A3B + StrataQ` Maps Cleanly to DaVinci)

1. **Zero-Padding DaVinci Cube & 32-Byte UB DMA Alignment**:
   - Every inner tensor dimension of `Qwen4-35B-A3B + StrataQ` (`hidden_size=2048`, `qsa_head_dim=256`, `indexer_head_dim=128`, `gdn_head_dim=128`, `moe_intermediate_size=512`, `strataq.head_dim=256`, `strataq.gate_rank=256`) is an exact multiple of:
     - DaVinci BF16/FP16 Cube tile **`16 × 16`**,
     - DaVinci INT8 Cube tile **`16 × 32`** (`ACL_FORMAT_FRACTAL_NZ` `[K1, N1, N0=16, K0=32]` = 512 B contiguous MTE1 burst), and
     - DaVinci Unified Buffer (`UB`) **`32-byte`** DMA alignment (`0` padding elements wasted!).
2. **100% On-Chip UB-Resident 64 KiB Gated DeltaNet (`TileLang-Ascend`)**:
   - Each of Qwen4's 30 linear-attention layers holds `32` value heads of `[128, 128]` FP32 recurrent state.
   - One head's recurrent state is **`128 × 128 × 4 B = 64 KiB`**, fitting completely inside a single DaVinci AI Core's **`192–256 KiB` Unified Buffer (`UB`)** SRAM (`s_ub = T.alloc_ub((128, 128), "float32")` in `src/strataq/ascend/tilelang_kernels.py`), fusing L2 normalization, `exp(g)` decay, delta update, and query readout in **1 HBM read + 1 HBM write**!
3. **Single-Card `Ascend 910B 64GB` Deployment via `128×128 FP8 -> W8A8 SmoothQuant INT8`**:
   - `Ascend 910B` and `910C` lack native FP8 Cube multipliers, and raw BF16 core weights (`~65.3 GB`) exceed a single `64 GB` 910B card.
   - `src/strataq/ascend/w8a8_quant.py` transcodes `Qwen4-35B-A3B-FP8`'s `128×128` `float8_e4m3fn` blocks into SmoothQuant / per-channel symmetric `W8A8 INT8` (`~35.2 GB` HBM) + `FRACTAL_NZ`, leaving **`~28 GB` free HBM** on a single `910B 64GB` card for **StrataQ**'s `54,784`-token INT4 L1 cache + evolving L2 page bank while running at **`752 TOPS` INT8 (`2×` BF16 `376 TFLOPS`)** via `torch_npu.npu_dynamic_quant` + `torch_npu.npu_quant_matmul`.
4. **Zero-AICPU 40-Layer Fused 256-Expert MoE + `DeepEP-Ascend` / `EPLB`**:
   - Replaces upstream `Qwen4MoeTextExperts` `.nonzero()` / `torch.where()` (~680 host stalls/tok) with CANN's 5-op fused pipeline (`npu_moe_init_routing_v2` $\to$ `npu_grouped_matmul` $\to$ `npu_swiglu` $\to$ `npu_grouped_matmul` $\to$ `npu_moe_finalize_routing`), plus `plan_eplb_expert_placement` hot-expert replication and `HCCL_OP_EXPANSION_MODE=AIV` `all_to_all_single` overlap across dual-die `Ascend 910C` (`EP=2`).
5. **Zero-AICPU 10-Layer QSA `FIA` Attention (`npu_fused_infer_attention_score`)**:
   - Eliminates `Qwen4MoeTextQSAIndexer`'s `65,536` `-1` sentinel padding + `torch.searchsorted` AICPU fallback, replacing it with DaVinci Vector `topk` stride-4 gather + `torch_npu.npu_fused_infer_attention_score` (`BNSD` GQA `16:2`).
6. **Double-Buffered Secondary-Stream Host-DDR $\to$ HBM PLE Prefetching**:
   - Keeps Qwen4's `20.48B` Layer-1 `ple_embedding` + `ngram` table strictly in NUMA-pinned Host DDR (CPU-resident PLE policy) while prefetching `< 32 KB/tok` on a secondary NPU stream (`torch.npu.Stream`) right at `embed_tokens`, hiding 100% of PCIe/HCCS H2D latency behind Layer 0!
7. **`AscendACLGraphDecodeRunner` (`torch.npu.NPUGraph`)**:
   - Captures all 40 layers of `seq_len == 1` decode into static HBM buffers and replays in a single `graph.replay()` call.

---

## 2. Theoretical Roofline Performance Across Huawei Ascend SKUs

Run `python -m strataq plan-ascend --config configs/qwen4_35b_a3b_ascend_910b_w8a8_strataq.json --npu <SKU> --json`:

| Ascend SKU | HBM / Card | Effective Weight Format | Active StrataQ L1 | Est. HBM / Card | `c=1` (`ACLGraph`) | `batch=32` (`ACLGraph`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1× Ascend 910B (64 GB)`** | `64 GB` | `W8A8 SmoothQuant INT8` | `<= 313.6 MiB` (`54.8K` tok) | `40.25 GB` | **`60.9 tok/s`** | **`876.3 tok/s`** |
| **`1× Ascend 910C (128 GB Dual-Die)`** | `128 GB` | `Lossless BF16` (`TP=2, EP=2`) | `<= 313.6 MiB` (`54.8K` tok) | `73.79 GB` | **`65.9 tok/s`** | **`946.2 tok/s`** |
| **`1× Ascend 910C (128 GB Dual-Die)`** | `128 GB` | `W8A8 SmoothQuant INT8` (`TP=2, EP=2`) | `<= 313.6 MiB` (`54.8K` tok) | `42.07 GB` | **`71.2 tok/s`** | **`1,258.0 tok/s`** |
| **`1× Ascend 950 (144 GB)`** | `144 GB` | `Native FP8 (HiFloat8/E4M3)` (`TP=2, EP=2`) | `<= 313.6 MiB` (`54.8K` tok) | `42.07 GB` | **`72.7 tok/s`** | **`1,371.2 tok/s`** |
| **`2× Ascend 910B4 (2×32 GB)`** | `32 GB × 2` | `W8A8 SmoothQuant INT8` (`TP=2, EP=2`) | `<= 313.6 MiB` (`54.8K` tok) | `21.04 GB / card` | **`68.8 tok/s`** | **`1,105.9 tok/s`** |

---

## 3. Quick Start on an Ascend Server (CANN 8.0+)

```bash
# 1. Install StrataQ with Huawei Ascend extras
pip install -e ".[ascend]"

# 2. Verify DaVinci Cube alignment & HBM/DDR budget (runs even on pure CPU!)
python -m strataq plan-ascend \
  --config configs/qwen4_35b_a3b_ascend_910b_w8a8_strataq.json \
  --npu Ascend_910B_64GB \
  --num-cards 1 \
  --json

# 3. Launch OpenAI-compatible + Universal Memory Sidecar Server on npu:0
#    (supports both STRATAQ_* and legacy MEMT_* env vars!)
ASCEND_SKU=Ascend_910B_64GB \
QWEN4_WEIGHTS_DIR=/data/weights/Qwen4-35B-A3B-FP8 \
STRATAQ_ADAPTER_PATH=/data/checkpoints/best_strataq_adapter.safetensors \
bash scripts/ascend_bootstrap_and_serve.sh
```
