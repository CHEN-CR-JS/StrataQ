#!/usr/bin/env bash
# Turnkey Huawei Ascend DaVinci NPU (910B / 910C / 950 / 310P) Bootstrap & StrataQ OpenAI/Sidecar Launcher.
# Clean-room MIT implementation for StrataQ (CHEN-CR-JS/StrataQ), crediting MemT-1.0 (arXiv:2610.26825v3, MemTensor/MemT-1.0).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

NPU_SKU="${ASCEND_SKU:-Ascend_910B_64GB}"
CONFIG_PATH="${STRATAQ_CONFIG:-${MEMT_CONFIG:-${REPO_ROOT}/configs/qwen4_35b_a3b_ascend_910b_w8a8_strataq.json}}"
WEIGHTS_DIR="${QWEN4_WEIGHTS_DIR:-/data/weights/Qwen4-35B-A3B-FP8}"
ADAPTER_PATH="${STRATAQ_ADAPTER_PATH:-${MEMT_ADAPTER_PATH:-}}"
OVER_REFUSAL_PATCH="${STRATAQ_OVER_REFUSAL_PATCH:-${MEMT_OVER_REFUSAL_PATCH:-}}"
FACTUAL_LORA_PATCH="${STRATAQ_FACTUAL_LORA_PATCH:-${MEMT_FACTUAL_LORA_PATCH:-}}"
API_KEY_FILE="${STRATAQ_API_KEY_FILE:-${MEMT_API_KEY_FILE:-/tmp/strataq_ascend_bearer.key}}"
HOST="${STRATAQ_HOST:-${MEMT_HOST:-127.0.0.1}}"
PORT="${STRATAQ_PORT:-${MEMT_PORT:-8000}}"

# 1. Source Huawei CANN toolkit environment if installed in canonical path
if [[ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]]; then
  # shellcheck disable=SC1091
  source "/usr/local/Ascend/ascend-toolkit/set_env.sh"
fi

# 2. Apply production CANN 8.0+ / torch_npu / HCCL runtime optimizations
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.85}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export ACL_OP_INIT_MODE="${ACL_OP_INIT_MODE:-1}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export COMBINED_ENABLE="${COMBINED_ENABLE:-1}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"

echo "[ascend_bootstrap] Validating Huawei Ascend DaVinci Cube alignment & HBM/DDR deployment plan..."
python3 -m strataq validate-config --config "${CONFIG_PATH}" --strict
python3 -m strataq plan-ascend --config "${CONFIG_PATH}" --npu "${NPU_SKU}" --num-cards 1 --json

if [[ "${DRY_RUN_ONLY:-0}" == "1" ]]; then
  echo "[ascend_bootstrap] DRY_RUN_ONLY=1 complete."
  exit 0
fi

if command -v npu-smi >/dev/null 2>&1; then
  npu-smi info
fi

echo "[ascend_bootstrap] Launching Qwen4-35B-A3B + StrataQ Ascend NPU OpenAI & Sidecar Server on ${HOST}:${PORT}..."
exec python3 "${REPO_ROOT}/scripts/serve_strataq_openai.py" \
  --config "${CONFIG_PATH}" \
  --weights-dir "${WEIGHTS_DIR}" \
  --adapter-path "${ADAPTER_PATH}" \
  --over-refusal-patch "${OVER_REFUSAL_PATCH}" \
  --factual-lora-patch "${FACTUAL_LORA_PATCH}" \
  --device "npu:0" \
  --ascend-sku "${NPU_SKU}" \
  --ascend-w8a8 "auto" \
  --host "${HOST}" \
  --port "${PORT}" \
  --api-key-file "${API_KEY_FILE}"
