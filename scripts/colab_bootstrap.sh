#!/usr/bin/env bash
# Fast, quota-aware Google Colab bootstrapper for StrataQ (Qwen/Qwen4-35B-A3B).
# Clean-room MIT implementation crediting MemT-1.0 (arXiv:2610.26825v3, MemTensor/MemT-1.0).
#
# Enforces the Method 2A Local Machine Zero-Bloat Hard Constraint: refuses to install
# heavy PyTorch/CUDA/transformers stacks on a local PC unless --dry-run or --allow-non-colab
# (or STRATAQ_ALLOW_NON_COLAB=1 / MEMT_ALLOW_NON_COLAB=1) is explicitly passed.

set -euo pipefail

REPO_URL="${STRATAQ_REPO_URL:-${MEMT_REPO_URL:-https://github.com/CHEN-CR-JS/StrataQ.git}}"
REPO_BRANCH="${STRATAQ_REPO_BRANCH:-${MEMT_REPO_BRANCH:-main}}"
REPO_DIR="${STRATAQ_REPO_DIR:-${MEMT_REPO_DIR:-/content/StrataQ}}"
DRIVE_DIR="${STRATAQ_DRIVE_DIR:-${MEMT_DRIVE_DIR:-/content/drive/MyDrive/StrataQ}}"
VENV_DIR="${STRATAQ_VENV_DIR:-${MEMT_VENV_DIR:-/content/.venv-strataq}}"
PYTHON_VERSION="${STRATAQ_PYTHON_VERSION:-${MEMT_PYTHON_VERSION:-3.12}}"
INSTALL_EXTRA="${STRATAQ_INSTALL_EXTRA:-${MEMT_INSTALL_EXTRA:-colab}}"
USE_SYSTEM_TORCH="${STRATAQ_USE_SYSTEM_TORCH:-${MEMT_USE_SYSTEM_TORCH:-1}}"
DRY_RUN="${STRATAQ_DRY_RUN:-${MEMT_DRY_RUN:-0}}"
ALLOW_NON_COLAB="${STRATAQ_ALLOW_NON_COLAB:-${MEMT_ALLOW_NON_COLAB:-0}}"
SIMULATE_NON_COLAB="${STRATAQ_SIMULATE_NON_COLAB:-${MEMT_SIMULATE_NON_COLAB:-0}}"

DRIVE_SUBDIRS=(
  "weights"
  "checkpoints"
  "datasets"
  "hf_cache"
  "wheels"
  "logs"
  "eval_reports"
  "snapshots"
  "benchmarks"
  "workspace_mirror"
)

usage() {
  cat <<'EOF'
Usage: colab_bootstrap.sh [OPTIONS]

Bootstrap a Google Colab runtime for StrataQ (Qwen/Qwen4-35B-A3B, clean-room MIT lineage
from MemT-1.0 arXiv:2610.26825v3) using uv, Google Drive cached wheelhouse, zero-duplicate
HF_HOME=/content/hf_cache, HF_XET_HIGH_PERFORMANCE=1, and transformers>=5.27.1.

Options:
  --help                  Show this help message and exit 0.
  --dry-run               Print planned commands without modifying disk or installing packages.
  --allow-non-colab       Explicit override to allow execution outside Google Colab.
  --python <version>      Python version for isolated uv venv (default: 3.12; ignored when reusing Colab system torch).
  --extra <extra>         Package extra to install: colab | torch | dev | none (default: colab).
  --system-torch          Reuse Colab preinstalled Python + CUDA torch via --system-site-packages (default).
  --isolated-venv         Force a clean isolated uv venv without --system-site-packages (installs PyTorch from PyPI).
  --repo-dir <dir>        Target repo directory (default: /content/StrataQ).
  --drive-dir <dir>       Mounted Drive project dir (default: /content/drive/MyDrive/StrataQ).
  --venv-dir <dir>        Target uv venv path (default: /content/.venv-strataq).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --allow-non-colab)
      ALLOW_NON_COLAB=1
      shift
      ;;
    --python)
      [[ $# -ge 2 ]] || { echo "ERROR: --python requires a value" >&2; exit 2; }
      PYTHON_VERSION="$2"
      shift 2
      ;;
    --extra)
      [[ $# -ge 2 ]] || { echo "ERROR: --extra requires a value" >&2; exit 2; }
      INSTALL_EXTRA="$2"
      shift 2
      ;;
    --system-torch)
      USE_SYSTEM_TORCH=1
      shift
      ;;
    --isolated-venv)
      USE_SYSTEM_TORCH=0
      shift
      ;;
    --repo-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --repo-dir requires a value" >&2; exit 2; }
      REPO_DIR="$2"
      shift 2
      ;;
    --drive-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --drive-dir requires a value" >&2; exit 2; }
      DRIVE_DIR="$2"
      shift 2
      ;;
    --venv-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --venv-dir requires a value" >&2; exit 2; }
      VENV_DIR="$2"
      shift 2
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "${INSTALL_EXTRA}" != "none" ]]; then
  if [[ -z "${INSTALL_EXTRA}" || "${INSTALL_EXTRA}" == ,* || "${INSTALL_EXTRA}" == *, || "${INSTALL_EXTRA}" == *,,* ]]; then
    echo "ERROR: --extra must be 'none' or a comma-separated list of: colab, torch, dev (got '${INSTALL_EXTRA}')" >&2
    exit 2
  fi
  IFS=',' read -r -a _EXTRA_ITEMS <<< "${INSTALL_EXTRA}"
  for _extra_item in "${_EXTRA_ITEMS[@]}"; do
    case "${_extra_item}" in
      colab|torch|dev) ;;
      *)
        echo "ERROR: --extra item '${_extra_item}' invalid; allowed: colab, torch, dev, or none (got '${INSTALL_EXTRA}')" >&2
        exit 2
        ;;
    esac
  done
fi

is_colab_runtime() {
  if [[ "${SIMULATE_NON_COLAB}" == "1" ]]; then
    return 1
  fi
  if [[ ! -d "/content" ]]; then
    return 1
  fi
  if [[ -n "${COLAB_RELEASE_TAG:-}" || -n "${COLAB_GPU:-}" ]]; then
    return 0
  fi
  if command -v python3 >/dev/null 2>&1 && python3 -c "import google.colab" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

has_system_torch() {
  command -v python3 >/dev/null 2>&1 && python3 -c "import torch" >/dev/null 2>&1
}

run_step() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] %s\n' "$*"
  else
    printf '[bootstrap] + %s\n' "$*"
    "$@"
  fi
}

# Method 2A Local Machine Zero-Bloat Hard Constraint guard
if ! is_colab_runtime && [[ "${ALLOW_NON_COLAB}" != "1" && "${DRY_RUN}" != "1" ]]; then
  cat >&2 <<'EOF'
ERROR (Method 2A Local Machine Zero-Bloat Guard):
  Refusing to install heavy PyTorch/CUDA/transformers stacks or create /content caches
  outside a Google Colab runtime!

  Per StrataQ Method 2A policy, your local PC must ONLY keep the lightweight
  git clone and google-colab-cli. All heavy packages, HF caches, datasets, and Qwen4
  weights belong strictly inside Google Colab (/content) and 30 TB Google Drive.

  To inspect planned steps safely without installing anything, pass --dry-run.
  To intentionally override on a dedicated cloud GPU VM, pass --allow-non-colab.
EOF
  exit 2
fi

echo "[bootstrap] === 1. VM & Disk Probe ==="
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] uname -a && python3 --version && df -h /content && free -h && nvidia-smi"
else
  uname -a || true
  python3 --version || true
  free -h || true
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
  else
    echo "[bootstrap] GPU: none detected (CPU runtime)"
  fi
  PROBE_DIR="/content"
  [[ -d "${PROBE_DIR}" ]] || PROBE_DIR="."
  df -h "${PROBE_DIR}" || true
  AVAIL_KB="$(df -Pk "${PROBE_DIR}" | awk 'NR==2 {print $4}')"
  AVAIL_GB="$(( AVAIL_KB / 1024 / 1024 ))"
  echo "[bootstrap] Available ephemeral disk on ${PROBE_DIR}: ${AVAIL_GB} GiB"
  if (( AVAIL_GB < 25 )); then
    echo "ERROR: Less than 25 GiB free on ${PROBE_DIR} (${AVAIL_GB} GiB); aborting." >&2
    exit 1
  elif (( AVAIL_GB < 110 )); then
    echo "[bootstrap] WARNING: ${AVAIL_GB} GiB free (<110 GiB); prefer Qwen/Qwen4-35B-A3B-FP8 or INT4 staging."
  fi
fi

echo "[bootstrap] === 2. Clone / Update Repository (shallow --depth 1) ==="
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] git clone --depth 1 --branch ${REPO_BRANCH} ${REPO_URL} ${REPO_DIR}"
elif [[ -d "${REPO_DIR}/.git" ]]; then
  run_step git -C "${REPO_DIR}" fetch --depth 1 origin "${REPO_BRANCH}"
  run_step git -C "${REPO_DIR}" checkout -f FETCH_HEAD
else
  run_step git clone --depth 1 --branch "${REPO_BRANCH}" "${REPO_URL}" "${REPO_DIR}"
fi

echo "[bootstrap] === 3. Ensure Canonical 10-Subdir Google Drive Layout ==="
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] mkdir -p ${DRIVE_DIR}/{weights,checkpoints,datasets,hf_cache,wheels,logs,eval_reports,snapshots,benchmarks,workspace_mirror}"
elif [[ -d "$(dirname "${DRIVE_DIR}")" ]]; then
  mkdir -p "${DRIVE_DIR}"
  for sub in "${DRIVE_SUBDIRS[@]}"; do
    mkdir -p "${DRIVE_DIR}/${sub}"
  done
  echo "[bootstrap] Verified 10 subdirectories under ${DRIVE_DIR}"
else
  echo "[bootstrap] Google Drive not mounted at $(dirname "${DRIVE_DIR}"); skipping Drive mkdir."
fi

echo "[bootstrap] === 4. Configure Zero-Duplicate HF / Xet / uv Environment ==="
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME=/content/hf_cache
export HUGGINGFACE_HUB_CACHE=/content/hf_cache/hub
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export UV_CACHE_DIR=/content/.cache/uv
export UV_LINK_MODE=copy

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] export HF_XET_HIGH_PERFORMANCE=1 HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/content/hf_cache HUGGINGFACE_HUB_CACHE=/content/hf_cache/hub UV_CACHE_DIR=/content/.cache/uv UV_LINK_MODE=copy"
  echo "[dry-run] write /content/strataq_env.sh (and legacy /content/memt_env.sh)"
else
  mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${UV_CACHE_DIR}"
  cat > /content/strataq_env.sh <<'EOF'
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME=/content/hf_cache
export HUGGINGFACE_HUB_CACHE=/content/hf_cache/hub
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export UV_CACHE_DIR=/content/.cache/uv
export UV_LINK_MODE=copy
EOF
  cp -f /content/strataq_env.sh /content/memt_env.sh
fi

echo "[bootstrap] === 5. Install uv & Create Virtual Environment ==="
REUSE_SYSTEM_TORCH=0
if [[ "${USE_SYSTEM_TORCH}" == "1" ]]; then
  if [[ "${DRY_RUN}" == "1" ]] || has_system_torch; then
    REUSE_SYSTEM_TORCH=1
  fi
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] command -v uv || python3 -m pip install --quiet uv"
  if [[ "${REUSE_SYSTEM_TORCH}" == "1" ]]; then
    echo "[dry-run] uv venv --system-site-packages --python \$(command -v python3) ${VENV_DIR}  # preserves Colab CUDA torch"
  else
    echo "[dry-run] uv venv --python ${PYTHON_VERSION} ${VENV_DIR}"
  fi
else
  if ! command -v uv >/dev/null 2>&1; then
    run_step python3 -m pip install --quiet uv
  fi
  if [[ "${REUSE_SYSTEM_TORCH}" == "1" ]]; then
    echo "[bootstrap] Preserving preinstalled system Python + CUDA torch via --system-site-packages"
    run_step uv venv --clear --system-site-packages --python "$(command -v python3)" "${VENV_DIR}"
  else
    if ! uv venv --python "${PYTHON_VERSION}" "${VENV_DIR}"; then
      echo "[bootstrap] WARNING: Python ${PYTHON_VERSION} unavailable via uv; falling back to system python3"
      run_step uv venv --python "$(command -v python3)" "${VENV_DIR}"
    fi
  fi
fi

echo "[bootstrap] === 6. Install strataq (using Drive wheels/ cache if present, transformers>=5.27.1) ==="
WHEELHOUSE_DIR="${DRIVE_DIR}/wheels"
FIND_LINKS_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] check Drive wheelhouse: ${WHEELHOUSE_DIR} (*.whl -> --find-links)"
  FIND_LINKS_ARGS=(--find-links "${WHEELHOUSE_DIR}")
elif [[ -d "${WHEELHOUSE_DIR}" ]] && [[ -n "$(find "${WHEELHOUSE_DIR}" -maxdepth 1 -name '*.whl' -print -quit 2>/dev/null || true)" ]]; then
  echo "[bootstrap] Using cached Drive wheelhouse: ${WHEELHOUSE_DIR}"
  FIND_LINKS_ARGS=(--find-links "${WHEELHOUSE_DIR}")
fi

if [[ "${REUSE_SYSTEM_TORCH}" == "1" ]]; then
  # Fast Colab-native install: never re-download/overwrite preinstalled CUDA torch (~3.5 GB).
  run_step uv pip install --python "${VENV_DIR}/bin/python" --no-deps -e "${REPO_DIR}"
  NO_TORCH_DEPS=()
  TORCH_WRAPPER_DEPS=()
  if [[ "${INSTALL_EXTRA}" == *colab* || "${INSTALL_EXTRA}" == *torch* ]]; then
    NO_TORCH_DEPS+=("transformers>=5.27.1" "safetensors>=0.6" "tiktoken>=0.8")
    TORCH_WRAPPER_DEPS+=("accelerate>=1.0")
  fi
  if [[ "${INSTALL_EXTRA}" == *colab* ]]; then
    NO_TORCH_DEPS+=("huggingface_hub>=0.32" "hf-transfer>=0.1.9")
    TORCH_WRAPPER_DEPS+=("bitsandbytes>=0.45")
  fi
  if [[ "${INSTALL_EXTRA}" == *dev* ]]; then
    NO_TORCH_DEPS+=("pytest>=8.0" "ruff>=0.8" "mypy>=1.11")
  fi
  if (( ${#NO_TORCH_DEPS[@]} > 0 )); then
    run_step uv pip install --python "${VENV_DIR}/bin/python" ${FIND_LINKS_ARGS[@]+"${FIND_LINKS_ARGS[@]}"} "${NO_TORCH_DEPS[@]}"
  fi
  if (( ${#TORCH_WRAPPER_DEPS[@]} > 0 )); then
    # Install torch-dependent wrappers with --no-deps so uv's solver cannot pull a second torch wheel
    # into the --system-site-packages venv when Colab's preinstalled CUDA torch already satisfies them.
    run_step uv pip install --python "${VENV_DIR}/bin/python" ${FIND_LINKS_ARGS[@]+"${FIND_LINKS_ARGS[@]}"} --no-deps "${TORCH_WRAPPER_DEPS[@]}"
  fi
else
  if [[ "${INSTALL_EXTRA}" == "none" ]]; then
    INSTALL_SPEC="${REPO_DIR}"
  else
    INSTALL_SPEC="${REPO_DIR}[${INSTALL_EXTRA}]"
  fi
  run_step uv pip install --python "${VENV_DIR}/bin/python" ${FIND_LINKS_ARGS[@]+"${FIND_LINKS_ARGS[@]}"} -e "${INSTALL_SPEC}"
  if [[ "${INSTALL_EXTRA}" == *colab* || "${INSTALL_EXTRA}" == *torch* ]]; then
    run_step uv pip install --python "${VENV_DIR}/bin/python" ${FIND_LINKS_ARGS[@]+"${FIND_LINKS_ARGS[@]}"} "transformers>=5.27.1"
  fi
fi

echo "[bootstrap] === 7. Smoke Verification ==="
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] ${VENV_DIR}/bin/python -c 'import strataq; print(strataq.__version__)'"
else
  "${VENV_DIR}/bin/python" -c "
import strataq
print('strataq:', strataq.__version__)
for pkg in ('torch', 'transformers', 'huggingface_hub'):
    try:
        mod = __import__(pkg)
        print(f'{pkg}:', getattr(mod, '__version__', 'installed'))
    except Exception:
        print(f'{pkg}: not installed')
"
fi

echo "[bootstrap] Bootstrap completed successfully."
