#!/usr/bin/env bash
set -euo pipefail

# setup_env.sh: build the env the Dyn-HaMR backend runs in: Python 3.11, torch 2.0.1 + CUDA 11.8 (upstream's
# 1.13 wheels have no Ampere/Hopper kernels for its extensions; nothing here is compiled), the pinned requirements,
# pytorch-lightning without its dependencies (as upstream's HaMeR does), and the two small git packages upstream
# imports (human_body_prior, configer). The camera comes from the ViPE stage (backends/envs/vipe), so upstream's
# DROID-SLAM extension is not built. Re-running reuses the env.
#
# Needs `uv` (https://docs.astral.sh/uv/) and network access; about 6 GB on disk. No GPU or nvcc is needed.
#
# Usage:
#   bash backends/envs/dynhamr/setup_env.sh [--env-dir <path>] [--dry-run]
#
# Arguments:
#   --env-dir <path>   where the env lives (default: data/envs/dynhamr in this repo, where run_job.sh looks for it)
#   --dry-run          print every command instead of running it
#   -h, --help         print this help

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SOURCE="${REPO}/third_party/Dyn-HaMR"
ENV_DIR="${REPO}/data/envs/dynhamr"
UV_CACHE="${REPO}/data/cache/uv-dynhamr"
PYTHON_VERSION="3.11"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu118"
TORCH_PACKAGES=("torch==2.0.1+cu118" "torchvision==0.15.2+cu118")
GIT_PACKAGES=(
  "human_body_prior @ git+https://github.com/nghorbani/human_body_prior.git@6b883ec"
  "configer @ git+https://github.com/nghorbani/configer.git@8cd1e3e"
)
REQUIREMENTS="${SCRIPT_DIR}/requirements.txt"
DRY_RUN=false

usage() {
  awk '/^set -euo pipefail/ { in_header = 1; next }
    in_header && /^#/ { sub(/^# ?/, ""); print; printed = 1; next }
    in_header && printed { exit }' "${BASH_SOURCE[0]}"
}

run() {
  if [[ "${DRY_RUN}" == true ]]; then echo "+ $*"; else "$@"; fi
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --env-dir) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; ENV_DIR="$2"; shift 2 ;;
      --dry-run) DRY_RUN=true; shift ;;
      -h | --help) usage; exit 0 ;;
      *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
  done
  [[ -f "${SOURCE}/dyn-hamr/run_opt.py" && -f "${SOURCE}/third-party/hamer/run.py" ]] ||
    { echo "error: no Dyn-HaMR checkout at ${SOURCE}: git submodule update --init third_party/Dyn-HaMR && git -C third_party/Dyn-HaMR submodule update --init third-party/hamer" >&2; exit 2; }
  command -v uv >/dev/null || { echo "error: uv is not on PATH; install it from https://docs.astral.sh/uv/" >&2; exit 3; }
}

main() {
  parse_args "$@"
  export UV_CACHE_DIR="${UV_CACHE}" PYTHONNOUSERSITE=1
  local python="${ENV_DIR}/bin/python"
  if [[ -x "${python}" ]]; then
    echo "==> Reusing the env at ${ENV_DIR}"
  else
    echo "==> Creating the env at ${ENV_DIR}..."
    run uv venv --python "${PYTHON_VERSION}" "${ENV_DIR}"
  fi
  echo "==> Installing torch from ${TORCH_INDEX_URL}..."
  run uv pip install --python "${python}" --index-url "${TORCH_INDEX_URL}" "${TORCH_PACKAGES[@]}"
  echo "==> Installing ${REQUIREMENTS}..."
  run uv pip install --python "${python}" "setuptools<70" wheel  # pytorch-lightning 2.2 still imports pkg_resources
  run uv pip install --python "${python}" -r "${REQUIREMENTS}"
  run uv pip install --python "${python}" --no-deps "pytorch-lightning==2.2.4" "${GIT_PACKAGES[@]}"
  if [[ "${DRY_RUN}" == true ]]; then
    echo "+ uv pip freeze --python ${python} > ${ENV_DIR}/requirements-installed.txt"
  else
    uv pip freeze --python "${python}" >"${ENV_DIR}/requirements-installed.txt"
  fi
  echo "==> Dyn-HaMR environment: ${ENV_DIR}"
}

main "$@"
