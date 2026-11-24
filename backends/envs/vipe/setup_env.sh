#!/usr/bin/env bash
set -euo pipefail

# setup_env.sh: build the env the ViPE camera stage runs in: Python 3.12, torch 2.9.0 + CUDA 12.8 and the pinned
# upstream package (third_party/vipe) with its CUDA extension compiled here, for sm 8.0 (A100) and sm 9.0 (H100).
# The extension needs a CUDA 12.8 toolkit: a conda env with nvcc and the CUDA headers is created first
# (`conda`, from Anaconda or Miniforge, must be on PATH), the Python env is a uv venv. Re-running reuses both.
#
# Needs `uv`, `conda`, a C++ compiler and network access; about 12 GB on disk and 20-30 minutes, most of it
# compiling. No GPU is needed to build.
#
# Usage:
#   bash backends/envs/vipe/setup_env.sh [--env-dir <path>] [--cuda-dir <path>] [--step <name>] [--dry-run]
#
# Arguments:
#   --env-dir <path>    where the env lives (default: data/envs/vipe in this repo, where run_stage.sh looks for it)
#   --cuda-dir <path>   the conda env holding the CUDA 12.8 toolkit (default: data/envs/vipe-cuda)
#   --step <name>       run one step only: cuda, env, torch, vipe (default: all, in order)
#   --dry-run           print every command instead of running it
#   -h, --help          print this help

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SOURCE="${REPO}/third_party/vipe"
ENV_DIR="${REPO}/data/envs/vipe"
CUDA_DIR="${REPO}/data/envs/vipe-cuda"
UV_CACHE="${REPO}/data/cache/uv-vipe"
BUILD_DIR="${REPO}/data/cache/uv-vipe/build"
PYTHON_VERSION="3.12"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
TORCH_PACKAGES=("torch==2.9.0+cu128" "torchvision==0.24.0+cu128")
REQUIREMENTS="${SCRIPT_DIR}/requirements.txt"
CUDA_CHANNEL="nvidia/label/cuda-12.8.0"
CUDA_PACKAGES=(cuda-nvcc cuda-cudart-dev cuda-nvrtc-dev cuda-cccl libcusparse-dev libcublas-dev libcusolver-dev libcurand-dev eigen zlib)
CUDA_ARCHS="8.0;9.0"
STEP="all"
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
      --cuda-dir) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; CUDA_DIR="$2"; shift 2 ;;
      --step) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; STEP="$2"; shift 2 ;;
      --dry-run) DRY_RUN=true; shift ;;
      -h | --help) usage; exit 0 ;;
      *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
  done
  case "${STEP}" in all | cuda | env | torch | vipe) ;; *) echo "error: unknown step: ${STEP}" >&2; exit 2 ;; esac
  [[ -f "${SOURCE}/setup.py" ]] ||
    { echo "error: no ViPE checkout at ${SOURCE}: git submodule update --init third_party/vipe" >&2; exit 2; }
  command -v uv >/dev/null || { echo "error: uv is not on PATH; install it from https://docs.astral.sh/uv/" >&2; exit 3; }
}

# The CUDA 12.8 toolkit, in its own conda env (the machine's nvcc is usually another version).
step_cuda() {
  if [[ -x "${CUDA_DIR}/bin/nvcc" ]]; then
    echo "==> Reusing the CUDA toolkit at ${CUDA_DIR}"
    return
  fi
  command -v conda >/dev/null || { echo "error: conda is not on PATH (needed once, for the CUDA 12.8 toolkit)" >&2; exit 3; }
  echo "==> Creating the CUDA 12.8 toolkit env at ${CUDA_DIR}..."
  run env CONDA_PKGS_DIRS="${REPO}/data/cache/conda-pkgs" conda create -y -p "${CUDA_DIR}" --override-channels \
    -c "${CUDA_CHANNEL}" -c conda-forge "${CUDA_PACKAGES[@]}"
}

step_env() {
  if [[ -x "${PYTHON}" ]]; then
    echo "==> Reusing the env at ${ENV_DIR}"
    return
  fi
  echo "==> Creating the env at ${ENV_DIR} (uv's own Python ${PYTHON_VERSION}: the machine's may lack headers)..."
  run uv venv --managed-python --python "${PYTHON_VERSION}" "${ENV_DIR}"
}

step_torch() {
  echo "==> Installing torch from ${TORCH_INDEX_URL}..."
  run uv pip install --python "${PYTHON}" --index-url "${TORCH_INDEX_URL}" "${TORCH_PACKAGES[@]}"
  run uv pip install --python "${PYTHON}" setuptools wheel ninja
}

# ViPE's dependencies (requirements.txt: upstream's list without the withdrawn gtsam pre-release), then ViPE itself
# with its CUDA extension compiled from a copy of the pinned source, so the submodule stays clean; Eigen comes from
# the toolkit env.
step_vipe() {
  if "${PYTHON}" -c "import vipe_ext" 2>/dev/null; then
    echo "==> ViPE already installed"
    return
  fi
  local build="${BUILD_DIR}/vipe"
  echo "==> Building ViPE in ${build} for sm ${CUDA_ARCHS}..."
  run rm -rf "${build}"
  run mkdir -p "${BUILD_DIR}"
  run cp -r "${SOURCE}" "${build}"
  run uv pip install --python "${PYTHON}" -r "${REQUIREMENTS}"
  run env CUDA_HOME="${CUDA_DIR}" PATH="${CUDA_DIR}/bin:${PATH}" TORCH_CUDA_ARCH_LIST="${CUDA_ARCHS}" \
    MAX_JOBS="${MAX_JOBS:-8}" USE_SYSTEM_EIGEN=1 EIGEN_INCLUDE_DIR="${CUDA_DIR}/include/eigen3" \
    CPLUS_INCLUDE_PATH="${CUDA_DIR}/targets/x86_64-linux/include:${CUDA_DIR}/include/eigen3" \
    LIBRARY_PATH="${CUDA_DIR}/targets/x86_64-linux/lib:${CUDA_DIR}/lib" \
    uv pip install --python "${PYTHON}" --no-build-isolation --no-deps "${build}"
}

main() {
  parse_args "$@"
  export UV_CACHE_DIR="${UV_CACHE}" UV_PYTHON_INSTALL_DIR="${REPO}/data/cache/uv-python" PYTHONNOUSERSITE=1
  PYTHON="${ENV_DIR}/bin/python"
  local step
  for step in cuda env torch vipe; do
    if [[ "${STEP}" == all || "${STEP}" == "${step}" ]]; then
      "step_${step}"
    fi
  done
  if [[ "${DRY_RUN}" == true ]]; then
    echo "+ uv pip freeze --python ${PYTHON} > ${ENV_DIR}/requirements-installed.txt"
  else
    uv pip freeze --python "${PYTHON}" >"${ENV_DIR}/requirements-installed.txt"
  fi
  # The job checks this against its pin: the env runs the installed copy, not the checkout.
  run bash -c "git -C '${SOURCE}' rev-parse HEAD > '${ENV_DIR}/source-revision'"
  echo "==> ViPE environment: ${ENV_DIR}"
}

main "$@"
