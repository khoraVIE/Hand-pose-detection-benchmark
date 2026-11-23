#!/usr/bin/env bash
set -euo pipefail

# setup_env.sh: build the env the HaWoR backend runs in: Python 3.10, torch 2.0.1 + CUDA 11.8, the pinned
# requirements, torch-scatter from the PyG wheels, then two CUDA extensions compiled here: pytorch3d (the hand
# mask renderer) and HaWoR's masked DROID-SLAM (lietorch + droid_backends, from third_party/HaWoR). Re-running
# reuses the env and the extensions that are already installed.
#
# Needs `uv` (https://docs.astral.sh/uv/), a CUDA toolkit with nvcc (CUDA_HOME, default /usr/local/cuda),
# a C++ compiler and network access; about 6 GB on disk and 30-40 minutes, most of it compiling. No GPU is needed
# to build. The extensions are compiled for sm 8.0 (A100) with PTX, which newer GPUs (H100) compile at first load.
#
# Usage:
#   bash backends/envs/hawor/setup_env.sh [--env-dir <path>] [--step <name>] [--dry-run]
#   bash backends/envs/hawor/setup_env.sh --help
#
# Arguments:
#   --env-dir <path>   where the env lives (default: data/envs/hawor in this repo, where run_job.sh looks for it)
#   --step <name>      run one step only: env, torch, requirements, pytorch3d, droid (default: all, in order)
#   --dry-run          print every command instead of running it
#   -h, --help         print this help
#
# Example:
#   bash backends/envs/hawor/setup_env.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SOURCE="${REPO}/third_party/HaWoR"
ENV_DIR="${REPO}/data/envs/hawor"
UV_CACHE="${REPO}/data/cache/uv-hawor"
BUILD_DIR="${REPO}/data/cache/uv-hawor/build"
PYTHON_VERSION="3.10"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu118"
TORCH_PACKAGES=("torch==2.0.1+cu118" "torchvision==0.15.2+cu118")
SCATTER_INDEX_URL="https://data.pyg.org/whl/torch-2.0.0+cu118.html"
PYTORCH3D="git+https://github.com/facebookresearch/pytorch3d.git@V0.7.8"
REQUIREMENTS="${SCRIPT_DIR}/requirements.txt"
# The CUDA targets of the two extensions: A100 binaries plus PTX that newer drivers compile themselves.
CUDA_ARCHS="8.0+PTX"
DROID_GENCODE="-gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_80,code=compute_80"
STEP="all"
DRY_RUN=false

usage() {
  awk '/^set -euo pipefail/ { in_header = 1; next }
    in_header && /^#/ { sub(/^# ?/, ""); print; printed = 1; next }
    in_header && printed { exit }' "${BASH_SOURCE[0]}"
}

die_usage() {
  echo "error: $*" >&2
  usage >&2
  exit 2
}

# Run a command, or only print it with --dry-run.
run() {
  if [[ "${DRY_RUN}" == true ]]; then
    echo "+ $*"
  else
    "$@"
  fi
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --env-dir)
        [[ $# -ge 2 ]] || die_usage "--env-dir needs a path"
        ENV_DIR="$2"
        shift 2
        ;;
      --step)
        [[ $# -ge 2 ]] || die_usage "--step needs a name"
        STEP="$2"
        shift 2
        ;;
      --dry-run)
        DRY_RUN=true
        shift
        ;;
      -h | --help)
        usage
        exit 0
        ;;
      *) die_usage "unknown argument: $1" ;;
    esac
  done
  case "${STEP}" in
    all | env | torch | requirements | pytorch3d | droid) ;;
    *) die_usage "unknown step: ${STEP}" ;;
  esac
  [[ -f "${SOURCE}/thirdparty/DROID-SLAM/setup.py" ]] ||
    die_usage "no HaWoR checkout at ${SOURCE}: git submodule update --init --recursive third_party/HaWoR"
}

# The compilers and caches the extension builds use. Nothing lands in the home folder.
prepare() {
  export UV_CACHE_DIR="${UV_CACHE}"
  export PYTHONNOUSERSITE=1
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export TORCH_CUDA_ARCH_LIST="${CUDA_ARCHS}"
  export FORCE_CUDA=1
  export MAX_JOBS="${MAX_JOBS:-8}"
  PYTHON="${ENV_DIR}/bin/python"
  command -v uv >/dev/null || {
    echo "error: uv is not on PATH; install it from https://docs.astral.sh/uv/" >&2
    exit 3
  }
  if [[ "${STEP}" == all || "${STEP}" == pytorch3d || "${STEP}" == droid ]]; then
    command -v "${CUDA_HOME}/bin/nvcc" >/dev/null || {
      echo "error: no nvcc at ${CUDA_HOME}/bin; set CUDA_HOME to a CUDA 11.x toolkit" >&2
      exit 3
    }
  fi
}

# A fresh venv only when none exists, so a re-run upgrades the packages in place.
step_env() {
  if [[ -x "${PYTHON}" ]]; then
    echo "==> Reusing the env at ${ENV_DIR}"
    return
  fi
  echo "==> Creating the env at ${ENV_DIR}..."
  run uv venv --python "${PYTHON_VERSION}" "${ENV_DIR}"
}

# torch first, from the CUDA 11.8 wheel index; everything else resolves against it.
step_torch() {
  echo "==> Installing torch from ${TORCH_INDEX_URL}..."
  run uv pip install --python "${PYTHON}" --index-url "${TORCH_INDEX_URL}" "${TORCH_PACKAGES[@]}"
}

# The pinned requirements, torch-scatter from the PyG wheels and pytorch-lightning without its dependencies (as
# upstream's README installs it: its pins would replace torch). The build tools are for the extensions below.
step_requirements() {
  echo "==> Installing ${REQUIREMENTS}..."
  run uv pip install --python "${PYTHON}" "setuptools==69.5.1" wheel ninja
  # mmcv 1.3.9's build needs the env's own setuptools (pkg_resources), not an isolated one.
  run uv pip install --python "${PYTHON}" --no-build-isolation "mmcv==1.3.9"
  run uv pip install --python "${PYTHON}" -r "${REQUIREMENTS}"
  run uv pip install --python "${PYTHON}" --find-links "${SCATTER_INDEX_URL}" "torch-scatter==2.1.2"
  run uv pip install --python "${PYTHON}" --no-deps "pytorch-lightning==2.2.4"
}

# pytorch3d has no wheel for torch 2.0.1 + CUDA 11.8 on Python 3.10: built from its V0.7.8 tag (about 20 min).
step_pytorch3d() {
  if "${PYTHON}" -c "import pytorch3d" 2>/dev/null; then
    echo "==> pytorch3d already installed"
    return
  fi
  echo "==> Building pytorch3d from ${PYTORCH3D}..."
  run uv pip install --python "${PYTHON}" --no-build-isolation "${PYTORCH3D}"
}

# HaWoR's masked DROID-SLAM: two CUDA extensions (lietorch_backends, droid_backends) built from a copy of the
# pinned source, so the submodule stays clean. Upstream's setup.py hard-codes binaries for sm 6.0 to 8.6 and no
# PTX; the copy gets the targets in DROID_GENCODE instead (same code, fewer and newer targets).
step_droid() {
  if "${PYTHON}" -c "import droid_backends, lietorch_backends" 2>/dev/null; then
    echo "==> DROID-SLAM already installed"
    return
  fi
  local build="${BUILD_DIR}/DROID-SLAM"
  echo "==> Building masked DROID-SLAM in ${build}..."
  run rm -rf "${build}"
  run mkdir -p "${BUILD_DIR}"
  run cp -r "${SOURCE}/thirdparty/DROID-SLAM" "${build}"
  if [[ "${DRY_RUN}" == true ]]; then
    echo "+ (replace the -gencode lines of ${build}/setup.py with: ${DROID_GENCODE})"
  else
    "${PYTHON}" - "${build}/setup.py" "${DROID_GENCODE}" <<'EOF'
import re, sys
path, gencode = sys.argv[1], sys.argv[2].split()
text = open(path).read()
block = re.compile(r"(\s*)'-gencode=arch=compute_60,code=sm_60',(?:\s*'-gencode=[^']*',)*")
indent = block.search(text).group(1)
text = block.sub(indent + ("," + indent).join(repr(g) for g in gencode) + ",", text)
open(path, "w").write(text)
EOF
  fi
  if [[ "${DRY_RUN}" == true ]]; then
    echo "+ (cd ${build} && ${PYTHON} setup.py install)"
  else
    (cd "${build}" && "${PYTHON}" setup.py install)
  fi
}

# The installed versions, kept in the env, show what a run used.
record_versions() {
  local freeze_file="${ENV_DIR}/requirements-installed.txt"
  echo "==> Recording installed versions in ${freeze_file}..."
  if [[ "${DRY_RUN}" == true ]]; then
    echo "+ uv pip freeze --python ${PYTHON} > ${freeze_file}"
  else
    uv pip freeze --python "${PYTHON}" >"${freeze_file}"
  fi
}

main() {
  parse_args "$@"
  prepare
  local step
  for step in env torch requirements pytorch3d droid; do
    if [[ "${STEP}" == all || "${STEP}" == "${step}" ]]; then
      "step_${step}"
    fi
  done
  record_versions
  echo "==> HaWoR environment: ${ENV_DIR}"
}

main "$@"
