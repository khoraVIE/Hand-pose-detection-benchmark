#!/usr/bin/env bash
set -euo pipefail

# setup_env.sh: build the env the ACE-Ego-Hand hand stage runs in: Python 3.10, torch 2.5.1 + CUDA 12.1 and the
# pinned requirements. Nothing is compiled. It also links VideoX-Fun (third_party/VideoX-Fun) into the ACE
# checkout as `third_party`, where upstream's code looks for it (the link is ignored by upstream's .gitignore).
#
# Needs `uv` (https://docs.astral.sh/uv/) and network access; about 9 GB on disk. No GPU or nvcc is needed.
#
# Usage:
#   bash backends/envs/ace/setup_env.sh [--env-dir <path>] [--dry-run]
#
# Arguments:
#   --env-dir <path>   where the env lives (default: data/envs/ace in this repo, where run_job.sh looks for it)
#   --dry-run          print every command instead of running it
#   -h, --help         print this help

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SOURCE="${REPO}/third_party/ACE-Ego-Hand"
VIDEOX="${REPO}/third_party/VideoX-Fun"
ENV_DIR="${REPO}/data/envs/ace"
UV_CACHE="${REPO}/data/cache/uv-ace"
PYTHON_VERSION="3.10"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu121"
TORCH_PACKAGES=("torch==2.5.1+cu121" "torchvision==0.20.1+cu121")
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
  [[ -f "${SOURCE}/infer_video.py" && -f "${VIDEOX}/videox_fun/models/__init__.py" ]] ||
    { echo "error: checkouts missing: git submodule update --init third_party/ACE-Ego-Hand third_party/VideoX-Fun" >&2; exit 2; }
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
  run uv pip install --python "${python}" -r "${REQUIREMENTS}"
  # Upstream imports VideoX-Fun from <its root>/third_party and reads its model config from there.
  if [[ ! -e "${SOURCE}/third_party" ]]; then
    echo "==> Linking ${SOURCE}/third_party -> ${VIDEOX}"
    run ln -s "../VideoX-Fun" "${SOURCE}/third_party"
  fi
  if [[ "${DRY_RUN}" == true ]]; then
    echo "+ uv pip freeze --python ${python} > ${ENV_DIR}/requirements-installed.txt"
  else
    uv pip freeze --python "${python}" >"${ENV_DIR}/requirements-installed.txt"
  fi
  echo "==> ACE-Ego-Hand environment: ${ENV_DIR}"
}

main "$@"
