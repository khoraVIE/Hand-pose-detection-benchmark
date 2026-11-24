#!/usr/bin/env bash
set -euo pipefail

# setup_env.sh: build the env the LingBot-Map camera stage runs in: Python 3.11, torch 2.8.0 + CUDA 12.8, the
# pinned requirements and the pinned upstream package (third_party/lingbot-map, installed as a package, not
# editable, so the checkout stays clean). Nothing is compiled: the job uses PyTorch attention, not FlashInfer.
#
# Needs `uv` (https://docs.astral.sh/uv/) and network access; about 7 GB on disk. No GPU or nvcc is needed.
#
# Usage:
#   bash backends/envs/lingbot/setup_env.sh [--env-dir <path>] [--dry-run]
#
# Arguments:
#   --env-dir <path>   where the env lives (default: data/envs/lingbot in this repo, where run_job.sh looks for it)
#   --dry-run          print every command instead of running it
#   -h, --help         print this help

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SOURCE="${REPO}/third_party/lingbot-map"
ENV_DIR="${REPO}/data/envs/lingbot"
UV_CACHE="${REPO}/data/cache/uv-lingbot"
PYTHON_VERSION="3.11"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
TORCH_PACKAGES=("torch==2.8.0+cu128" "torchvision==0.23.0+cu128")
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
  [[ -f "${SOURCE}/pyproject.toml" ]] ||
    { echo "error: no LingBot-Map checkout at ${SOURCE}: git submodule update --init third_party/lingbot-map" >&2; exit 2; }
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
  echo "==> Installing ${REQUIREMENTS} and the lingbot_map package..."
  run uv pip install --python "${python}" -r "${REQUIREMENTS}"
  run uv pip install --python "${python}" --no-deps "${SOURCE}"
  if [[ "${DRY_RUN}" == true ]]; then
    echo "+ uv pip freeze --python ${python} > ${ENV_DIR}/requirements-installed.txt"
  else
    uv pip freeze --python "${python}" >"${ENV_DIR}/requirements-installed.txt"
  fi
  # The job checks this against its pin: the env runs the installed copy, not the checkout.
  run bash -c "git -C '${SOURCE}' rev-parse HEAD > '${ENV_DIR}/source-revision'"
  echo "==> LingBot-Map environment: ${ENV_DIR}"
}

main "$@"
