#!/usr/bin/env bash
set -euo pipefail

# setup_env.sh: build the env the MINT backend runs in (Python 3.10, torch 2.8.0 + CUDA 12.8, then
# backends/envs/mint/requirements.txt). Re-running reuses the env and reinstalls the pinned packages.
#
# Needs `uv` (https://docs.astral.sh/uv/) and network access; about 7 GB on disk. No GPU needed to build.
#
# Usage:
#   bash backends/envs/mint/setup_env.sh [--env-dir <path>] [--dry-run]
#   bash backends/envs/mint/setup_env.sh --help
#
# Arguments:
#   --env-dir <path>   where the env lives (default: data/envs/mint in this repo, where run_job.sh looks for it)
#   --dry-run          print every command instead of running it
#   -h, --help         print this help
#
# Example:
#   bash backends/envs/mint/setup_env.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ENV_DIR="${REPO}/data/envs/mint"
UV_CACHE="${REPO}/data/cache/uv-mint"
PYTHON_VERSION="3.10"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
TORCH_PACKAGES=("torch==2.8.0" "torchvision==0.23.0")
REQUIREMENTS="${SCRIPT_DIR}/requirements.txt"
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
}

# A fresh venv only when none exists, so a re-run upgrades the packages in place.
create_env() {
  if [[ -x "${ENV_DIR}/bin/python" ]]; then
    echo "==> Reusing the env at ${ENV_DIR}"
    return
  fi
  echo "==> Creating the env at ${ENV_DIR}..."
  run uv venv \
    --python "${PYTHON_VERSION}" \
    "${ENV_DIR}"
}

# torch first, from the CUDA 12.8 wheel index; the requirements then resolve against it.
install_packages() {
  echo "==> Installing torch from ${TORCH_INDEX_URL}..."
  run uv pip install \
    --python "${ENV_DIR}/bin/python" \
    --index-url "${TORCH_INDEX_URL}" \
    "${TORCH_PACKAGES[@]}"
  echo "==> Installing ${REQUIREMENTS}..."
  run uv pip install \
    --python "${ENV_DIR}/bin/python" \
    -r "${REQUIREMENTS}"
}

# The installed versions, kept in the env, show what a run used.
record_versions() {
  local freeze_file="${ENV_DIR}/requirements-installed.txt"
  echo "==> Recording installed versions in ${freeze_file}..."
  if [[ "${DRY_RUN}" == true ]]; then
    echo "+ uv pip freeze --python ${ENV_DIR}/bin/python > ${freeze_file}"
  else
    uv pip freeze --python "${ENV_DIR}/bin/python" >"${freeze_file}"
  fi
}

main() {
  parse_args "$@"
  command -v uv >/dev/null || {
    echo "error: uv is not on PATH; install it from https://docs.astral.sh/uv/" >&2
    exit 3
  }
  # The uv cache stays next to the env, under data/, not in the home folder.
  export UV_CACHE_DIR="${UV_CACHE}"
  create_env
  install_packages
  record_versions
  echo "==> MINT environment: ${ENV_DIR}"
}

main "$@"
