#!/usr/bin/env bash
set -euo pipefail

# hawor.sh: run the HaWoR backend on EgoVerse aria clips, then score the predictions.
#
# Run it from the repo root after building the HaWoR env (backends/envs/README.md) and downloading
# EgoVerse (data_provider/README.md). The job runs on this machine's GPU unless scripts/config.sh (or
# scripts/config.local.sh) sets JOB_LAUNCHER, e.g. an srun or docker prefix.
#
# Usage:
#   bash scripts/egoverse_aria/hawor.sh [--clips <set>] [--data-root <dir>] [--job-cmd <command>] [--dry-run]
#
# Arguments (each overrides scripts/config.sh):
#   --clips <set>        clip set of data_provider/manifest.yaml: smoke, leaderboard, all, or clip ids
#   --data-root <dir>    folder the datasets were downloaded under
#   --job-cmd <command>  the whole job command, e.g. "srun --gres=gpu:1 backends/envs/hawor/run_job.sh"
#   --dry-run            print the commands instead of running them
#   -h, --help           print this help
#
# Example:
#   bash scripts/egoverse_aria/hawor.sh --clips leaderboard

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../config.sh
source "${SCRIPT_DIR}/../config.sh"

BACKEND="hawor"
DATASET="egoverse_aria"
LAUNCHER="backends/envs/${BACKEND}/run_job.sh"
JOB_CMD="${JOB_LAUNCHER:+${JOB_LAUNCHER} ${LAUNCHER}}"
DRY_RUN=0

usage() {
  awk '/^set -euo pipefail/ { in_header = 1; next }
    in_header && /^#/ { sub(/^# ?/, ""); print; printed = 1; next }
    in_header && printed { exit }' "${BASH_SOURCE[0]}"
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --clips | --data-root | --job-cmd)
        [[ $# -ge 2 ]] || {
          echo "error: $1 needs a value" >&2
          usage >&2
          exit 2
        }
        case "$1" in
          --clips) CLIPS="$2" ;;
          --data-root) DATA_ROOT="$2" ;;
          --job-cmd) JOB_CMD="$2" ;;
        esac
        shift 2
        ;;
      --dry-run)
        DRY_RUN=1
        shift
        ;;
      -h | --help)
        usage
        exit 0
        ;;
      *)
        echo "error: unknown argument: $1" >&2
        usage >&2
        exit 2
        ;;
    esac
  done
}

# The predictions: one canonical pose file per clip under out/<backend>/<dataset>/.
run_backend() {
  local command=(
    python run.py
    --backend "${BACKEND}"
    --dataset "${DATASET}"
    --clips "${CLIPS}"
    --data-root "${DATA_ROOT}"
  )
  if [[ -n "${JOB_CMD}" ]]; then
    command+=(--job-cmd "${JOB_CMD}")
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    command+=(--dry-run)
  fi
  echo "==> Running ${BACKEND} on ${DATASET} (${CLIPS})..."
  "${command[@]}"
}

# The metrics: per-clip CSV and summary JSON under results/<backend>/<dataset>/.
evaluate() {
  local command=(
    python -m exp.evaluate
    --tag "${BACKEND}"
    --dataset "${DATASET}"
    --clips "${CLIPS}"
    --data-root "${DATA_ROOT}"
  )
  echo "==> Scoring ${BACKEND} on ${DATASET} (${CLIPS})..."
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "${command[*]}"
    return
  fi
  "${command[@]}"
}

main() {
  parse_args "$@"
  run_backend
  evaluate
}

main "$@"
