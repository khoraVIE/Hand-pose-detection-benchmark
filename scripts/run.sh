#!/usr/bin/env bash
set -euo pipefail

# run.sh: run one backend on one dataset's clips, then score the predictions.
#
# Run it from the repo root after building the backend's env (backends/envs/README.md) and downloading the
# dataset (data_provider/README.md). The job runs on this machine's GPU unless scripts/config.sh (or
# scripts/config.local.sh) sets JOB_LAUNCHER, e.g. an srun or docker prefix. Every scripts/<dataset>/<backend>.sh
# is a two-line wrapper around this script.
#
# Usage:
#   bash scripts/run.sh --backend <name> --dataset <name> [--clips <set>] [--data-root <dir>] [--tag <name>]
#                       [--opt key=value]... [--job-cmd <command>] [--dry-run]
#
# Arguments (each overrides scripts/config.sh):
#   --backend <name>     a backend of backends/__init__.py: mint, hawor, ...
#   --dataset <name>     a dataset of data_provider/__init__.py: egodex, egoverse_aria
#   --clips <set>        clip set of data_provider/manifest.yaml: smoke, leaderboard, all, or clip ids
#   --data-root <dir>    folder the datasets were downloaded under
#   --tag <name>         name of this run in out/ and results/ (default: the backend); give a variant its own
#   --opt key=value      a backend setting, may be repeated (run.py --opt)
#   --job-cmd <command>  the whole job command, e.g. "srun --gres=gpu:1 backends/envs/mint/run_job.sh"
#   --dry-run            print the commands instead of running them
#   -h, --help           print this help
#
# Example:
#   bash scripts/run.sh --backend mint --dataset egodex --clips leaderboard
#   bash scripts/run.sh --backend mint --dataset egodex --clips leaderboard --tag mint_p02 --opt presence_threshold=0.2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=config.sh
source "${SCRIPT_DIR}/config.sh"

BACKEND=""
DATASET=""
TAG=""
OPTS=()
JOB_CMD=""
DRY_RUN=0
RUN_STATUS=0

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

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --backend | --dataset | --clips | --data-root | --tag | --opt | --job-cmd)
        [[ $# -ge 2 ]] || die_usage "$1 needs a value"
        case "$1" in
          --backend) BACKEND="$2" ;;
          --dataset) DATASET="$2" ;;
          --clips) CLIPS="$2" ;;
          --data-root) DATA_ROOT="$2" ;;
          --tag) TAG="$2" ;;
          --opt) OPTS+=("$2") ;;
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
      *) die_usage "unknown argument: $1" ;;
    esac
  done
  [[ -n "${BACKEND}" ]] || die_usage "--backend is required"
  [[ -n "${DATASET}" ]] || die_usage "--dataset is required"
  TAG="${TAG:-${BACKEND}}"
  # The backend's own launcher, behind JOB_LAUNCHER when the config names one.
  if [[ -z "${JOB_CMD}" && -n "${JOB_LAUNCHER}" ]]; then
    JOB_CMD="${JOB_LAUNCHER} backends/envs/${BACKEND}/run_job.sh"
  fi
}

# The predictions: one canonical pose file per clip under out/<tag>/<dataset>/.
run_backend() {
  local command=(
    python run.py
    --backend "${BACKEND}"
    --dataset "${DATASET}"
    --clips "${CLIPS}"
    --data-root "${DATA_ROOT}"
    --tag "${TAG}"
  )
  local opt
  for opt in "${OPTS[@]+"${OPTS[@]}"}"; do
    command+=(--opt "${opt}")
  done
  if [[ -n "${JOB_CMD}" ]]; then
    command+=(--job-cmd "${JOB_CMD}")
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    command+=(--dry-run)
  fi
  echo "==> Running ${BACKEND} on ${DATASET} (${CLIPS}) as ${TAG}..."
  # A failed clip is reported by run.py and listed as missing by the evaluation; the other clips are still scored.
  "${command[@]}" || RUN_STATUS=$?
}

# The metrics: per-clip CSV and summary JSON under results/<tag>/<dataset>/.
evaluate() {
  local command=(
    python -m exp.evaluate
    --tag "${TAG}"
    --dataset "${DATASET}"
    --clips "${CLIPS}"
    --data-root "${DATA_ROOT}"
  )
  echo "==> Scoring ${TAG} on ${DATASET} (${CLIPS})..."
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
  exit "${RUN_STATUS}"
}

main "$@"
