#!/usr/bin/env bash
set -euo pipefail

# run_job.sh: run the MINT job (backends/envs/mint/job.py) in the MINT env, on the GPU of the current machine.
# This is the command the mint backend calls (backends/mint.py); wrap it with run.py --job-cmd to run elsewhere.
#
# Usage:
#   backends/envs/mint/run_job.sh --video <clip.mp4> --out <dir>
#   backends/envs/mint/run_job.sh --help
#
# Arguments: all of them go to job.py unchanged, after --models (job.py checks them).
#   --video <path>   the staged clip video, with its .json next to it
#   --out <dir>      the result folder; pose_export.npz lands here
#   -h, --help       print this help
#
# Environment (defaults under this repo's data/ folder):
#   POSE_MINT_PYTHON   python of the MINT env, from setup_env.sh (data/envs/mint/bin/python)
#   POSE_MINT_MODELS   MINT weights and MANO files, from download_models.py (data/models/mint)
#   POSE_MINT_THREADS  CPU threads for the math libraries and torch (4)
#
# Example:
#   backends/envs/mint/run_job.sh \
#     --video out/_jobs/egodex/clip/mint-<recipe>/input.mp4 \
#     --out out/_jobs/egodex/clip/mint-<recipe>/result

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
JOB_SCRIPT="${SCRIPT_DIR}/job.py"
MINT_PYTHON="${POSE_MINT_PYTHON:-${REPO}/data/envs/mint/bin/python}"
MODEL_CACHE="${POSE_MINT_MODELS:-${REPO}/data/models/mint}"
# Threads per math library (job.py reads OMP_NUM_THREADS for torch too): the default, one per core,
# oversubscribes the cores when several jobs share a node.
MATH_THREADS="${POSE_MINT_THREADS:-4}"

usage() {
  awk '/^set -euo pipefail/ { in_header = 1; next }
    in_header && /^#/ { sub(/^# ?/, ""); print; printed = 1; next }
    in_header && printed { exit }' "${BASH_SOURCE[0]}"
}

# Only the help flag is handled here; job.py checks its own arguments.
check_args() {
  [[ $# -gt 0 ]] || {
    echo "error: no arguments (need --video and --out)" >&2
    usage >&2
    exit 2
  }
  case "$1" in
    -h | --help)
      usage
      exit 0
      ;;
  esac
  [[ -x "${MINT_PYTHON}" ]] || {
    echo "error: no MINT env at ${MINT_PYTHON}; build it with backends/envs/mint/setup_env.sh" >&2
    exit 3
  }
}

export_environment() {
  # Home site-packages would shadow the env's own; unbuffered output keeps the job log in order.
  export PYTHONNOUSERSITE=1
  export PYTHONUNBUFFERED=1
  export OMP_NUM_THREADS="${MATH_THREADS}"
  export OPENBLAS_NUM_THREADS="${MATH_THREADS}"
  export MKL_NUM_THREADS="${MATH_THREADS}"
}

main() {
  check_args "$@"
  export_environment
  echo "==> MINT job: ${JOB_SCRIPT} --models ${MODEL_CACHE} $*"
  exec "${MINT_PYTHON}" "${JOB_SCRIPT}" --models "${MODEL_CACHE}" "$@"
}

main "$@"
