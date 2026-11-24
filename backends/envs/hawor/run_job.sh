#!/usr/bin/env bash
set -euo pipefail

# run_job.sh: run the HaWoR job (backends/envs/hawor/job.py) in the HaWoR env, on the GPU of the current machine.
# This is the command the hawor backend calls (backends/hawor.py); wrap it with run.py --job-cmd to run elsewhere.
#
# Usage:
#   backends/envs/hawor/run_job.sh --video <clip.mp4> --out <dir> [--focal <px>] [--slam-buffer <n>]
#   backends/envs/hawor/run_job.sh --help
#
# Arguments: all of them go to job.py unchanged, after --models (job.py checks them).
#   --video <path>       the staged clip video, with its .json next to it
#   --out <dir>          the result folder; pose_export.npz lands here
#   --focal <px>         the clip's focal length in pixels (HaWoR assumes 600 px without one)
#   --slam-buffer <n>    DROID-SLAM's keyframe buffer (upstream: 512; long clips with much motion need more)
#   -h, --help           print this help
#
# Environment (defaults under this repo's data/ folder):
#   POSE_HAWOR_PYTHON   python of the HaWoR env, from setup_env.sh (data/envs/hawor/bin/python)
#   POSE_HAWOR_MODELS   HaWoR weights and MANO files, from download_models.py (data/models/hawor)
#   POSE_HAWOR_THREADS  CPU threads for the math libraries and torch (4)
#   POSE_HAWOR_CACHE    where the libraries keep their caches (data/cache/hawor-home)
#
# Example:
#   backends/envs/hawor/run_job.sh \
#     --video out/_jobs/egodex/clip/hawor-<recipe>/input.mp4 \
#     --out out/_jobs/egodex/clip/hawor-<recipe>/result --focal 736.6

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
JOB_SCRIPT="${SCRIPT_DIR}/job.py"
HAWOR_PYTHON="${POSE_HAWOR_PYTHON:-${REPO}/data/envs/hawor/bin/python}"
MODEL_CACHE="${POSE_HAWOR_MODELS:-${REPO}/data/models/hawor}"
CACHE_HOME="${POSE_HAWOR_CACHE:-${REPO}/data/cache/hawor-home}"
# Threads per math library (job.py reads OMP_NUM_THREADS for torch too): the default, one per core,
# oversubscribes the cores when several jobs share a node.
MATH_THREADS="${POSE_HAWOR_THREADS:-4}"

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
  [[ -x "${HAWOR_PYTHON}" ]] || {
    echo "error: no HaWoR env at ${HAWOR_PYTHON}; build it with backends/envs/hawor/setup_env.sh" >&2
    exit 3
  }
}

export_environment() {
  # Home site-packages would shadow the env's own; unbuffered output keeps the job log in order; no bytecode is
  # written into the pinned upstream checkout.
  export PYTHONNOUSERSITE=1
  export PYTHONUNBUFFERED=1
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS="${MATH_THREADS}"
  export OPENBLAS_NUM_THREADS="${MATH_THREADS}"
  export MKL_NUM_THREADS="${MATH_THREADS}"
  # The libraries' caches and settings (ultralytics, matplotlib, torch hub, the CUDA JIT) stay out of the home
  # folder, which is often small or read-only on a compute node.
  mkdir -p "${CACHE_HOME}"
  export YOLO_CONFIG_DIR="${CACHE_HOME}/ultralytics"
  export MPLCONFIGDIR="${CACHE_HOME}/matplotlib"
  export XDG_CACHE_HOME="${CACHE_HOME}/xdg"
  export TORCH_HOME="${CACHE_HOME}/torch"
  export CUDA_CACHE_PATH="${CACHE_HOME}/cuda"
  export CUDA_CACHE_MAXSIZE=4294967296
}

main() {
  check_args "$@"
  export_environment
  echo "==> HaWoR job: ${JOB_SCRIPT} --models ${MODEL_CACHE} $*"
  exec "${HAWOR_PYTHON}" "${JOB_SCRIPT}" --models "${MODEL_CACHE}" "$@"
}

main "$@"
