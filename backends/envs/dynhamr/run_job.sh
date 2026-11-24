#!/usr/bin/env bash
set -euo pipefail

# run_job.sh: run the Dyn-HaMR job (backends/envs/dynhamr/job.py) in the Dyn-HaMR env, on the GPU of the current
# machine. This is the command the dynhamr backend calls (backends/dynhamr.py); wrap it with run.py --job-cmd to run
# elsewhere. The camera stage runs in the ViPE env (backends/envs/vipe), which must be built too.
#
# Usage:
#   backends/envs/dynhamr/run_job.sh --video <clip.mp4> --out <dir> --intrinsics fx,fy,cx,cy --stages <dir>
#   backends/envs/dynhamr/run_job.sh --help
#
# Arguments: all of them go to job.py unchanged, after --models (job.py checks them).
#   --video <path>       the staged clip video, with its .json next to it
#   --out <dir>          the result folder; pose_export.npz lands here
#   --intrinsics <k>     the clip's calibration fx,fy,cx,cy in its own pixels
#   --stages <dir>       the clip's shared stage folder (the ViPE camera is reused across backends)
#
# Environment (defaults under this repo's data/ folder):
#   POSE_DYNHAMR_PYTHON   python of the Dyn-HaMR env, from setup_env.sh (data/envs/dynhamr/bin/python)
#   POSE_DYNHAMR_MODELS   HaMeR weights, the detector, MANO (data/models/dynhamr)
#   POSE_THREADS          CPU threads for the math libraries and torch (4)
#   POSE_DYNHAMR_CACHE    where the libraries keep their caches (data/cache/dynhamr-home)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON="${POSE_DYNHAMR_PYTHON:-${REPO}/data/envs/dynhamr/bin/python}"
MODELS="${POSE_DYNHAMR_MODELS:-${REPO}/data/models/dynhamr}"
CACHE_HOME="${POSE_DYNHAMR_CACHE:-${REPO}/data/cache/dynhamr-home}"
MATH_THREADS="${POSE_THREADS:-4}"

usage() {
  awk '/^set -euo pipefail/ { in_header = 1; next }
    in_header && /^#/ { sub(/^# ?/, ""); print; printed = 1; next }
    in_header && printed { exit }' "${BASH_SOURCE[0]}"
}

main() {
  [[ $# -gt 0 ]] || { echo "error: no arguments" >&2; usage >&2; exit 2; }
  case "$1" in -h | --help) usage; exit 0 ;; esac
  [[ -x "${PYTHON}" ]] || { echo "error: no Dyn-HaMR env at ${PYTHON}; build it with backends/envs/dynhamr/setup_env.sh" >&2; exit 3; }
  export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS="${MATH_THREADS}" OPENBLAS_NUM_THREADS="${MATH_THREADS}" MKL_NUM_THREADS="${MATH_THREADS}"
  mkdir -p "${CACHE_HOME}"
  export XDG_CACHE_HOME="${CACHE_HOME}/xdg" TORCH_HOME="${CACHE_HOME}/torch" MPLCONFIGDIR="${CACHE_HOME}/matplotlib"
  export YOLO_CONFIG_DIR="${CACHE_HOME}/ultralytics" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
  echo "==> Dyn-HaMR job: ${SCRIPT_DIR}/job.py --models ${MODELS} $*"
  exec "${PYTHON}" "${SCRIPT_DIR}/job.py" --models "${MODELS}" "$@"
}

main "$@"
