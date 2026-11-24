#!/usr/bin/env bash
set -euo pipefail

# run_job.sh: run the ACE job (backends/envs/ace/job.py) in the ACE env, on the GPU of the current machine. This is
# the command the three ace_* backends call (backends/ace.py), each with its camera; wrap it with run.py --job-cmd
# to run elsewhere. The camera stages run in their own envs (ViPE, LingBot-Map, HaWoR), which must be built too.
#
# Usage:
#   backends/envs/ace/run_job.sh --camera <vipe|hawor|lingbot> --video <clip.mp4> --out <dir> \
#     --intrinsics fx,fy,cx,cy --stages <dir> [--chunk <frames>]
#   backends/envs/ace/run_job.sh --help
#
# Arguments: all of them go to job.py unchanged, after --models (job.py checks them).
#   --camera <name>        which camera stage gives the trajectory
#   --video <path>         the staged clip video, with its .json next to it
#   --out <dir>            the result folder; pose_export.npz lands here
#   --intrinsics <k>       the clip's calibration fx,fy,cx,cy in its own pixels (the calibrated ACE checkpoint needs it)
#   --stages <dir>         the clip's shared stage folder (hands and cameras, reused across backends)
#   --chunk <frames>       frames per hand-stage pass (default 405, a multiple of 81)
#
# Environment (defaults under this repo's data/ folder):
#   POSE_ACE_PYTHON   python of the ACE env, from setup_env.sh (data/envs/ace/bin/python)
#   POSE_ACE_MODELS   ACE and Wan2.2 weights, MANO files (data/models/ace)
#   POSE_THREADS      CPU threads for the math libraries and torch (4)
#   POSE_ACE_CACHE    where the libraries keep their caches (data/cache/ace-home)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ACE_PYTHON="${POSE_ACE_PYTHON:-${REPO}/data/envs/ace/bin/python}"
MODELS="${POSE_ACE_MODELS:-${REPO}/data/models/ace}"
CACHE_HOME="${POSE_ACE_CACHE:-${REPO}/data/cache/ace-home}"
MATH_THREADS="${POSE_THREADS:-4}"

usage() {
  awk '/^set -euo pipefail/ { in_header = 1; next }
    in_header && /^#/ { sub(/^# ?/, ""); print; printed = 1; next }
    in_header && printed { exit }' "${BASH_SOURCE[0]}"
}

main() {
  [[ $# -gt 0 ]] || { echo "error: no arguments" >&2; usage >&2; exit 2; }
  case "$1" in -h | --help) usage; exit 0 ;; esac
  [[ -x "${ACE_PYTHON}" ]] || { echo "error: no ACE env at ${ACE_PYTHON}; build it with backends/envs/ace/setup_env.sh" >&2; exit 3; }
  export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS="${MATH_THREADS}" OPENBLAS_NUM_THREADS="${MATH_THREADS}" MKL_NUM_THREADS="${MATH_THREADS}"
  mkdir -p "${CACHE_HOME}"
  export XDG_CACHE_HOME="${CACHE_HOME}/xdg" TORCH_HOME="${CACHE_HOME}/torch" HF_HOME="${CACHE_HOME}/hf"
  export MPLCONFIGDIR="${CACHE_HOME}/matplotlib" TRITON_CACHE_DIR="${CACHE_HOME}/triton"
  echo "==> ACE job: ${SCRIPT_DIR}/job.py --models ${MODELS} $*"
  exec "${ACE_PYTHON}" "${SCRIPT_DIR}/job.py" --models "${MODELS}" "$@"
}

main "$@"
