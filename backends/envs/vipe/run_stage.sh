#!/usr/bin/env bash
set -euo pipefail

# run_stage.sh: the ViPE camera stage (backends/envs/vipe/stage.py) in the ViPE env, on the GPU of the current
# machine. Called by the ACE and Dyn-HaMR jobs; a finished stage is not run again.
#
# Usage:
#   backends/envs/vipe/run_stage.sh --video <clip.mp4> --out <dir> [--intrinsics fx,fy,cx,cy] [--max-width <px>]
#
# Environment (defaults under this repo's data/ folder):
#   POSE_VIPE_PYTHON   python of the ViPE env, from setup_env.sh (data/envs/vipe/bin/python)
#   POSE_VIPE_MODELS   where ViPE's weights are cached (data/models/vipe); downloaded at first use
#   POSE_THREADS       CPU threads for the math libraries (4)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
VIPE_PYTHON="${POSE_VIPE_PYTHON:-${REPO}/data/envs/vipe/bin/python}"
VIPE_MODELS="${POSE_VIPE_MODELS:-${REPO}/data/models/vipe}"
OUT=""
for ((i = 1; i <= $#; i++)); do
  if [[ "${!i}" == "--out" ]]; then j=$((i + 1)); OUT="${!j}"; fi
  if [[ "${!i}" == "-h" || "${!i}" == "--help" ]]; then sed -n '4,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; fi
done
[[ -x "${VIPE_PYTHON}" ]] || { echo "error: no ViPE env at ${VIPE_PYTHON}; build it with backends/envs/vipe/setup_env.sh" >&2; exit 3; }
if [[ -n "${OUT}" && -f "${OUT}/camera.npz" ]]; then
  echo "==> ViPE stage already done: ${OUT}/camera.npz"
  exit 0
fi
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${POSE_THREADS:-4}" MKL_NUM_THREADS="${POSE_THREADS:-4}"
export XDG_CACHE_HOME="${VIPE_MODELS}/xdg" MPLCONFIGDIR="${VIPE_MODELS}/xdg/matplotlib"
mkdir -p "${VIPE_MODELS}"
echo "==> ViPE stage: ${SCRIPT_DIR}/stage.py --models ${VIPE_MODELS} $*"
exec "${VIPE_PYTHON}" "${SCRIPT_DIR}/stage.py" --models "${VIPE_MODELS}" "$@"
