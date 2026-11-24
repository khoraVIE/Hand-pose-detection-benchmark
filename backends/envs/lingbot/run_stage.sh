#!/usr/bin/env bash
set -euo pipefail

# run_stage.sh: the LingBot-Map camera stage on the GPU of the current machine: LingBot-Map (its env) for the
# trajectory and depth, then Metric3D (the HaWoR env and weights) for the metric scale. Called by the ACE job
# (backends/envs/ace/job.py); a finished stage is not run again.
#
# Usage:
#   backends/envs/lingbot/run_stage.sh --video <clip.mp4> --out <dir> --intrinsics fx,fy,cx,cy
#
# Environment (defaults under this repo's data/ folder):
#   POSE_LINGBOT_PYTHON  python of the LingBot-Map env (data/envs/lingbot/bin/python)
#   POSE_LINGBOT_MODELS  the LingBot-Map checkpoint folder (data/models/lingbot)
#   POSE_HAWOR_PYTHON    python of the HaWoR env, for Metric3D (data/envs/hawor/bin/python)
#   POSE_HAWOR_MODELS    HaWoR weights, for Metric3D (data/models/hawor)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
LINGBOT_PYTHON="${POSE_LINGBOT_PYTHON:-${REPO}/data/envs/lingbot/bin/python}"
LINGBOT_MODELS="${POSE_LINGBOT_MODELS:-${REPO}/data/models/lingbot}"
HAWOR_PYTHON="${POSE_HAWOR_PYTHON:-${REPO}/data/envs/hawor/bin/python}"
HAWOR_MODELS="${POSE_HAWOR_MODELS:-${REPO}/data/models/hawor}"
VIDEO="" OUT="" INTRINSICS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --video) VIDEO="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --intrinsics) INTRINSICS="$2"; shift 2 ;;
    -h | --help) sed -n '4,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "${VIDEO}" && -n "${OUT}" && -n "${INTRINSICS}" ]] || { echo "error: --video, --out and --intrinsics are required" >&2; exit 2; }
for python in "${LINGBOT_PYTHON}" "${HAWOR_PYTHON}"; do
  [[ -x "${python}" ]] || { echo "error: no env at ${python}; see backends/envs/README.md" >&2; exit 3; }
done
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${POSE_THREADS:-4}" MKL_NUM_THREADS="${POSE_THREADS:-4}"
export XDG_CACHE_HOME="${REPO}/data/cache/xdg" TORCH_HOME="${REPO}/data/cache/torch" MPLCONFIGDIR="${REPO}/data/cache/matplotlib"

if [[ ! -f "${OUT}/camera_raw.npz" ]]; then
  echo "==> LingBot-Map stage: ${OUT}"
  "${LINGBOT_PYTHON}" "${SCRIPT_DIR}/stage.py" --video "${VIDEO}" --out "${OUT}" --models "${LINGBOT_MODELS}"
fi
if [[ ! -f "${OUT}/camera.npz" ]]; then
  echo "==> Metric scale (Metric3D): ${OUT}"
  "${HAWOR_PYTHON}" "${REPO}/backends/envs/hawor/metric_scale.py" --video "${VIDEO}" --stage "${OUT}" \
    --models "${HAWOR_MODELS}" --intrinsics "${INTRINSICS}"
fi
