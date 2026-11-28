#!/usr/bin/env bash
set -euo pipefail

# download_egoverse_aria.sh: copy EgoVerse aria episodes from the release's R2 bucket into the data root.
#
# The bucket is S3-compatible; the read-only keys come from the EgoVerse README (github.com/GaTech-RL2/EgoVerse)
# and are read from a KEY=VALUE file outside this repo (default ~/.egoverse_env):
#
#   R2_ENDPOINT_URL=https://<account>.r2.cloudflarestorage.com
#   R2_ACCESS_KEY_ID=...
#   R2_SECRET_ACCESS_KEY=...
#
# Needs rclone (rclone.org). One rclone copy per episode, four at a time; an episode whose copy finished is marked
# with `.complete` and skipped next time, so a stopped download resumes.
#
# Usage:
#   bash scripts/download_egoverse_aria.sh [--clips <set>] [--data-root <dir>] [--env <file>] [--jobs <n>]
#   --clips      clip set of data_provider/manifest.yaml, or clip ids (default: leaderboard)
#   --data-root  folder the datasets are downloaded under (default: scripts/config.sh DATA_ROOT)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=config.sh
source "${SCRIPT_DIR}/config.sh"

CLIPS="leaderboard"
ENV_FILE="${HOME}/.egoverse_env"
JOBS=4
while [[ $# -gt 0 ]]; do
  case "$1" in
    --clips) CLIPS="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --env) ENV_FILE="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    -h | --help) sed -n '3,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -f "${ENV_FILE}" ]] || { echo "no credentials file ${ENV_FILE} (see the header of this script)" >&2; exit 2; }
command -v rclone > /dev/null || { echo "rclone not found" >&2; exit 2; }

set -a
# shellcheck source=/dev/null
source "${ENV_FILE}"
set +a
# rclone's on-the-fly S3 remote, configured from the environment so no key appears on a command line.
export RCLONE_S3_PROVIDER=Cloudflare RCLONE_S3_ENDPOINT="${R2_ENDPOINT_URL}" RCLONE_S3_REGION=auto \
  RCLONE_S3_ACCESS_KEY_ID="${R2_ACCESS_KEY_ID}" RCLONE_S3_SECRET_ACCESS_KEY="${R2_SECRET_ACCESS_KEY}" \
  RCLONE_S3_NO_CHECK_BUCKET=true
BUCKET="${BUCKET:-rldb}"
DEST="${DATA_ROOT}/egoverse/processed_v3/aria"
mkdir -p "${DEST}"

episode_ids() {
  python - "${CLIPS}" <<'PY'
import sys
from data_provider import open_dataset, select_clips
from data_provider.egoverse import PREFIX
for clip_id in select_clips(open_dataset("egoverse_aria"), sys.argv[1]):
    print(clip_id.removeprefix(PREFIX))
PY
}

copy_one() {
  local episode="$1" target
  target="${DEST}/${episode}.zarr"
  if [[ -f "${target}/.complete" ]]; then
    echo "have ${episode}"
    return 0
  fi
  if rclone copy ":s3:${BUCKET}/processed_v3/aria/${episode}.zarr" "${target}" \
    --transfers 8 --checkers 8 --retries 5 --low-level-retries 20 -q && [[ -f "${target}/zarr.json" ]]; then
    touch "${target}/.complete"
    echo "ok   ${episode} $(du -sm "${target}" | cut -f1) MB"
  else
    echo "FAIL ${episode}"
    return 1
  fi
}
export -f copy_one
export DEST BUCKET

mapfile -t EPISODES < <(episode_ids)
echo "==> ${#EPISODES[@]} aria episodes (${CLIPS}) -> ${DEST}"
printf '%s\n' "${EPISODES[@]}" | xargs -P "${JOBS}" -I{} bash -c 'copy_one "$1"' _ {} | tee "${DEST}/_download.log"
if grep -q '^FAIL' "${DEST}/_download.log"; then
  echo "==> some episodes failed; run again to retry" >&2
  exit 1
fi
