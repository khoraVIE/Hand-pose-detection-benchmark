#!/usr/bin/env bash
# mint.sh: run the mint backend on egoverse_aria clips, then score them. All arguments go to scripts/run.sh (--help lists them).
exec bash "$(dirname "${BASH_SOURCE[0]}")/../run.sh" --backend mint --dataset egoverse_aria "$@"
