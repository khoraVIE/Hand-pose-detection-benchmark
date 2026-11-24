#!/usr/bin/env bash
# hawor.sh: run the hawor backend on egoverse_aria clips, then score them. All arguments go to scripts/run.sh (--help lists them).
exec bash "$(dirname "${BASH_SOURCE[0]}")/../run.sh" --backend hawor --dataset egoverse_aria "$@"
