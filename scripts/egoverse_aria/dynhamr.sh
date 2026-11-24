#!/usr/bin/env bash
# dynhamr.sh: run the dynhamr backend on egoverse_aria clips, then score them. All arguments go to scripts/run.sh (--help lists them).
exec bash "$(dirname "${BASH_SOURCE[0]}")/../run.sh" --backend dynhamr --dataset egoverse_aria "$@"
