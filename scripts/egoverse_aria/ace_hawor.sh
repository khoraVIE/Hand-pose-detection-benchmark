#!/usr/bin/env bash
# ace_hawor.sh: run the ace_hawor backend on egoverse_aria clips, then score them. All arguments go to scripts/run.sh (--help lists them).
exec bash "$(dirname "${BASH_SOURCE[0]}")/../run.sh" --backend ace_hawor --dataset egoverse_aria "$@"
