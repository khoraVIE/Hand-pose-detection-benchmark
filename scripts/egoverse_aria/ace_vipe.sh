#!/usr/bin/env bash
# ace_vipe.sh: run the ace_vipe backend on egoverse_aria clips, then score them. All arguments go to scripts/run.sh (--help lists them).
exec bash "$(dirname "${BASH_SOURCE[0]}")/../run.sh" --backend ace_vipe --dataset egoverse_aria "$@"
