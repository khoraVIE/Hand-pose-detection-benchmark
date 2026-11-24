#!/usr/bin/env bash
# mint.sh: run the mint backend on egodex clips, then score them. All arguments go to scripts/run.sh (--help lists them).
exec bash "$(dirname "${BASH_SOURCE[0]}")/../run.sh" --backend mint --dataset egodex "$@"
