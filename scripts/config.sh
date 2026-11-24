#!/usr/bin/env bash
# scripts/config.sh: where the data lives and how a backend job gets a GPU. Every scripts/<dataset>/<backend>.sh
# reads this file. Nothing here assumes a cluster: the defaults run on the GPU of the current machine.
#
# To change a setting, either
#   - put it in scripts/config.local.sh (read after this file, never committed), or
#   - set it in the environment before calling a script; the environment wins over both files.
# Command-line flags of the scripts (--clips, --data-root, --job-cmd) win over everything.
#
# Settings:
#   DATA_ROOT      folder the datasets were downloaded under                        (data)
#   CLIPS          default clip set: smoke, leaderboard, all, or clip ids            (smoke)
#   JOB_LAUNCHER   command put in front of the backend's launcher so it runs on a GPU; empty = run it here
#                  Slurm:   JOB_LAUNCHER="srun --gres=gpu:1 --time=02:00:00"
#                  docker:  JOB_LAUNCHER="docker run --rm --gpus all -v $PWD:$PWD -w $PWD <image>"
#                  (any prefix that runs a command and waits for it works; the repo must be visible at the same
#                  path inside, and outputs must land on storage both sides see)
#   The backend envs read their own variables; set them here too when yours are elsewhere:
#   POSE_MINT_PYTHON   python of the MINT env            (data/envs/mint/bin/python)
#   POSE_MINT_MODELS   MINT weights and MANO files       (data/models/mint)
#   POSE_MINT_THREADS  CPU threads for a MINT job        (4)

# The settings a caller may have put in the environment, remembered so they win over config.local.sh below.
_CONFIG_FROM_ENV=()
for _name in DATA_ROOT CLIPS JOB_LAUNCHER $(compgen -v POSE_ || true); do
  if [[ -n "${!_name+x}" ]]; then
    _CONFIG_FROM_ENV+=("${_name}=${!_name}")
  fi
done

DATA_ROOT="${DATA_ROOT:-data}"
CLIPS="${CLIPS:-smoke}"
JOB_LAUNCHER="${JOB_LAUNCHER:-}"

# Personal overrides, kept out of git.
if [[ -f "$(dirname "${BASH_SOURCE[0]}")/config.local.sh" ]]; then
  # shellcheck source=/dev/null
  source "$(dirname "${BASH_SOURCE[0]}")/config.local.sh"
fi

# Put the environment's values back: `JOB_LAUNCHER="" bash scripts/run.sh ...` runs the job here even when
# config.local.sh names a scheduler.
for _setting in "${_CONFIG_FROM_ENV[@]+"${_CONFIG_FROM_ENV[@]}"}"; do  # an empty array is fine on bash < 4.4
  export "${_setting}"
done
unset _name _setting _CONFIG_FROM_ENV
