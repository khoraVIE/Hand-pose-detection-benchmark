# Handoff

State of the repo as of 2026-11-23, written so the next session (human or agent) can continue without the
previous conversation. Branch: `mhngu23/NO_ISSUE/mint-backend`, pushed, not yet merged to `main`.

## Where things stand

| Step | State |
|---|---|
| Skeleton: pose format, backend and dataset interfaces, metrics, `run.py`, `exp/evaluate.py`, `exp/leaderboard.py` | done, on `main` (PR #1) |
| MINT backend: adapter, env, weights, job, pinned submodule | done, on this branch, reviewed (`/code-review`, 8 findings fixed) |
| Leaderboard clip sets (first version) | done: 20 EgoDex episodes, 5 aria episodes (`data_provider/manifest.yaml`) |
| MINT leaderboard run, both datasets | done, in the README tables and `results/leaderboard.csv` |
| HaWoR, Dyn-HaMR, ACE-Ego-Hand x3: adapters and envs | not started |
| Studies (MINT presence threshold, focal correction) | not run; tables and commands in `results/mint/studies.md` |
| Larger leaderboard sets | not started; the current sets are 5 min and 11.5 min of video |
| Notebooks (`tutorial/`) | not started |
| Licence, citation, contact in the README | TODO, needs the owner's input |

## Conventions decided so far

- **Results in git are the leaderboard only**: `results/leaderboard.csv`, the README tables it generates, and
  `results/<backend>/studies.md`. Per-run metrics (`results/<tag>/<dataset>/*.csv|json`) and predictions (`out/`)
  stay local; `.gitignore` enforces it. Never `git add -A` from the root.
- **Studies live per backend** under `results/<backend>/studies.md`; a study with analysis code becomes a notebook
  next to it. The README's Studies section is only an index.
- **No scheduler is assumed.** `scripts/config.sh` holds the data folder, the default clip set and `JOB_LAUNCHER`
  (empty = this machine's GPU). Personal settings go in `scripts/config.local.sh` (gitignored). On this cluster
  that file holds `JOB_LAUNCHER="srun --gres=gpu:1 --time=01:00:00"`.
- **A version tag always means the same model.** The MINT job refuses to run unless the submodule is at its pin
  with a clean tree and the checkpoint matches its checksum (checked through a stamp in `manifest.json`, so the
  4.56 GB file is hashed once, not per clip).
- **Changing a leaderboard set resets every row.** Methods are only comparable on the same clips.

## How to run things here

```bash
pytest                                   # unit tests, no data or GPU (42 tests)
python -m exp.leaderboard --check        # README tables and leaderboard.csv in sync with results/
bash scripts/egodex/mint.sh --clips leaderboard          # run + score (uses scripts/config*.sh)
bash scripts/egoverse_aria/mint.sh --clips leaderboard
python -m exp.leaderboard                # rebuild the tables after a run
```

- The core env is the uv venv at `/scratch/s223669184/khora/venv` (on PATH). It was corrupted by an interrupted
  sync on 2026-11-23 and rebuilt with `uv pip install --reinstall --no-cache`; the `_virtualenv.pth` warning it
  prints is harmless.
- The MINT env and weights are under `data/envs/mint` and `data/models/mint` (shared storage).
- Compute nodes do not see the login node's `/tmp`; job outputs must go under `out/` or elsewhere on shared
  storage. `out/` is a symlink to `/weka/s223669184/khora-pose-research/out`.

## First results (MINT, H100)

| Dataset | Clips | PA-MPJPE mm | RA-MPJPE mm | Cam rot deg | Cam RPE 1 s m | Hands scored | GPU-h / video-h |
|---|---|---|---|---|---|---|---|
| egodex | 20 | 10.4 | 22.1 | 0.69 | 0.006 | 0.990 | 3.37 |
| egoverse_aria | 5 | 8.8 | 22.3 | 14.23 | 0.033 | 0.967 | 2.29 |

The aria camera rotation error is dominated by one clip (`egoverse-aria-2025-11-24-20-24-01-320000`: 58 deg,
predicted path scale 0.01, i.e. the camera track collapsed); the other four are 1.6 to 6.1 deg. Hands on that clip
are fine. Worth a look when the notebooks come.

## Next steps, in order

1. **Open the PR** for this branch to `main` (not opened; the owner decides).
2. **HaWoR** (`backends/hawor.py`, `backends/envs/hawor/`): follow the MINT pattern (JobBackend, staged video in,
   `pose_export.npz` out, pinned submodule under `third_party/`, `download_models.py` with a stamp). The
   adapter's `read_export` must produce the same `ClipPose` contract (`pose_format.py`, `validate`).
3. **Run HaWoR on the leaderboard sets**, `python -m exp.leaderboard`, commit the tables.
4. Then Dyn-HaMR, then the three ACE variants (they share one hand stage: run it once, three camera stages).
5. **Grow the leaderboard sets** once two methods exist (more EgoDex tasks and episodes, more aria recordings);
   re-run every method on the new set.
6. **Studies**: the presence-threshold study needs no new GPU work in principle (the threshold is applied when the
   export is read), but today a different threshold gets a different job folder name and re-runs the job. Making
   the job folder depend only on the job recipe (not the read-time settings) would make that study free.
7. Notebooks under `tutorial/`, then the README's licence, citation and contact.

## Open questions for the owner

- Licence for this repo, and the authors/citation and contact for the README.
- Whether the first leaderboard sets are the ones to keep growing, or should be re-drawn (e.g. several
  episodes per task) before the other methods are run.
