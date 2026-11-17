# Backend envs

A pose model never runs in the core env: each one needs its own Python, CUDA and dependency pins. So every job
backend has a folder here that owns everything from "video in" to "export file out":

```
backends/envs/<backend>/
  setup_env.sh          builds the env under data/envs/<backend>/
  download_models.sh    downloads the weights under data/models/<backend>/ (never committed)
  requirements.txt      the env's pinned dependencies
  run_job.sh            the job launcher: run_job.sh --video <clip.mp4> --out <dir>, writes <dir>/pose_export.npz
  job.py                the job: wraps the upstream pipeline, does not re-implement it
```

The upstream code of each method goes under `third_party/` as a submodule pinned to one commit, never edited; a
method whose upstream we patch is vendored there with each patch as its own commit.

`run.py` calls `run_job.sh` through the backend's adapter (`backends/<backend>.py`); `--job-cmd` wraps it, for
example in `srun`.

## Status

| Backend | Upstream | Pin | Env folder | Notes |
|---|---|---|---|---|
| `mint` | [wuji-technology/wuji-ego-mint](https://github.com/wuji-technology/wuji-ego-mint) | `1bd21e4` | TODO | adapter ported (`backends/mint.py`) |
| `hawor` | [ThunderVVV/HaWoR](https://github.com/ThunderVVV/HaWoR) | TODO | TODO | |
| `dynhamr` | [ZhengdiYu/Dyn-HaMR](https://github.com/ZhengdiYu/Dyn-HaMR) + [nv-tlabs/vipe](https://github.com/nv-tlabs/vipe) | TODO | TODO | vendored with patches |
| `ace_vipe` | [ggxxii/ACE-Ego-Hand](https://github.com/ggxxii/ACE-Ego-Hand) + [aigc-apps/VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) + ViPE | `59da83b`, `6f3fb60` | TODO | the three `ace_*` backends share one hand stage |
| `ace_hawor` | ACE-Ego-Hand + HaWoR's camera stage | `59da83b` | TODO | |
| `ace_lingbot` | ACE-Ego-Hand + [robbyant/lingbot-map](https://github.com/robbyant/lingbot-map) | `59da83b`, `b9dd1b1` | TODO | |
