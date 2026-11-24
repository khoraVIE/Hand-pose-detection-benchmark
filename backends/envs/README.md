# Backend envs

A pose model never runs in the core env: each one needs its own Python, CUDA and dependency pins. So every job
backend has a folder here that owns everything from "video in" to "export file out":

```
backends/envs/<backend>/
  setup_env.sh          builds the env under data/envs/<backend>/
  download_models.py    downloads the weights under data/models/<backend>/ (never committed)
  requirements.txt      the env's pinned dependencies
  run_job.sh            the job launcher: run_job.sh --video <clip.mp4> --out <dir>, writes <dir>/pose_export.npz
  job.py                the job: wraps the upstream pipeline, does not re-implement it
```

The upstream code of each method goes under `third_party/` as a submodule pinned to one commit, never edited; a
method whose upstream we patch is vendored there with each patch as its own commit.

`run.py` calls `run_job.sh` through the backend's adapter (`backends/<backend>.py`) on the current machine;
`--job-cmd` replaces that command, and `JOB_LAUNCHER` in `scripts/config.sh` prefixes it (`srun ...`, `docker run
...`) for every script, so nothing here assumes a scheduler.

## MINT

```bash
git submodule update --init third_party/wuji-ego-mint
bash backends/envs/mint/setup_env.sh                                   # env -> data/envs/mint (about 7 GB)
python backends/envs/mint/download_models.py --mano-source <folder>    # weights -> data/models/mint (4.6 GB)
```

`--mano-source` is a folder with `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` as plain-NumPy pickles. MANO is licensed
separately: register at [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/) and download it yourself
(`python backends/envs/mint/download_models.py --help` says more).

The job runs the pinned upstream unchanged: `mint_step2.yaml`, the whole video in 32-frame windows, chunked
cameras, the smooth hand mode, on a 518x378 copy of the clip. It refuses to run if the submodule is not at its pin
(checked with `git`, which the job machine needs on its PATH) or the checkpoint's checksum differs, so a result's
version tag always means the same model.

## HaWoR

```bash
git submodule update --init --recursive third_party/HaWoR
bash backends/envs/hawor/setup_env.sh                                  # env -> data/envs/hawor (about 6 GB, 30-40 min)
python backends/envs/hawor/download_models.py --mano-source <folder>   # weights -> data/models/hawor (5.4 GB)
```

`setup_env.sh` compiles two CUDA extensions, pytorch3d and HaWoR's masked DROID-SLAM, so it needs a CUDA 11
toolkit with `nvcc` (`CUDA_HOME`, default `/usr/local/cuda`) and a C++ compiler; DROID-SLAM is built from a copy
of the pinned source so the submodule stays clean, for sm 8.0 (A100) plus PTX that an H100 compiles at first
load. `--mano-source` is the same folder as for MINT (plain-NumPy MANO pickles): one copy serves both.

The job runs the pinned upstream's demo pipeline unchanged, at the clip's own size and with its focal length:
frames to JPEGs, WiLoR detection and tracking, HaWoR on 16-frame windows, masked DROID-SLAM over every frame
with Metric3D for the metric scale, then the infiller for the frames the model did not see. The weights live in
`data/models/hawor` in upstream's own layout, which is the job's working directory. Like MINT, it refuses to run
if the submodule is not at its pin or any weight's checksum differs.

## ACE-Ego-Hand (the three `ace_*` backends)

```bash
git submodule update --init third_party/ACE-Ego-Hand third_party/VideoX-Fun
bash backends/envs/ace/setup_env.sh                                    # env -> data/envs/ace (about 9 GB)
python backends/envs/ace/download_models.py --mano-source <folder>     # weights -> data/models/ace (24 GB)
```

ACE-Ego-Hand predicts both hands in camera space from the video alone: a Wan2.2 5B video diffusion backbone
(VideoX-Fun's code, pinned too) read at one block, a LoRA, and a projector that decodes MANO parameters, a
presence score and the camera-space translation through the clip's calibration (the calibrated checkpoint
`ace_ego_hand_k.pt`). Nothing is compiled. `download_models.py` fetches the Wan2.2 release (the 11 GB text encoder is
loaded once, on the CPU, to cache the fixed caption's embedding) and links `ckpt` and `cache` into the ACE checkout,
where upstream reads them by paths relative to its own root (both ignored by upstream's .gitignore).

The hand stage (`hands.py`) runs upstream's inference settings (tiled 22-latent windows, frames downscaled to 832 px
wide) in chunks of 405 frames, a multiple of upstream's 81-frame window stride, so the windows fall where a whole-clip
run would put them: upstream encodes the whole video at once, which does not fit for a 7,000-frame clip. The stage
runs once per clip, under the clip's shared `_stages` folder, and the three backends add their camera stage:

| Backend | Camera stage | Env | Metric scale |
|---|---|---|---|
| `ace_vipe` | ViPE's `default` pipeline without dense depth, the clip's calibration instead of GeoCalib's estimate | `vipe/` | ViPE's UniDepth keyframe prior |
| `ace_hawor` | HaWoR's camera (masked DROID-SLAM), read from the `hawor` backend's job next door, run first if missing | `hawor/` | Metric3D v2 (HaWoR's own) |
| `ace_lingbot` | LingBot-Map streaming inference, up to scale; Metric3D v2 depth on 24 frames sets the scale (HaWoR's alignment) | `lingbot/`, then `hawor/` | Metric3D v2 |

## ViPE (camera stage)

```bash
git submodule update --init third_party/vipe
bash backends/envs/vipe/setup_env.sh                 # CUDA 12.8 toolkit (conda) + env -> data/envs/vipe (12 GB, 20-30 min)
```

ViPE's CUDA extension needs a CUDA 12.8 toolkit that matches its torch build, so `setup_env.sh` creates one in a
conda env (`data/envs/vipe-cuda`) and compiles the extension from a copy of the pinned source for sm 8.0 and 9.0.
One upstream dependency, a withdrawn pre-release of `gtsam-develop`, is left out: only the long-sequence pose graph
(`pose_only_long`, not used here) imports it. The env records the checkout revision it was built from (`source-revision`), which the stage checks
against the pin. ViPE's weights (DROID, GeoCalib, SAM, DeAOT, GroundingDINO, UniDepth,
BERT) download at first use into `data/models/vipe`; the compute node needs network access once. Frames wider than
960 px are downscaled before SLAM (which works at about 512x384) because upstream keeps every frame in host memory.

## LingBot-Map (camera stage)

```bash
git submodule update --init third_party/lingbot-map
bash backends/envs/lingbot/setup_env.sh              # env -> data/envs/lingbot (about 7 GB)
python backends/envs/lingbot/download_models.py      # weights -> data/models/lingbot (4.3 GB)
```

Pure Python: attention runs through PyTorch (`use_sdpa`), not FlashInfer, so nothing is compiled. The env records the checkout revision it was built from, checked by the stage. The stage runs
upstream's streaming mode (8 scale frames, then one frame at a time with the KV cache, keyframes every
ceil(n / 320) frames so the cache stays within the training length). The model predicts the camera up to one global
scale and takes no intrinsics; `backends/envs/hawor/metric_scale.py` (Metric3D in the HaWoR env, with the clip's
calibration) fits that scale on 24 sampled frames with HaWoR's robust depth alignment.

## Dyn-HaMR

```bash
git submodule update --init third_party/Dyn-HaMR && git -C third_party/Dyn-HaMR submodule update --init third-party/hamer
bash backends/envs/dynhamr/setup_env.sh                                    # env -> data/envs/dynhamr (about 6 GB)
python backends/envs/dynhamr/download_models.py --mano-source <folder>     # weights -> data/models/dynhamr (6 GB)
```

Python 3.11, torch 2.0.1 + CUDA 11.8 (upstream's torch 1.13 has no Ampere/Hopper kernels for its extensions);
nothing is compiled because the camera comes from the ViPE stage, not upstream's DROID-SLAM. `download_models.py`
takes HaMeR's weights out of its 6 GB demo archive, copies WiLoR's detector (the same file HaWoR uses) and your
`MANO_RIGHT.pkl` (upstream mirrors it for the left hand), and links the folder into the checkout as `_DATA`.
Upstream loads biomechanical-constraint tables at import time whose loss weight its configuration sets to 0; the
script writes tables that bound nothing (see `write_bmc_tables`). The job runs upstream's HaMeR fork without its
renderings, then `run_opt.py` with upstream's `video_vipe` configuration and default optimisation settings; the
motion prior stage stays off. Upstream keeps a hand track only when it was detected on more than 60 frames, so a
hand seen briefly is dropped, and a clip fails when both are. `matplotlib<3.9`: upstream plots its losses with a
keyword that 3.9 renamed.

## Status

| Backend | Upstream | Pin | Env folder | Notes |
|---|---|---|---|---|
| `mint` | [wuji-technology/wuji-ego-mint](https://github.com/wuji-technology/wuji-ego-mint) | `1bd21e4` | [`mint/`](mint/) | Python 3.10, torch 2.8.0 + CUDA 12.8; a GPU with 24 GB; needs your own MANO files |
| `hawor` | [ThunderVVV/HaWoR](https://github.com/ThunderVVV/HaWoR) | `66c7d41` | [`hawor/`](hawor/) | Python 3.10, torch 2.0.1 + CUDA 11.8, two compiled CUDA extensions; a GPU with 24 GB and about 40 GB of RAM for a 4,000-frame clip; needs your own MANO files |
| `dynhamr` | [ZhengdiYu/Dyn-HaMR](https://github.com/ZhengdiYu/Dyn-HaMR) (+ its HaMeR fork) | `fa9cd74` (`2a5b8ee`) | [`dynhamr/`](dynhamr/) | Python 3.11, torch 2.0.1 + CUDA 11.8; the camera from the `vipe/` stage; a GPU with 24 GB; needs your own MANO file |
| `ace_vipe` | [ggxxii/ACE-Ego-Hand](https://github.com/ggxxii/ACE-Ego-Hand) + [aigc-apps/VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) + [nv-tlabs/vipe](https://github.com/nv-tlabs/vipe) | `59da83b`, `6f3fb60`, `ead2e00` | [`ace/`](ace/), [`vipe/`](vipe/) | Python 3.10, torch 2.5.1 + CUDA 12.1 (hands); Python 3.12, torch 2.9.0 + CUDA 12.8, one compiled extension (camera); a GPU with 24 GB; needs your own MANO files |
| `ace_hawor` | ACE-Ego-Hand + HaWoR's camera stage | `59da83b`, `6f3fb60`, `66c7d41` | [`ace/`](ace/), [`hawor/`](hawor/) | the ACE and HaWoR envs |
| `ace_lingbot` | ACE-Ego-Hand + [robbyant/lingbot-map](https://github.com/robbyant/lingbot-map) | `59da83b`, `6f3fb60`, `b9dd1b1` | [`ace/`](ace/), [`lingbot/`](lingbot/) | the ACE env; Python 3.11, torch 2.8.0 + CUDA 12.8 (camera); Metric3D from the HaWoR env for the scale |
