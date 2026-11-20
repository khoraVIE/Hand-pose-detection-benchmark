# Khora Pose Detection Research

A study of **egocentric hand and camera pose estimation**: given a first-person video, where is the camera and
where are both hands, in 3D, on every frame?

This repo puts published methods behind one interface, runs them on public egocentric clips that come with device
ground truth, and scores them all with the same metrics. It is built so that swapping a model or a dataset is one
file:

- a **backend** (`backends/<name>.py`) turns a clip into the canonical pose format,
- a **dataset** (`data_provider/<name>.py`) turns its own storage into clips and ground truth,
- everything else (`run.py`, the metrics, the leaderboard) only knows those two interfaces.

> **Status: work in progress.** The pose format, the two datasets, the metrics and the first backend (MINT) are in
> place and tested. The other backends and the benchmark runs are not: every `TODO` below is a result still to be
> produced. See [Roadmap](#roadmap).

## Leaderboard

One row per method, on a fixed clip set per dataset (the `leaderboard` sets in
[`data_provider/manifest.yaml`](data_provider/manifest.yaml)). Lower is better except *Hands scored*. The tables
are generated from [`results/leaderboard.csv`](results/leaderboard.csv) by `python -m exp.leaderboard`; do not
edit them by hand.

<!-- leaderboard:start -->
**egodex**

| Method | Version | Clips | PA-MPJPE mm | RA-MPJPE mm | Cam rot deg | Cam RPE 1 s m | Hands scored | GPU-h / video-h | GPU |
|---|---|---|---|---|---|---|---|---|---|
| `mint` | `v1-1bd21e4-w32-smooth-p0p6-r378x518` | 20 | 10.4 | 22.1 | 0.69 | 0.006 | 0.990 | 3.37 | NVIDIA H100 80GB HBM3 |
| `hawor` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| `dynhamr` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| `ace_vipe` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| `ace_hawor` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| `ace_lingbot` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

**egoverse_aria**

| Method | Version | Clips | PA-MPJPE mm | RA-MPJPE mm | Cam rot deg | Cam RPE 1 s m | Hands scored | GPU-h / video-h | GPU |
|---|---|---|---|---|---|---|---|---|---|
| `mint` | `v1-1bd21e4-w32-smooth-p0p6-r378x518` | 5 | 8.8 | 22.3 | 14.23 | 0.033 | 0.967 | 2.29 | NVIDIA H100 80GB HBM3 |
| `hawor` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| `dynhamr` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| `ace_vipe` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| `ace_hawor` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| `ace_lingbot` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- leaderboard:end -->

How to read it:

- **PA-MPJPE** is hand shape only; **RA-MPJPE** adds hand orientation; the camera columns compare trajectories.
  Definitions are under [Metrics](#metrics).
- **Hands scored** is the share of frames where the ground truth has a hand and the method predicted one. A method
  that drops hard frames scores better on the frames it keeps, so read the error columns together with it.
- **GPU-h / video-h** is wall time on one GPU per hour of video, on the GPU named in the last column. Each clip is
  its own job, so it includes loading the model (which dominates on clips of a few seconds), and runs share
  cluster nodes with other work: it is a cost estimate, not a controlled speed ranking.
- On EgoDex, absolute hand positions are indicative only (see the caveat under [Metrics](#metrics)).

### Studies

Smaller questions answered on the way, each with its own table.

**MINT presence threshold** (a hand is kept on a frame when the model's presence score is at least the threshold;
`--opt presence_threshold=<t>`):

| Threshold | Dataset | Clips | PA-MPJPE mm | RA-MPJPE mm | Hands scored | Hand detection mAP |
|---|---|---|---|---|---|---|
| 0.2 | TODO | TODO | TODO | TODO | TODO | TODO |
| 0.5 | TODO | TODO | TODO | TODO | TODO | TODO |
| 0.6 (default) | TODO | TODO | TODO | TODO | TODO | TODO |

**MINT focal correction** (use the clip's calibrated focal length instead of the predicted one;
`--opt focal_correction=true`):

| Setting | Dataset | Clips | Camera-space MPJPE mm | PA-MPJPE mm | Clips improved / regressed |
|---|---|---|---|---|---|
| off (default) | TODO | TODO | TODO | TODO | – |
| on | TODO | TODO | TODO | TODO | TODO |

## Methods

| `--backend` | Hands | Camera | Metric scale from | Adapter | Env | Verified on a GPU |
|---|---|---|---|---|---|---|
| `mint` | MINT (hands and camera from one model) | MINT | the model | done | done | done (H100) |
| `hawor` | HaWoR, with WiLoR detection and motion infilling | masked DROID-SLAM | Metric3D | TODO | TODO | TODO |
| `dynhamr` | HaMeR / WiLoR, then Dyn-HaMR optimisation | ViPE | ViPE | TODO | TODO | TODO |
| `ace_vipe` | ACE-Ego-Hand | ViPE | ViPE | TODO | TODO | TODO |
| `ace_hawor` | ACE-Ego-Hand | HaWoR's DROID-SLAM camera stage | Metric3D | TODO | TODO | TODO |
| `ace_lingbot` | ACE-Ego-Hand | LingBot-Map | sparse Metric3D depth alignment | TODO | TODO | TODO |

Upstream repos and pinned commits are in [`backends/envs/README.md`](backends/envs/README.md).

## Datasets

| `--dataset` | Source | Ground truth | Scored |
|---|---|---|---|
| `egodex` | EgoDex test split (Apple Vision Pro, 1080p) | ARKit camera pose + 25 joints per hand | camera and hands |
| `egoverse_aria` | EgoVerse, Project Aria episodes (640x480) | Aria MPS camera pose + 21 landmarks per hand | camera and hands (no thumb base joint) |

Download steps and how to add a dataset: [`data_provider/README.md`](data_provider/README.md).

## Getting started

### 1. Installation

The core env runs everything except the models (Python 3.11+):

```bash
pip install -r requirements.txt
```

Each backend runs in its own env, built by its setup script under `backends/envs/<backend>/`
([`backends/envs/README.md`](backends/envs/README.md)). For MINT:

```bash
git submodule update --init third_party/wuji-ego-mint
bash backends/envs/mint/setup_env.sh
python backends/envs/mint/download_models.py --mano-source <folder with your MANO_LEFT.pkl and MANO_RIGHT.pkl>
```

`ffmpeg` must be on `PATH` for backends that need a resized video (MINT does).

### 2. Prepare data

Download the clips of the `smoke` sets (two short clips per dataset) under `data/`, following
[`data_provider/README.md`](data_provider/README.md), then check them:

```bash
pytest -m integration -k smoke_clips
```

### 3. Quick test

See what a run would do, without data, env or GPU:

```bash
python run.py --backend mint --dataset egodex --clips smoke --dry-run
```

Then run it for real (two short clips, a few minutes including the model load), and check the numbers against
ours:

```bash
bash scripts/egodex/mint.sh
pytest -m integration
```

The job runs on the GPU of the current machine. On a cluster or in a container, say how to reach a GPU once in
[`scripts/config.sh`](scripts/config.sh) (or a personal, uncommitted `scripts/config.local.sh`), for example
`JOB_LAUNCHER="srun --gres=gpu:1"`; every script then uses it.

### 4. Evaluate

Every script under `scripts/<dataset>/<backend>.sh` does the first two of these steps:

```bash
python run.py --backend mint --dataset egodex --clips leaderboard        # predictions -> out/mint/egodex/
python -m exp.evaluate --tag mint --dataset egodex --clips leaderboard   # metrics -> results/mint/egodex/
python -m exp.leaderboard                                                # results/leaderboard.csv + the tables above
```

- `--clips` takes a clip set of `data_provider/manifest.yaml` (`smoke`, `leaderboard`), `all`, or clip ids.
- `--opt key=value` passes a setting to the backend; give such a variant its own `--tag` so it gets its own
  predictions, results and leaderboard row: `--tag mint_p02 --opt presence_threshold=0.2`.
- `--job-cmd` replaces the backend's launcher command, for example
  `--job-cmd "srun --gres=gpu:1 backends/envs/mint/run_job.sh"`; the scripts build it from `JOB_LAUNCHER` in
  `scripts/config.sh`.

### 5. Develop your own model

- Add `backends/<name>.py`: a class with a `name`, a `version` and a `run(clip, dataset, work_dir)` that returns a
  `ClipPose` ([`pose_format.py`](pose_format.py)). If your model runs as a command in its own env, start from
  [`backends/mint.py`](backends/mint.py): subclass `JobBackend`, point `default_cmd` at your launcher and write
  `read_export`. Register the class in [`backends/__init__.py`](backends/__init__.py).
- Add `scripts/<dataset>/<name>.sh` (copy `scripts/egodex/mint.sh` and change `BACKEND`), run it, and your row
  appears in the leaderboard.

Reading order for the code: `scripts/egodex/mint.sh` → `run.py` → `backends/base.py` → `backends/mint.py` →
`data_provider/base.py` → `exp/evaluate.py` → `utils/metrics.py`.

## Pose format

The one contract between backends and metrics ([`pose_format.py`](pose_format.py)), saved as one `.npz` per clip.
Per frame:

- `camera_to_world`: 4x4, OpenCV camera axes (x right, y down, z forward);
- `left` / `right`: 21 hand joints in the world frame, metres, MANO-21 order (wrist, then thumb to pinky, palm
  out), with a confidence in [0, 1];
- a hand that is not tracked on a frame is NaN with confidence 0; camera poses are never NaN.

The world frame is the method's own. No prediction is fitted to ground truth at inference; the metrics do the
alignments they state.

## Metrics

All metrics are unfiltered: every frame where the ground truth has the hand (or camera) and the method made a
prediction counts ([`utils/metrics.py`](utils/metrics.py)).

| Metric | Meaning |
|---|---|
| `hand_pa_mpjpe_mm` | per-frame Procrustes-aligned joint error: hand shape only |
| `hand_ra_mpjpe_mm` | wrist-relative joint error in camera space: shape + orientation |
| `hand_cam_mpjpe_mm` | absolute camera-space joint error: needs correct placement and metric scale |
| `hand_ga_mpjpe_mm` | world-frame joint error after aligning the camera trajectories |
| `hand_frames_scored` | share of frames with ground truth and a prediction for at least one hand |
| `hand_gt_visible`, `*_vis_mm` | share of scored frames whose ground-truth wrist projects into the image, and the hand metrics on those frames only |
| `hand_det_map` | hand detection AP at IoU 0.5: predicted hands as image boxes against the device's |
| `cam_rot_err_deg` | mean camera rotation error after a rigid alignment of the trajectories |
| `cam_ate_m` / `cam_ate_scaled_m` | camera translation RMSE after rigid / similarity alignment |
| `cam_rpe_1s_m` | mean error of 1 s relative camera translations (drift; no alignment) |
| `cam_path_len_pred_m` vs `cam_path_len_gt_m` | metric-scale check (ratio near 1 = scale right); `cam_scale` is the fitted scale |

**EgoDex caveat.** Apple's EgoDex notes say 2D reprojections of the ARKit joints "may not exactly match the hand
joints in the video", because the RGB is synthesised from several headset cameras. So `hand_cam_mpjpe`,
`hand_ga_mpjpe` and the visibility split are indicative only on EgoDex; PA and RA are the reliable hand numbers
there, and the camera metrics are unaffected.

## Project structure

```
run.py                    python run.py --backend <name> --dataset <name> --clips <set>: predictions
pose_format.py            the canonical pose format every backend writes
backends/
  __init__.py             name -> class (the --backend flag)
  base.py                 Pose4DBackend (the interface) and JobBackend (stage the video, run a job, read its export)
  mint.py                 the reference backend
  envs/<backend>/         per backend: env setup, weight download, job launcher
third_party/              the upstream methods, as submodules pinned to one commit
data_provider/
  __init__.py             name -> class (the --dataset flag)
  base.py                 Clip, GroundTruth, Dataset (the interface)
  egodex.py  egoverse.py  the two datasets
  manifest.yaml           dataset folders and clip sets
exp/
  evaluate.py             score a run: per-clip CSV + summary JSON
  leaderboard.py          summaries -> results/leaderboard.csv + the README tables
utils/
  metrics.py  alignment.py  joints.py
scripts/
  config.sh               data folder, default clip set, how jobs reach a GPU (config.local.sh: personal, not in git)
  <dataset>/<backend>.sh  run + evaluate, one per pair
results/                  leaderboard.csv (committed); per run <tag>/<dataset>/<clip set>.csv|json (local only)
tests/                    unit tests (no data, no GPU); `pytest -m integration` for the data checks
```

Not in git: `data/` (datasets, weights, envs) and `out/` (predictions, job files).

## Roadmap

| Step | State |
|---|---|
| Skeleton: pose format, backend and dataset interfaces, `run.py --dry-run` | done |
| Datasets: EgoDex, EgoVerse aria, smoke clip sets | done |
| Metrics, checked against our earlier MINT evaluation on the EgoDex smoke clips | done |
| MINT: adapter | done |
| MINT: env, weights, job (`backends/envs/mint/`), upstream as a pinned submodule; quick test run on an H100 | done |
| HaWoR, ACE-Ego-Hand (three camera variants), Dyn-HaMR: adapters and envs | TODO |
| The `leaderboard` clip sets | TODO |
| Leaderboard runs, all methods on the same clips | TODO |
| Studies: MINT presence threshold, MINT focal correction | TODO |
| `tutorial/` notebooks: read the results, add your own backend, MINT tuning | TODO |
| Licence, and a licence table for the upstream methods | TODO |

## Citation

TODO

## Contact

TODO

## Acknowledgement

This study stands on the work of the methods and datasets it compares:
[MINT](https://github.com/wuji-technology/wuji-ego-mint), [HaWoR](https://github.com/ThunderVVV/HaWoR),
[Dyn-HaMR](https://github.com/ZhengdiYu/Dyn-HaMR), [ACE-Ego-Hand](https://github.com/ggxxii/ACE-Ego-Hand),
[ViPE](https://github.com/nv-tlabs/vipe), [LingBot-Map](https://github.com/robbyant/lingbot-map),
[EgoDex](https://github.com/apple-aiml-research/ml-egodex) and [EgoVerse](https://github.com/GaTech-RL2/EgoVerse).
The repo layout follows [Time-Series-Library](https://github.com/thuml/Time-Series-Library).
