# Khora Pose Detection Research

A study of **egocentric hand and camera pose estimation**: given a first-person video, where is the camera and
where are both hands, in 3D, on every frame?

This repo puts published methods behind one interface, runs them on public egocentric clips that come with device
ground truth, and scores them all with the same metrics. It is built so that swapping a model or a dataset is one
file:

- a **backend** (`backends/<name>.py`) turns a clip into the canonical pose format,
- a **dataset** (`data_provider/<name>.py`) turns its own storage into clips and ground truth,
- everything else (`run.py`, the metrics, the leaderboard) only knows those two interfaces.

> **Status: work in progress.** The pose format, both datasets, the metrics and all six backends are in place and
> benchmarked on 200 episodes per dataset. See [Roadmap](#roadmap) for what comes next.

## Leaderboard

One row per method, on a fixed clip set per dataset (the `leaderboard` sets in
[`data_provider/manifest.yaml`](data_provider/manifest.yaml)). Lower is better except *Hands scored*. The tables
are generated from [`results/leaderboard.csv`](results/leaderboard.csv) by `python -m exp.leaderboard`; do not
edit them by hand.

<!-- leaderboard:start -->
**egodex**

| Method | Version | Clips | PA-MPJPE mm | RA-MPJPE mm | Cam rot deg | Cam RPE 1 s m | Hands scored | GPU-h / video-h | GPU |
|---|---|---|---|---|---|---|---|---|---|
| `mint` | `v1-1bd21e4-w32-smooth-p0p6-r378x518` | 200 | **10.7** 🏆 | **22.6** 🏆 | 0.80 | **0.006** 🏆 | 0.994 | 2.75 | NVIDIA A100-SXM4-40GB + NVIDIA H100 80GB HBM3 |
| `hawor` | `v1-66c7d41-fill0p3` | 198 | 11.7 | 27.4 | 0.42 | 0.014 | 0.996 | 17.97 | NVIDIA A100-SXM4-40GB |
| `dynhamr` | `v1-fa9cd74-2a5b8ee-vipe-fill0p3` | 200 | 13.1 | 31.5 | **0.29** 🏆 | 0.017 | **0.998** 🏆 | 32.86 | NVIDIA A100-SXM4-40GB |
| `ace_vipe` | `v1-k-59da83b-tiled-w832-vipe-p0p5` | 200 | 11.2 | 23.1 | **0.29** 🏆 | 0.007 | 0.994 | 7.47 | NVIDIA A100-SXM4-40GB |
| `ace_hawor` | `v1-k-59da83b-tiled-w832-hawor-p0p5` | 198 | 11.2 | 23.1 | 0.42 | 0.014 | 0.994 | 1.41 | NVIDIA A100-SXM4-40GB |
| `ace_lingbot` | `v1-k-59da83b-tiled-w832-lingbot-p0p5` | 200 | 11.2 | 23.1 | 0.81 | 0.009 | 0.994 | 9.77 | NVIDIA A100-SXM4-40GB |

**egoverse_aria**

| Method | Version | Clips | PA-MPJPE mm | RA-MPJPE mm | Cam rot deg | Cam RPE 1 s m | Hands scored | GPU-h / video-h | GPU |
|---|---|---|---|---|---|---|---|---|---|
| `mint` | `v1-1bd21e4-w32-smooth-p0p6-r378x518` | 200 | **9.0** 🏆 | **23.9** 🏆 | 11.71 | 0.028 | 0.931 | 2.08 | NVIDIA A100-SXM4-40GB + NVIDIA H100 80GB HBM3 |
| `hawor` | `v1-66c7d41-fill0p3` | 199 | 13.3 | 59.4 | 5.64 | 0.071 | 0.807 | 6.49 | NVIDIA A100-SXM4-40GB |
| `dynhamr` | `v1-fa9cd74-2a5b8ee-vipe-fill0p3` | 199 | 12.0 | 49.2 | 8.23 | 0.164 | **0.978** 🏆 | 8.21 | NVIDIA A100-SXM4-40GB |
| `ace_vipe` | `v1-k-59da83b-tiled-w832-vipe-p0p5` | 200 | 9.8 | 24.0 | 8.19 | **0.025** 🏆 | 0.930 | 5.23 | NVIDIA A100-SXM4-40GB |
| `ace_hawor` | `v1-k-59da83b-tiled-w832-hawor-p0p5` | 199 | 9.8 | 24.0 | 5.64 | 0.071 | 0.930 | 0.37 | NVIDIA A100-SXM4-40GB |
| `ace_lingbot` | `v1-k-59da83b-tiled-w832-lingbot-p0p5` | 200 | 9.8 | 24.0 | **1.33** 🏆 | 0.027 | 0.930 | 5.90 | NVIDIA A100-SXM4-40GB |
<!-- leaderboard:end -->

The same numbers as pictures, with every clip behind each mean (`python -m exp.figures`):

![Leaderboard on EgoDex](results/figures/leaderboard_egodex.png)

![Leaderboard on EgoVerse aria](results/figures/leaderboard_egoverse_aria.png)

**How much data is behind these numbers.** 200 episodes per dataset, fixed in
[`data_provider/manifest.yaml`](data_provider/manifest.yaml) with the rule that picked them. Every method runs on the
same clips, and a change to a set resets every row. The episodes are also on the team's Hugging Face dataset, with
their lists (see [`data_provider/README.md`](data_provider/README.md#download)).

| Dataset | Leaderboard set | Frames | Video | Drawn from |
|---|---|---|---|---|
| `egodex` | the first four test episodes of each of the 52 tasks, skipping episodes under 3 s, plus two to make 200 | 106,577 | 59 min | the 1,089 episodes of the test split's 52 tasks |
| `egoverse_aria` | 200 episodes spread evenly over the release in date order, none over 10,000 frames (5.5 min) | 873,487 | 8.1 h | the 2,576 Project Aria episodes of the release on 2026-11-25 |

The first, smaller sets (20 EgoDex and 5 aria episodes) are kept as the `pilot` sets.

How to read it:

- **PA-MPJPE** is hand shape only; **RA-MPJPE** adds hand orientation; the camera columns compare trajectories.
  Definitions are under [Metrics](#metrics).
- **Hands scored** is the share of frames where the ground truth has a hand and the method predicted one. A method
  that drops hard frames scores better on the frames it keeps, so read the error columns together with it.
- **GPU-h / video-h** is wall time on one GPU per hour of video, on the GPU named in the last column. Each clip is
  its own job, so it includes loading the model (which dominates on clips of a few seconds), and runs share
  cluster nodes with other work: it is a cost estimate, not a controlled speed ranking.
- On EgoDex, absolute hand positions are indicative only (see the caveat under [Metrics](#metrics)).
- A method that fails on a clip is scored on the others, and the Clips column shows how many it scored. The
  failures are upstream behaviour, and the job reports them.
  - `hawor` and `ace_hawor` miss the two EgoDex `play_piano` clips (ep000, ep001). The camera barely moves, so
    DROID-SLAM keeps too few keyframes and its final bundle adjustment fails.
  - Both also miss one aria clip of 9,711 frames (`2026-01-03-13-02-54`), where DROID-SLAM runs out of its
    512-keyframe buffer.
  - `dynhamr` misses one aria clip (`2025-12-17-19-51-37`): its loss turns NaN and upstream stops the run.
- On aria every camera stage except LingBot-Map loses the camera on some clips (rotation error above 20°), and the
  camera columns average over those failures. The median rotation error is much lower for all but MINT.

  | Camera | Aria clips lost | Median rotation error |
  |---|---|---|
  | MINT | 34 of 200 | 6.3° |
  | ViPE (`ace_vipe`, `dynhamr`) | 34 of 200 | 0.24° |
  | HaWoR's DROID-SLAM (`hawor`, `ace_hawor`) | 22 of 199 | 0.30° |
  | LingBot-Map (`ace_lingbot`) | 1 of 200 | 0.69° |

  On EgoDex no camera stage goes above 7° on any clip.
- The three `ace_*` rows share one hand stage (ACE-Ego-Hand, camera-space hands) and differ only in the camera that
  puts them in the world. Their PA-MPJPE and RA-MPJPE are therefore the same by construction, and the camera columns
  compare the camera stages. Their GPU cost counts only what each run computed: a clip's hand stage is paid once, by
  whichever `ace_*` run came first, and HaWoR's camera is paid by the `hawor` row.
- ACE-Ego-Hand's absolute hand placement is the best of the six on aria (camera-space MPJPE 65 mm, detection mAP
  0.73) and the worst on EgoDex (220 mm, mAP 0.02). On EgoDex its hands sit far too deep, although they project onto
  the model's own 2D predictions. This is the model's reading of the Vision Pro footage (wide field of view, hands at
  the bottom edge of the frame), not a conversion error.
- HaWoR's infiller writes 57 % of the aria hand frames, because the hands are often out of the Aria's view, and those
  frames are poor. This is most of its aria RA-MPJPE; the [HaWoR studies](results/hawor/studies.md) hold the numbers.
- `dynhamr` optimises a global scale on ViPE's camera translation together with the hands. That scale comes out
  negative on 95 of the 200 EgoDex clips and 65 of the 199 aria clips, which flips the camera path (compare its RPE
  with `ace_vipe`, the same camera unscaled). On 32 aria clips the optimisation diverges (camera-space hand error
  above 1 m); without them its aria RA-MPJPE is 40.1 mm instead of 49.2 mm. Its cost is the per-clip optimisation
  (300 L-BFGS iterations over the whole clip), not the per-frame model.

### Studies

Smaller questions answered on the way, each with its own table, kept per backend under `results/<backend>/`
(`studies.md`, or a notebook when the study has code):

- [`results/mint/studies.md`](results/mint/studies.md): the presence threshold, the focal correction.
- [`results/hawor/studies.md`](results/hawor/studies.md): the infilled frames, the SLAM keyframe buffer.
- [`results/ace/studies.md`](results/ace/studies.md): the camera stage (the three leaderboard rows), the presence threshold.
- [`results/dynhamr/studies.md`](results/dynhamr/studies.md): the interpolated frames.

## Methods

| `--backend` | Hands | Camera | Metric scale from | Adapter | Env | Verified on a GPU |
|---|---|---|---|---|---|---|
| `mint` | MINT (hands and camera from one model) | MINT | the model | ✅ | ✅ | ✅ H100 |
| `hawor` | HaWoR, with WiLoR detection and motion infilling | masked DROID-SLAM | Metric3D | ✅ | ✅ | ✅ A100 |
| `dynhamr` | HaMeR per frame (WiLoR's detector), then Dyn-HaMR's optimisation over the clip | ViPE, rescaled by the optimisation | ViPE | ✅ | ✅ | ⬜ |
| `ace_vipe` | ACE-Ego-Hand | ViPE | ViPE | ✅ | ✅ | ✅ A100 |
| `ace_hawor` | ACE-Ego-Hand | HaWoR's camera stage (masked DROID-SLAM) | Metric3D | ✅ | ✅ | ✅ A100 |
| `ace_lingbot` | ACE-Ego-Hand | LingBot-Map | Metric3D depth on 24 frames | ✅ | ✅ | ✅ A100 |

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
results/                  leaderboard.csv and <backend>/studies.md (committed);
                          per run <tag>/<dataset>/<clip set>.csv|json (local only)
tests/                    unit tests (no data, no GPU); `pytest -m integration` for the data checks
```

Not in git: `data/` (datasets, weights, envs) and `out/` (predictions, job files).

## Roadmap

| Step | State |
|---|---|
| Skeleton: pose format, backend and dataset interfaces, `run.py --dry-run` | ✅ done |
| Datasets: EgoDex, EgoVerse aria, smoke clip sets | ✅ done |
| Metrics, checked against our earlier MINT evaluation on the EgoDex smoke clips | ✅ done |
| MINT: adapter | ✅ done |
| MINT: env, weights, job (`backends/envs/mint/`), upstream as a pinned submodule; quick test run on an H100 | ✅ done |
| HaWoR: adapter, env, weights, job (`backends/envs/hawor/`), upstream as a pinned submodule; smoke run on an A100 | ✅ done |
| ACE-Ego-Hand (three camera variants), Dyn-HaMR: adapters, envs, jobs (`backends/envs/ace`, `vipe`, `lingbot`, `dynhamr`); upstream as pinned submodules | ✅ done |
| The first clip sets, now the `pilot` sets (20 EgoDex episodes, 5 aria episodes) | ✅ done |
| Leaderboard runs: MINT, HaWoR | ✅ done |
| Leaderboard runs: Dyn-HaMR, the three ACE-Ego-Hand variants, on the same clips | ✅ done |
| The `leaderboard` sets: 200 EgoDex and 200 aria episodes, every method run on them | ✅ done |
| Studies: MINT presence threshold and focal correction, HaWoR infilled frames, ACE presence threshold, Dyn-HaMR interpolated frames | ✅ done (`results/<backend>/studies.md`) |
| Studies: HaWoR SLAM keyframe buffer (a new run) | ⬜ todo |
| `tutorial/` notebooks: read the results, add your own backend, MINT tuning | ⬜ todo |
| Licence, and a licence table for the upstream methods | ⬜ todo |

## References

The methods, components and datasets this study compares:

- **MINT** — Zhu et al., *MINT: A Unified Model for World-Space Camera and Hand Motion Estimation from Scalable
  Egocentric Pipeline Supervision*, 2026. [arXiv:2609.04958](https://arxiv.org/abs/2609.04958) ·
  [code](https://github.com/wuji-technology/wuji-ego-mint)
- **HaWoR** — Zhang, Deng, Ma, Potamias, *HaWoR: World-Space Hand Motion Reconstruction from Egocentric Videos*,
  CVPR 2025. [arXiv:2501.02973](https://arxiv.org/abs/2501.02973) · [code](https://github.com/ThunderVVV/HaWoR)
- **Dyn-HaMR** — Yu, Zafeiriou, Birdal, *Dyn-HaMR: Recovering 4D Interacting Hand Motion from a Dynamic Camera*,
  CVPR 2025. [arXiv:2412.12861](https://arxiv.org/abs/2412.12861) · [code](https://github.com/ZhengdiYu/Dyn-HaMR)
- **ACE-Ego-Hand** — *ACE-Ego-Hand: Repurposing Video Diffusion Models for Occlusion-Robust Egocentric 3D Hand
  Motion Recovery*, 2026. [arXiv:2608.20308](https://arxiv.org/abs/2608.20308) ·
  [code](https://github.com/ggxxii/ACE-Ego-Hand)
- **HaMeR** — Pavlakos, Shan, Radosavovic, Kanazawa, Fouhey, Malik, *Reconstructing Hands in 3D with Transformers*,
  CVPR 2024. [arXiv:2312.05251](https://arxiv.org/abs/2312.05251) · [code](https://github.com/geopavlakos/hamer)
  (Dyn-HaMR's per-frame hands, through its fork)
- **WiLoR** — Potamias, Zhang, Deng, Zafeiriou, *WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild*,
  CVPR 2025. [arXiv:2409.12259](https://arxiv.org/abs/2409.12259) · [code](https://github.com/rolpotamias/WiLoR)
  (the hand detector HaWoR and Dyn-HaMR use)
- **Metric3D v2** — Hu, Yin et al., *Metric3D v2: A Versatile Monocular Geometric Foundation Model for Zero-shot
  Metric Depth and Surface Normal Estimation*, TPAMI 2024. [arXiv:2404.15506](https://arxiv.org/abs/2404.15506) ·
  [code](https://github.com/YvanYin/Metric3D) (the metric scale of HaWoR's and LingBot-Map's cameras)
- **ViPE** — Huang et al., *ViPE: Video Pose Engine for 3D Geometric Perception*, 2025.
  [arXiv:2508.10934](https://arxiv.org/abs/2508.10934) · [code](https://github.com/nv-tlabs/vipe)
- **LingBot-Map** — Robbyant Team, *LingBot-Map: Geometric Context Transformer for Streaming 3D Reconstruction*,
  2026. [arXiv:2604.14141](https://arxiv.org/abs/2604.14141) · [code](https://github.com/Robbyant/lingbot-map)
- **EgoDex** — Hoque, Huang, Yoon, Sivapurapu, Zhang, *EgoDex: Learning Dexterous Manipulation from Large-Scale
  Egocentric Video*, ICLR 2026. [arXiv:2505.11709](https://arxiv.org/abs/2505.11709) ·
  [data](https://github.com/apple/ml-egodex)
- **EgoVerse** — Punamiya, Kareer et al., *EgoVerse: An Egocentric Human Dataset for Robot Learning from Around
  the World*, RSS 2026. [arXiv:2604.07607](https://arxiv.org/abs/2604.07607) ·
  [code](https://github.com/GaTech-RL2/EgoVerse)
- **MANO** — Romero, Tzionas, Black, *Embodied Hands: Modeling and Capturing Hands and Bodies Together*,
  SIGGRAPH Asia 2017. [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/)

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
