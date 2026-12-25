<h1 align="center">Hand Pose Detection Benchmark</h1>

<p align="center">
  <b>Where is the camera, and where are both hands, in 3D, on every frame of a first-person video?</b><br>
  Six published methods, run on the same 400 egocentric clips and scored the same way.
</p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <img alt="6 methods" src="https://img.shields.io/badge/methods-6-2a9d8f">
  <img alt="400 clips, 9 hours of video" src="https://img.shields.io/badge/clips-400%20(9%20h)-e9a11a">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-lightgrey"></a>
  <a href="#leaderboard"><img alt="Leaderboard" src="https://img.shields.io/badge/%F0%9F%8F%86-leaderboard-d97757"></a>
</p>

<p align="center">
  <img alt="The input video, the device's own hand tracking, and four methods' hands on an EgoDex clip" src="results/figures/demo_egodex.gif" width="760">
</p>

<p align="center"><sub>
  An EgoDex clip (pouring a drink). Top left is the input video; the other panels draw each method's 3D hands, seen through its own camera.<br>
  Ground truth is the Apple Vision Pro's hand tracking. The three ACE-Ego-Hand rows share their hands, so one panel shows them.<br>
  Made with <code>python -m exp.demo</code>; also as an <a href="results/figures/demo_egodex.mp4">mp4</a>.
</sub></p>

## What it does

- **Compares six methods**: MINT, HaWoR, Dyn-HaMR and three versions of ACE-Ego-Hand.
- **Uses real device tracking as ground truth**: 200 EgoDex clips (Apple Vision Pro) and 200 EgoVerse clips
  (Project Aria), 9 hours of video in total.
- **Scores hands and camera**: hand shape, hand orientation, camera rotation, drift, coverage and GPU cost.
- **Keeps one interface for everything**: a method or a dataset is one Python file, and every method writes the
  same [pose format](#pose-format).
- **Lets you add your own method**: write one class, run it, and its row appears in the leaderboard.

## Key findings

| | Question | Answer |
|---|---|---|
| ✋ | **Best hands** | **MINT.** It has the lowest hand error on both datasets and is among the cheapest to run. ACE-Ego-Hand is close behind. |
| 🎥 | **Best camera** | **LingBot-Map** (the `ace_lingbot` row). On Aria it loses the camera on 1 clip in 200. The other camera trackers lose it on 11 to 17 % of the Aria clips. |

## Leaderboard

One row per method. Lower is better, except *Hands scored*. 🏆 marks the best value in each column.

<!-- leaderboard:start -->
**egodex**

| Method | Clips | PA-MPJPE mm | RA-MPJPE mm | Cam rot deg | Cam RPE 1 s m | Hands scored | GPU-h / video-h |
|---|---|---|---|---|---|---|---|
| `mint` | 200 | **10.7** 🏆 | **22.6** 🏆 | 0.80 | **0.006** 🏆 | 0.994 | 2.69 |
| `hawor` | 198 | 11.7 | 27.4 | 0.42 | 0.014 | 0.996 | 17.97 |
| `dynhamr` | 200 | 13.1 | 31.5 | **0.29** 🏆 | 0.017 | **0.998** 🏆 | 32.86 |
| `ace_vipe` | 200 | 11.2 | 23.1 | **0.29** 🏆 | 0.007 | 0.994 | 7.47 |
| `ace_hawor` | 198 | 11.2 | 23.1 | 0.42 | 0.014 | 0.994 | 1.41 |
| `ace_lingbot` | 200 | 11.2 | 23.1 | 0.81 | 0.009 | 0.994 | 9.77 |

**egoverse_aria**

| Method | Clips | PA-MPJPE mm | RA-MPJPE mm | Cam rot deg | Cam RPE 1 s m | Hands scored | GPU-h / video-h |
|---|---|---|---|---|---|---|---|
| `mint` | 200 | **9.0** 🏆 | **23.9** 🏆 | 11.72 | 0.028 | 0.931 | 2.08 |
| `hawor` | 199 | 13.3 | 59.4 | 5.64 | 0.071 | 0.807 | 6.49 |
| `dynhamr` | 199 | 12.0 | 49.2 | 8.23 | 0.164 | **0.978** 🏆 | 8.21 |
| `ace_vipe` | 200 | 9.8 | 24.0 | 8.19 | **0.025** 🏆 | 0.930 | 5.23 |
| `ace_hawor` | 199 | 9.8 | 24.0 | 5.64 | 0.071 | 0.930 | 0.37 |
| `ace_lingbot` | 200 | 9.8 | 24.0 | **1.33** 🏆 | 0.027 | 0.930 | 5.90 |

<details>
<summary>Version and GPU of each method</summary>

| Method | Version | GPU |
|---|---|---|
| `mint` | `v1-1bd21e4-w32-smooth-p0p6-r378x518` | A100 40GB |
| `hawor` | `v1-66c7d41-fill0p3` | A100 40GB |
| `dynhamr` | `v1-fa9cd74-2a5b8ee-vipe-fill0p3` | A100 40GB |
| `ace_vipe` | `v1-k-59da83b-tiled-w832-vipe-p0p5` | A100 40GB |
| `ace_hawor` | `v1-k-59da83b-tiled-w832-hawor-p0p5` | A100 40GB |
| `ace_lingbot` | `v1-k-59da83b-tiled-w832-lingbot-p0p5` | A100 40GB |

</details>
<!-- leaderboard:end -->

> [!WARNING]
> **Absolute hand positions on EgoDex are only indicative.** Apple notes that EgoDex's hand joints, projected into
> the video, "may not exactly match the hand joints in the video", because the video is synthesised from several
> headset cameras. There, treat `hand_cam_mpjpe`, `hand_ga_mpjpe` and the visibility split as indicative only. PA
> and RA are the reliable hand numbers. The camera metrics are not affected.

**How to read it**

- **PA-MPJPE** measures hand shape only. **RA-MPJPE** adds the hand's orientation. The camera columns compare the
  camera paths. [Metrics](#metrics) defines each one.
- **Hands scored** is the share of frames where the ground truth has a hand and the method predicted one. A method
  that skips hard frames looks better on the frames it keeps, so read it next to the error columns.
- **GPU-h / video-h** is GPU time per hour of video. It includes loading the model for every clip. Every method ran
  on NVIDIA A100 40GB GPUs. The fold-out table under the scores lists
  the GPUs.
- **Clips** is how many clips a method was scored on. HaWoR and `ace_hawor` fail on two EgoDex clips where the
  camera barely moves, and on one long Aria clip. Dyn-HaMR fails on one Aria clip. These failures come from the
  upstream code.

<details>
<summary><b>Every clip as a dot: the leaderboard figures</b></summary>

![EgoDex: mean per method and every clip](results/figures/leaderboard_egodex.png)

![EgoVerse Aria: mean per method and every clip](results/figures/leaderboard_egoverse_aria.png)

Made with `python -m exp.figures`.

</details>

<details>
<summary><b>Which clips were used</b></summary>

Each dataset has a fixed set of 200 episodes, listed in
[`data_provider/manifest.yaml`](data_provider/manifest.yaml) together with the rule that picked them. Every method
runs on the same clips. The episodes are also on the team's Hugging Face dataset (see
[`data_provider/README.md`](data_provider/README.md#download)).

| Dataset | Episodes | Frames | Video | How they were picked |
|---|---|---|---|---|
| `egodex` | 200 | 106,577 | 59 min | the first four test episodes of each of the 52 tasks, skipping any under 3 s |
| `egoverse_aria` | 200 | 873,487 | 8.1 h | spread evenly over the 2,576 Aria episodes of the release, none over 5.5 min |

The first, smaller sets (20 EgoDex and 5 Aria episodes) are still there as the `pilot` sets.

</details>

> [!NOTE]
> `python -m exp.leaderboard` writes these tables from [`results/leaderboard.csv`](results/leaderboard.csv). Don't
> edit them by hand.

## Methods

| `--backend` | Hands | Camera | Metric scale from |
|---|---|---|---|
| `mint` | MINT: hands and camera from one model | MINT | the model |
| `hawor` | HaWoR, with WiLoR detection and motion infilling | masked DROID-SLAM | Metric3D |
| `dynhamr` | HaMeR on each frame, then Dyn-HaMR's optimisation over the clip | ViPE, rescaled by the optimisation | ViPE |
| `ace_vipe` | ACE-Ego-Hand | ViPE | ViPE |
| `ace_hawor` | ACE-Ego-Hand | HaWoR's camera (masked DROID-SLAM) | Metric3D |
| `ace_lingbot` | ACE-Ego-Hand | LingBot-Map | Metric3D depth on 24 frames |

All six run end to end on an A100. [`backends/envs/README.md`](backends/envs/README.md) lists the upstream repos
and the commits they are pinned to.

**Studies.** Smaller questions, answered on the way:

- [MINT](results/mint/studies.md): the presence threshold, and correcting MINT's focal length.
- [HaWoR](results/hawor/studies.md): the hand frames HaWoR fills in when it can't see a hand.
- [ACE-Ego-Hand](results/ace/studies.md): which camera tracker to pair it with, and the presence threshold.
- [Dyn-HaMR](results/dynhamr/studies.md): the hand frames Dyn-HaMR interpolates.

## Datasets

| `--dataset` | Source | Ground truth | Scored |
|---|---|---|---|
| `egodex` | EgoDex test split (Apple Vision Pro, 1080p) | ARKit camera pose and 25 joints per hand | camera and hands |
| `egoverse_aria` | EgoVerse, Project Aria episodes (640x480) | Aria MPS camera pose and 21 landmarks per hand | camera and hands, without the thumb base joint |

[`data_provider/README.md`](data_provider/README.md) explains how to download them and how to add a dataset.

## How it works

```mermaid
flowchart LR
    V["Egocentric clips<br>EgoDex, EgoVerse Aria"] --> B["Method (backend)<br>in its own env, on a GPU"]
    B --> P["One pose format<br>camera + 21 joints per hand"]
    P --> E["exp.evaluate<br>same metrics for all"]
    G["Device tracking<br>ground truth"] --> E
    E --> L["exp.leaderboard<br>CSV and the tables above"]
```

The ground truth is used only for scoring. Nothing is fitted to it when a method runs.

## Setup

The core env runs everything except the models. It needs Python 3.11 or later.

```bash
pip install -r requirements.txt
python run.py --backend mint --dataset egodex --clips smoke --dry-run   # shows what a run would do: no data, env or GPU
```

Each method runs in its own env, built by a setup script under `backends/envs/<backend>/`
([`backends/envs/README.md`](backends/envs/README.md)). For MINT, which also needs `ffmpeg` on your `PATH`:

```bash
git submodule update --init third_party/wuji-ego-mint
bash backends/envs/mint/setup_env.sh
python backends/envs/mint/download_models.py --mano-source <folder with your MANO_LEFT.pkl and MANO_RIGHT.pkl>
```

Then download the `smoke` clips, two short clips per dataset, as
[`data_provider/README.md`](data_provider/README.md) describes. Check them, run MINT for real, and compare the
numbers with ours. The run takes a few minutes, mostly loading the model.

```bash
pytest -m integration -k smoke_clips     # the clips are in place
bash scripts/egodex/mint.sh              # run and score MINT
pytest -m integration                    # your numbers match ours
```

## Using it

| You want to | Do this |
|---|---|
| Run a method | `python run.py --backend mint --dataset egodex --clips leaderboard` |
| Score it | `python -m exp.evaluate --tag mint --dataset egodex --clips leaderboard` |
| Update the leaderboard | `python -m exp.leaderboard` |
| Run and score in one go | `bash scripts/<dataset>/<backend>.sh` |
| Explore the results | [Tutorial 1](tutorial/01_read_the_results.ipynb), on a CPU |
| Add your own method | [Add your own method](#add-your-own-method) |

Predictions go to `out/<tag>/<dataset>/` and metrics to `results/<tag>/<dataset>/`.

> [!TIP]
> Running all six methods on both 200-clip sets takes about 300 GPU-hours. Use `--clips pilot` or `smoke` for quick
> checks.

<details>
<summary><b>Options, clusters and containers</b></summary>

- `--clips` takes a clip set from `data_provider/manifest.yaml` (`smoke`, `pilot`, `leaderboard`), `all`, or a
  list of clip ids.
- `--opt key=value` passes a setting to the method. Give each variant its own `--tag`, for example
  `--tag mint_p02 --opt presence_threshold=0.2`, so its results don't overwrite the default run.
- `--job-cmd` replaces the method's launch command, for example
  `--job-cmd "srun --gres=gpu:1 backends/envs/mint/run_job.sh"`.

Jobs run on the GPU of the machine you are on. On a cluster or in a container, set `JOB_LAUNCHER` once in
[`scripts/config.sh`](scripts/config.sh), for example `JOB_LAUNCHER="srun --gres=gpu:1"`. For a personal setting,
use `scripts/config.local.sh`, which git ignores.

</details>

### Add your own method

Write `backends/<name>.py` with a class that has a `name`, a `version` and a
`run(clip, dataset, work_dir)` method that returns a `ClipPose` ([`pose_format.py`](pose_format.py)). If your
model needs its own env, start from [`backends/mint.py`](backends/mint.py). Register the class in
[`backends/__init__.py`](backends/__init__.py), copy `scripts/egodex/mint.sh` for your method, and run it. Your row
then appears in the leaderboard.

The [second tutorial](tutorial/02_add_your_own_backend.ipynb) builds two small backends step by step.

### Tutorials

Three notebooks in [`tutorial/`](tutorial/). Each one runs on a CPU.

| Notebook | What it shows | What it needs |
|---|---|---|
| [1. Read the results](tutorial/01_read_the_results.ipynb) | the leaderboard, per-clip results, one prediction against the ground truth | the repo; per-clip results and data for the later parts |
| [2. Add your own backend](tutorial/02_add_your_own_backend.ipynb) | an in-process backend and a job backend, built, run and scored | nothing (uses the EgoDex smoke clip if you have it) |
| [3. Tune MINT](tutorial/03_mint_tuning.ipynb) | sweeping MINT's read-time settings without a new GPU run | MINT's finished jobs and the data |

## Pose format

Every method writes the same format ([`pose_format.py`](pose_format.py)), one `.npz` file per clip. Per frame:

- `camera_to_world`: a 4x4 matrix with OpenCV camera axes (x right, y down, z forward).
- `left` and `right`: 21 hand joints each, in the world frame, in metres, in MANO-21 order (wrist first, then
  thumb to pinky). Each hand has a confidence between 0 and 1.
- A hand that isn't tracked on a frame is NaN, with confidence 0. The camera is never NaN.

The world frame is the method's own. Nothing is fitted to the ground truth when a method runs. The metrics do the
alignments they state.

## Metrics

Every frame counts where the ground truth has the hand (or camera) and the method predicted one. Nothing is
filtered out. The code is in [`utils/metrics.py`](utils/metrics.py).

<details>
<summary><b>All metrics and what they mean</b></summary>

| Metric | Meaning |
|---|---|
| `hand_pa_mpjpe_mm` | joint error after aligning each frame's hand (Procrustes): hand shape only |
| `hand_ra_mpjpe_mm` | joint error relative to the wrist, in camera space: shape and orientation |
| `hand_cam_mpjpe_mm` | absolute joint error in camera space: needs the right position and metric scale |
| `hand_ga_mpjpe_mm` | joint error in the world frame, after aligning the camera paths |
| `hand_frames_scored` | share of frames with ground truth and a prediction for at least one hand |
| `hand_gt_visible`, `*_vis_mm` | share of scored frames whose true wrist is inside the image, and the hand metrics on those frames only |
| `hand_det_map` | hand detection AP at IoU 0.5, comparing predicted and true hands as image boxes |
| `cam_rot_err_deg` | mean camera rotation error after a rigid alignment of the paths |
| `cam_ate_m` / `cam_ate_scaled_m` | camera position error (RMSE) after a rigid / similarity alignment |
| `cam_rpe_1s_m` | mean error of the camera's movement over 1 s: drift, no alignment |
| `cam_path_len_pred_m` vs `cam_path_len_gt_m` | checks the metric scale: a ratio near 1 means the scale is right. `cam_scale` is the fitted scale |

</details>

## Status

Everything planned for this study is done: both datasets, all six methods on the 200-clip sets, the metrics, the
studies and the tutorials.

<details>
<summary><b>Repository layout</b></summary>

```
run.py                    python run.py --backend <name> --dataset <name> --clips <set>: predictions
pose_format.py            the pose format every method writes
backends/
  __init__.py             name -> class (the --backend flag)
  base.py                 Pose4DBackend (the interface) and JobBackend (stage the video, run a job, read its export)
  mint.py                 the reference backend
  envs/<backend>/         per method: env setup, weight download, job launcher
third_party/              the upstream methods, as submodules pinned to one commit
data_provider/
  __init__.py             name -> class (the --dataset flag)
  base.py                 Clip, GroundTruth, Dataset (the interface)
  egodex.py  egoverse.py  the two datasets
  manifest.yaml           dataset folders and clip sets
exp/
  evaluate.py             score a run: per-clip CSV and a summary JSON
  leaderboard.py          summaries -> results/leaderboard.csv and the README tables
  figures.py              the leaderboard figures in results/figures/
  demo.py                 the demo collage at the top of this README
utils/
  metrics.py  alignment.py  joints.py
scripts/
  config.sh               data folder, default clip set, how jobs reach a GPU
  <dataset>/<backend>.sh  run and score, one per pair
tutorial/                 three notebooks: read the results, add a backend, tune MINT
results/                  leaderboard.csv, figures/ (with the demo) and <backend>/studies.md (committed);
                          per run <tag>/<dataset>/<clip set>.csv|json (local only)
tests/                    unit tests (no data, no GPU); `pytest -m integration` for the data checks
```

`data/` (datasets, weights, envs) and `out/` (predictions, job files) are not in git.

To read the code, start with `scripts/egodex/mint.sh`, then `run.py`, `backends/base.py`, `backends/mint.py`,
`data_provider/base.py`, `exp/evaluate.py` and `utils/metrics.py`.

</details>

Run the unit tests with `pytest`. They need no data and no GPU.

## References

The methods, components and datasets this study compares.

<details>
<summary><b>Show all 12 references</b></summary>

- **MINT**: Zhu et al., *MINT: A Unified Model for World-Space Camera and Hand Motion Estimation from Scalable
  Egocentric Pipeline Supervision*, 2026. [arXiv:2609.04958](https://arxiv.org/abs/2609.04958) ·
  [code](https://github.com/wuji-technology/wuji-ego-mint)
- **HaWoR**: Zhang, Deng, Ma, Potamias, *HaWoR: World-Space Hand Motion Reconstruction from Egocentric Videos*,
  CVPR 2025. [arXiv:2501.02973](https://arxiv.org/abs/2501.02973) · [code](https://github.com/ThunderVVV/HaWoR)
- **Dyn-HaMR**: Yu, Zafeiriou, Birdal, *Dyn-HaMR: Recovering 4D Interacting Hand Motion from a Dynamic Camera*,
  CVPR 2025. [arXiv:2412.12861](https://arxiv.org/abs/2412.12861) · [code](https://github.com/ZhengdiYu/Dyn-HaMR)
- **ACE-Ego-Hand**: *ACE-Ego-Hand: Repurposing Video Diffusion Models for Occlusion-Robust Egocentric 3D Hand
  Motion Recovery*, 2026. [arXiv:2608.20308](https://arxiv.org/abs/2608.20308) ·
  [code](https://github.com/ggxxii/ACE-Ego-Hand)
- **HaMeR**: Pavlakos, Shan, Radosavovic, Kanazawa, Fouhey, Malik, *Reconstructing Hands in 3D with Transformers*,
  CVPR 2024. [arXiv:2312.05251](https://arxiv.org/abs/2312.05251) · [code](https://github.com/geopavlakos/hamer).
  Dyn-HaMR uses it, through its fork, for the hands on each frame.
- **WiLoR**: Potamias, Zhang, Deng, Zafeiriou, *WiLoR: End-to-end 3D Hand Localization and Reconstruction
  in-the-wild*, CVPR 2025. [arXiv:2409.12259](https://arxiv.org/abs/2409.12259) ·
  [code](https://github.com/rolpotamias/WiLoR). HaWoR and Dyn-HaMR use its hand detector.
- **Metric3D v2**: Hu, Yin et al., *Metric3D v2: A Versatile Monocular Geometric Foundation Model for Zero-shot
  Metric Depth and Surface Normal Estimation*, TPAMI 2024. [arXiv:2404.15506](https://arxiv.org/abs/2404.15506) ·
  [code](https://github.com/YvanYin/Metric3D). It gives HaWoR's and LingBot-Map's cameras their metric scale.
- **ViPE**: Huang et al., *ViPE: Video Pose Engine for 3D Geometric Perception*, 2025.
  [arXiv:2508.10934](https://arxiv.org/abs/2508.10934) · [code](https://github.com/nv-tlabs/vipe)
- **LingBot-Map**: Robbyant Team, *LingBot-Map: Geometric Context Transformer for Streaming 3D Reconstruction*,
  2026. [arXiv:2604.14141](https://arxiv.org/abs/2604.14141) · [code](https://github.com/Robbyant/lingbot-map)
- **EgoDex**: Hoque, Huang, Yoon, Sivapurapu, Zhang, *EgoDex: Learning Dexterous Manipulation from Large-Scale
  Egocentric Video*, ICLR 2026. [arXiv:2505.11709](https://arxiv.org/abs/2505.11709) ·
  [data](https://github.com/apple/ml-egodex)
- **EgoVerse**: Punamiya, Kareer et al., *EgoVerse: An Egocentric Human Dataset for Robot Learning from Around
  the World*, RSS 2026. [arXiv:2604.07607](https://arxiv.org/abs/2604.07607) ·
  [code](https://github.com/GaTech-RL2/EgoVerse)
- **MANO**: Romero, Tzionas, Black, *Embodied Hands: Modeling and Capturing Hands and Bodies Together*,
  SIGGRAPH Asia 2017. [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/)

</details>

## Contact

Questions and suggestions are welcome in [Issues](https://github.com/khoraVIE/Hand-pose-detection-benchmark/issues),
or write to the maintainer: Minh Hoang Nguyen (Ph.D., minhhoangnguyen0911@gmail.com).

## Acknowledgement

This study stands on the work of the methods and datasets it compares:
[MINT](https://github.com/wuji-technology/wuji-ego-mint), [HaWoR](https://github.com/ThunderVVV/HaWoR),
[Dyn-HaMR](https://github.com/ZhengdiYu/Dyn-HaMR), [ACE-Ego-Hand](https://github.com/ggxxii/ACE-Ego-Hand),
[ViPE](https://github.com/nv-tlabs/vipe), [LingBot-Map](https://github.com/robbyant/lingbot-map),
[EgoDex](https://github.com/apple-aiml-research/ml-egodex) and [EgoVerse](https://github.com/GaTech-RL2/EgoVerse).

## License

The code in this repository is released under the [MIT License](LICENSE).

That covers this repository's own code only. The methods under `third_party/` are git submodules and keep
their own licenses, as do their model weights; some may not allow commercial use. The datasets (EgoDex,
EgoVerse) and the MANO hand model are not part of this repository and are used under their own terms; figures
and videos here that show dataset frames remain subject to those terms.
