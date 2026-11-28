# Datasets

Every dataset is downloaded under one data root (`--data-root`, default `data/`, which git ignores). Each has a
reader in this folder and a section in `manifest.yaml` (its folder under the data root, and its named clip sets).

| `--dataset` | Source | Ground truth | Folder | Reader |
|---|---|---|---|---|
| `egodex` | [EgoDex](https://github.com/apple-aiml-research/ml-egodex) (Apple Vision Pro), test split, from its LeRobot v3.0 port [griffinlabs/EgoDex-LeRobot-v3.0](https://huggingface.co/datasets/griffinlabs/EgoDex-LeRobot-v3.0) | ARKit: camera pose and 25 joints per hand, every frame | `data/egodex_lerobot/` | `egodex.py` |
| `egoverse_aria` | [EgoVerse](https://github.com/GaTech-RL2/EgoVerse), the Project Aria episodes | Aria MPS: RGB camera pose and 21 landmarks per hand | `data/egoverse/` | `egoverse.py` |

Both are device tracking, not motion capture. Neither dataset is redistributed here: download them from their
sources, under their own terms.

## Download

**Both leaderboard sets in one place.** The team's Hugging Face dataset
[khora-vie/khora-validation-data-public](https://huggingface.co/datasets/khora-vie/khora-validation-data-public)
holds every episode of both leaderboard sets in this repo's `data/` layout (the 52 EgoDex test tasks and the 200 aria
episodes), with the episode lists in `egodex_lerobot/pose_leaderboard_episodes.txt` and
`egoverse/pose_leaderboard_episodes.txt`:

```bash
hf download khora-vie/khora-validation-data-public --repo-type dataset --local-dir data \
  --include "egodex_lerobot/*" "egoverse/processed_v3/aria/*"           # about 49 GB
```

The two sections below download from the original releases instead.

**EgoDex.** One folder per task, each a LeRobot dataset holding every episode of that task. The leaderboard set
uses every task, so download the whole test split (52 tasks, 1,089 episodes, 6.6 GB):

```bash
huggingface-cli download griffinlabs/EgoDex-LeRobot-v3.0 --repo-type dataset \
  --include "test/*" --local-dir data/egodex_lerobot
```

For a few clips, download only their tasks (the task is the middle of the clip id, `egodex-test-<task>-ep<NNN>`):
`--include "test/pour/*" "test/assemble_disassemble_furniture_bench_chair/*"` covers the smoke set.

The port's poses were checked bit-identical against Apple's original files; it drops the per-joint confidences and
re-encodes the video.

**EgoVerse.** One `<episode id>.zarr` folder per episode, in the release's R2 bucket under `processed_v3/aria/`
(2,576 episodes on 2026-11-25; the `.flow3d` folders next to them are not needed). Put the read-only keys from the
EgoVerse README in `~/.egoverse_env` (never in this repo), install [rclone](https://rclone.org), then

```bash
bash scripts/download_egoverse_aria.sh --clips leaderboard     # 200 episodes, about 35 GB; resumes if stopped
```

The script copies the episodes of a clip set (or of the clip ids you give it) to
`data/egoverse/processed_v3/aria/<episode id>.zarr/`. The episode id is the end of the clip id,
`egoverse-aria-<episode id>`.

Check what you have:

```bash
pytest -m integration -k smoke_clips
```

## Add a dataset

1. Write `data_provider/<name>.py` with a `Dataset` subclass (`base.py`): `clip_ids`, `load_clip`,
   `load_ground_truth`. Ground truth must be in the canonical conventions: camera-to-world with OpenCV axes, hands
   as MANO-21 world joints in metres, NaN where missing. If the source's hand joints are in another order, add the
   mapping to `utils/joints.py`. Override `iter_frames` if the video is not a plain container.
2. Add the class to `DATASETS` in `data_provider/__init__.py`.
3. Add a section to `manifest.yaml`: the folder under the data root, a `smoke` set of two short clips and a
   `leaderboard` set.
4. Add a test with a tiny synthetic copy of the layout (`tests/test_data_provider.py`), and a row above.
