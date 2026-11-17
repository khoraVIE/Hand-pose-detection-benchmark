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

**EgoDex.** One folder per task, each a LeRobot dataset holding every episode of that task. Download the tasks
your clip set needs (the task is the middle of the clip id, `egodex-test-<task>-ep<NNN>`):

```bash
huggingface-cli download griffinlabs/EgoDex-LeRobot-v3.0 \
  --repo-type dataset \
  --include "test/pour/*" "test/assemble_disassemble_furniture_bench_chair/*" \
  --local-dir data/egodex_lerobot
```

The port's poses were checked bit-identical against Apple's original files; it drops the per-joint confidences and
re-encodes the video.

**EgoVerse.** One `<episode id>.zarr` folder per episode, in the release's object storage bucket under
`processed_v3/aria/`. Follow the access steps in the EgoVerse README, then copy the episodes your clip set needs
(the episode id is the end of the clip id, `egoverse-aria-<episode id>`) to
`data/egoverse/processed_v3/aria/<episode id>.zarr/`. Keep the access keys out of this repo.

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
