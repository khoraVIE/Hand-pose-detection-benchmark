# MINT studies

Smaller questions about MINT, each with its own table. Every study runs on the `leaderboard` clip sets (the same
clips as the [leaderboard](../../README.md#leaderboard)); a variant gets its own `--tag`, so its predictions and
per-clip metrics land in their own `out/<tag>/` and `results/<tag>/<dataset>/` (local only, not committed). Only
this file is committed. When a study needs analysis code beyond the two commands below, it becomes a notebook
next to this file (`studies.ipynb`) and this file keeps the tables.

## Presence threshold

A hand is kept on a frame when the model's presence score is at least the threshold (`--opt presence_threshold=<t>`,
default 0.6). The threshold is applied when the export is read, so every row shares the leaderboard run's job folder:
the extra rows cost no GPU time.

| Threshold | Dataset | Clips | PA-MPJPE mm | RA-MPJPE mm | Hands scored | Hand detection mAP |
|---|---|---|---|---|---|---|
| 0.2 | egodex | 20 | 10.4 | 22.6 | 0.996 | 0.078 |
| 0.5 | egodex | 20 | 10.4 | 22.2 | 0.990 | 0.078 |
| 0.6 (default) | egodex | 20 | 10.4 | 22.1 | 0.990 | 0.078 |
| 0.2 | egoverse_aria | 5 | 9.0 | 24.2 | 0.995 | 0.401 |
| 0.5 | egoverse_aria | 5 | 8.9 | 23.0 | 0.976 | 0.401 |
| 0.6 (default) | egoverse_aria | 5 | 8.8 | 22.3 | 0.967 | 0.401 |

The threshold barely matters: MINT's presence score is close to 0 or 1 on nearly every frame. A lower threshold
scores a few more frames (the hard ones) at a slightly higher RA-MPJPE. The detection mAP does not move because the
box of a present hand does not depend on the threshold.

```bash
for t in 0.2 0.5; do
  bash scripts/run.sh --backend mint --dataset egodex --clips leaderboard --tag "mint_p${t/./}" --opt presence_threshold=$t
done
# the 0.6 row is the leaderboard run: results/mint/egodex/leaderboard.json
```

## Focal correction

Use the clip's calibrated focal length instead of the predicted one to place the hands in depth
(`--opt focal_correction=true`, default off). Only clips with calibrated pinhole intrinsics are affected.

| Setting | Dataset | Clips | Camera-space MPJPE mm | PA-MPJPE mm | Clips improved / regressed |
|---|---|---|---|---|---|
| off (default) | egodex | 20 | 226.6 | 10.4 | – |
| on | egodex | 20 | 110.1 | 10.4 | 19 / 1 |
| off (default) | egoverse_aria | 5 | 137.1 | 8.8 | – |
| on | egoverse_aria | 5 | 61.2 | 8.8 | 5 / 0 |

MINT's predicted focal length is far from the calibrated one on both devices (the Vision Pro's 736 px on 1920 px,
the Aria's 267 px on 640 px), so its hands sit at the wrong depth; moving them by the focal ratio halves the
camera-space error and more than doubles the detection mAP (egodex 0.08 to 0.24, aria 0.40 to 0.84). Shape and
orientation are untouched, as the PA column shows. The leaderboard keeps the uncorrected default: it is what the
model predicts on its own; a calibrated run is a different method.

```bash
bash scripts/run.sh --backend mint --dataset egodex --clips leaderboard --tag mint_kz --opt focal_correction=true
# "Clips improved / regressed": compare hand_cam_mpjpe_mm per clip in results/mint_kz/egodex/leaderboard.csv
# against results/mint/egodex/leaderboard.csv
```
