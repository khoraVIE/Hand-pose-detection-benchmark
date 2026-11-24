# MINT studies

Smaller questions about MINT, each with its own table. Every study runs on the `leaderboard` clip sets (the same
clips as the [leaderboard](../../README.md#leaderboard)); a variant gets its own `--tag`, so its predictions and
per-clip metrics land in their own `out/<tag>/` and `results/<tag>/<dataset>/` (local only, not committed). Only
this file is committed. When a study needs analysis code beyond the two commands below, it becomes a notebook
next to this file (`studies.ipynb`) and this file keeps the tables.

## Presence threshold

A hand is kept on a frame when the model's presence score is at least the threshold (`--opt presence_threshold=<t>`,
default 0.6). The threshold is applied when the export is read, but each `--tag` is a separate job folder, so every row is a full run for now.

| Threshold | Dataset | Clips | PA-MPJPE mm | RA-MPJPE mm | Hands scored | Hand detection mAP |
|---|---|---|---|---|---|---|
| 0.2 | TODO | TODO | TODO | TODO | TODO | TODO |
| 0.5 | TODO | TODO | TODO | TODO | TODO | TODO |
| 0.6 (default) | TODO | TODO | TODO | TODO | TODO | TODO |

```bash
for t in 0.2 0.5; do
  tag="mint_p${t/./}"
  python run.py --backend mint --dataset egodex --clips leaderboard --tag "$tag" --opt presence_threshold=$t
  python -m exp.evaluate --tag "$tag" --dataset egodex --clips leaderboard
done
# the 0.6 row is the leaderboard run: results/mint/egodex/leaderboard.json
```

## Focal correction

Use the clip's calibrated focal length instead of the predicted one to place the hands in depth
(`--opt focal_correction=true`, default off). Only clips with calibrated pinhole intrinsics are affected.

| Setting | Dataset | Clips | Camera-space MPJPE mm | PA-MPJPE mm | Clips improved / regressed |
|---|---|---|---|---|---|
| off (default) | TODO | TODO | TODO | TODO | – |
| on | TODO | TODO | TODO | TODO | TODO |

```bash
python run.py --backend mint --dataset egodex --clips leaderboard --tag mint_kz --opt focal_correction=true
python -m exp.evaluate --tag mint_kz --dataset egodex --clips leaderboard
# "Clips improved / regressed": compare hand_cam_mpjpe_mm per clip in results/mint_kz/egodex/leaderboard.csv
# against results/mint/egodex/leaderboard.csv
```
