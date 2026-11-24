# ACE-Ego-Hand studies

Smaller questions about the three `ace_*` backends, each with its own table. Every study runs on the `leaderboard`
clip sets (the same clips as the [leaderboard](../../README.md#leaderboard)); a variant gets its own `--tag`, so its
predictions and per-clip metrics land in their own `out/<tag>/` and `results/<tag>/<dataset>/` (local only, not
committed). Only this file is committed.

## Camera stage

The three backends share one hand stage and differ only in the camera that puts the hands in the world, so the
leaderboard rows of `ace_vipe`, `ace_hawor` and `ace_lingbot` are this study: PA-MPJPE and RA-MPJPE are identical
by construction (both are camera-space metrics), the camera and world-frame columns are the camera stages'.

## Presence threshold

A hand is kept on a frame when the model's in-frame presence score is at least the threshold
(`--opt presence_threshold=<t>`, default 0.5, upstream's gate). The threshold is applied when the export is read, so
every row shares the leaderboard run's job folder: the extra rows cost no GPU time.

| Threshold | Dataset | Clips | PA-MPJPE mm | RA-MPJPE mm | Hands scored | Hand detection mAP |
|---|---|---|---|---|---|---|
| 0.3 | TODO | TODO | TODO | TODO | TODO | TODO |
| 0.5 (default) | TODO | TODO | TODO | TODO | TODO | TODO |
| 0.8 | TODO | TODO | TODO | TODO | TODO | TODO |

```bash
bash scripts/run.sh --backend ace_hawor --dataset egodex --clips leaderboard --tag ace_hawor_p03 --opt presence_threshold=0.3
bash scripts/run.sh --backend ace_hawor --dataset egodex --clips leaderboard --tag ace_hawor_p08 --opt presence_threshold=0.8
# the 0.5 row is the leaderboard run: results/ace_hawor/egodex/leaderboard.json
```
