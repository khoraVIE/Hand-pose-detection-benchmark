# ACE-Ego-Hand studies

Smaller questions about the three `ace_*` backends, each with its own table. Every study runs on the `leaderboard`
clip sets (the same clips as the [leaderboard](../../README.md#leaderboard)); a variant gets its own `--tag`, so its
predictions and per-clip metrics land in their own `out/<tag>/` and `results/<tag>/<dataset>/` (local only, not
committed). Only this file is committed.

## Camera stage

The three backends share one hand stage and differ only in the camera that puts the hands in the world, so the
leaderboard rows of `ace_vipe`, `ace_hawor` and `ace_lingbot` are this study: PA-MPJPE and RA-MPJPE are identical
by construction (both are camera-space metrics), the camera and world-frame columns are the camera stages'.

On aria, ViPE loses the camera (rotation error above 20°) on 34 of the 200 clips, HaWoR's DROID-SLAM on 22 of 199,
and LingBot-Map on 1 of 200. Their median rotation errors are 0.24°, 0.30° and 0.69°: ViPE and DROID-SLAM are more
precise when they hold the camera, LingBot-Map holds it far more often. On EgoDex all three stay under 5° on every
clip. DROID-SLAM fails on the two static-camera `play_piano` clips and on one aria clip of 9,711 frames (its
512-keyframe buffer runs out); ViPE and LingBot-Map run on every clip.

## Presence threshold

A hand is kept on a frame when the model's in-frame presence score is at least the threshold
(`--opt presence_threshold=<t>`, default 0.5, upstream's gate). The threshold is applied when the export is read, so
every row shares the leaderboard run's job folder: the extra rows cost no GPU time.

| Threshold | Dataset | Clips | PA-MPJPE mm | RA-MPJPE mm | Hands scored | Hand detection mAP |
|---|---|---|---|---|---|---|
| 0.3 | egodex | 198 | 11.2 | 23.1 | 0.994 | 0.022 |
| 0.5 (default) | egodex | 198 | 11.2 | 23.1 | 0.994 | 0.022 |
| 0.8 | egodex | 198 | 11.2 | 23.1 | 0.994 | 0.022 |
| 0.3 | egoverse_aria | 199 | 9.9 | 24.3 | 0.932 | 0.730 |
| 0.5 (default) | egoverse_aria | 199 | 9.8 | 24.0 | 0.930 | 0.730 |
| 0.8 | egoverse_aria | 199 | 9.8 | 23.9 | 0.926 | 0.727 |

The threshold does not matter: the in-frame presence score is close to 0 or 1 on nearly every frame (run on
`ace_hawor`; the hands are the same for the three backends).

```bash
bash scripts/run.sh --backend ace_hawor --dataset egodex --clips leaderboard --tag ace_hawor_p03 --opt presence_threshold=0.3
bash scripts/run.sh --backend ace_hawor --dataset egodex --clips leaderboard --tag ace_hawor_p08 --opt presence_threshold=0.8
# the 0.5 row is the leaderboard run: results/ace_hawor/egodex/leaderboard.json
```
