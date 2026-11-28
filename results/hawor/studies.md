# HaWoR studies

Smaller questions about HaWoR, each with its own table. Every study runs on the `leaderboard` clip sets (the same
clips as the [leaderboard](../../README.md#leaderboard)); a variant gets its own `--tag`, so its predictions and
per-clip metrics land in their own `out/<tag>/` and `results/<tag>/<dataset>/` (local only, not committed). Only
this file is committed.

## Infilled frames

HaWoR's infiller writes a hand on every frame the model did not see. The adapter keeps those frames with a low
confidence (`--opt filled=keep`, default, confidence `filled_confidence` = 0.3) or drops them (`--opt filled=drop`).
The setting is applied when the export is read, so the job itself is the same for every row: the second row costs
no GPU time. A hand never seen on a clip is dropped either way.

| Setting | Dataset | Clips | PA-MPJPE mm | RA-MPJPE mm | Hands scored | Filled share (L / R) |
|---|---|---|---|---|---|---|
| keep (default) | egodex | 198 | 11.7 | 27.4 | 0.996 | 0.11 / 0.07 |
| drop | egodex | 198 | 11.5 | 25.1 | 0.985 | – |
| keep (default) | egoverse_aria | 199 | 13.3 | 59.4 | 0.807 | 0.57 / 0.58 |
| drop | egoverse_aria | 199 | 11.7 | 44.0 | 0.349 | – |

On EgoDex the infiller writes about a tenth of the frames and changes little. On the aria clips it writes more than
half of them: the hands are often out of the Aria's view, and the infilled hands are poor (RA-MPJPE 59.4 mm kept,
44.0 mm dropped) while dropping them scores only 35 % of the frames. The leaderboard keeps them, at confidence 0.3, so the
row stays comparable with methods that predict a hand on every frame; read it together with "Hands scored".

```bash
bash scripts/run.sh --backend hawor --dataset egodex --clips leaderboard --tag hawor_nofill --opt filled=drop
# the keep row is the leaderboard run: results/hawor/egodex/leaderboard.json
# "Filled share": hand_filled_share in the predictions' extras (out/hawor/egodex/<clip>.npz)
```

## SLAM keyframe buffer

DROID-SLAM keeps at most `slam_buffer` keyframes (`--opt slam_buffer=<n>`, upstream's default 512). Long clips
can run out of buffer; a larger one costs GPU memory. On the leaderboard sets one aria clip of 9,711 frames
(`2026-01-03-13-02-54`) runs out, so `hawor` and `ace_hawor` miss it; this study would show whether 1024 recovers it. This is a job setting: a variant is a new run
(job folder `hawor-v1-66c7d41-b<n>`).

| Buffer | Dataset | Clips | Cam rot err deg | Cam RPE 1 s m | Keyframes used (max) | GPU-h / video-h |
|---|---|---|---|---|---|---|
| 512 (default) | TODO | TODO | TODO | TODO | TODO | TODO |
| 1024 | TODO | TODO | TODO | TODO | TODO | TODO |

```bash
bash scripts/run.sh --backend hawor --dataset egoverse_aria --clips leaderboard --tag hawor_b1024 --opt slam_buffer=1024
# "Keyframes used": slam_keyframes in the predictions' extras
```
