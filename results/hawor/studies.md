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
| keep (default) | TODO | TODO | TODO | TODO | TODO | TODO |
| drop | TODO | TODO | TODO | TODO | TODO | TODO |

```bash
python run.py --backend hawor --dataset egodex --clips leaderboard --tag hawor_nofill --opt filled=drop
python -m exp.evaluate --tag hawor_nofill --dataset egodex --clips leaderboard
# the keep row is the leaderboard run: results/hawor/egodex/leaderboard.json
# "Filled share": hand_filled_share in the predictions' extras (out/hawor/egodex/<clip>.npz)
```

## SLAM keyframe buffer

DROID-SLAM keeps at most `slam_buffer` keyframes (`--opt slam_buffer=<n>`, upstream's default 512). Long clips
can run out of buffer; a larger one costs GPU memory. This is a job setting: a variant is a new run
(`out/hawor-v1-66c7d41-b<n>/`).

| Buffer | Dataset | Clips | Cam rot err deg | Cam RPE 1 s m | Keyframes used (max) | GPU-h / video-h |
|---|---|---|---|---|---|---|
| 512 (default) | TODO | TODO | TODO | TODO | TODO | TODO |
| 1024 | TODO | TODO | TODO | TODO | TODO | TODO |

```bash
python run.py --backend hawor --dataset egoverse_aria --clips leaderboard --tag hawor_b1024 --opt slam_buffer=1024
python -m exp.evaluate --tag hawor_b1024 --dataset egoverse_aria --clips leaderboard
# "Keyframes used": slam_keyframes in the predictions' extras
```
