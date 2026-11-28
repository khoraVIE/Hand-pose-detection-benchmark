# Dyn-HaMR studies

Smaller questions about Dyn-HaMR, each with its own table. Every study runs on the `leaderboard` clip sets (the same
clips as the [leaderboard](../../README.md#leaderboard)); a variant gets its own `--tag`, so its predictions and
per-clip metrics land in their own `out/<tag>/` and `results/<tag>/<dataset>/` (local only, not committed). Only
this file is committed.

## Interpolated frames

Between a hand's first and last detection, Dyn-HaMR optimises every frame, interpolating the ones HaMeR did not see.
The adapter keeps those frames with a low confidence (`--opt filled=keep`, default, confidence `filled_confidence`
= 0.3) or drops them (`--opt filled=drop`). The setting is applied when the export is read, so every row shares the
leaderboard run's job folder: the second row costs no GPU time.

| Setting | Dataset | Clips | PA-MPJPE mm | RA-MPJPE mm | Hands scored | Filled share (L / R) |
|---|---|---|---|---|---|---|
| keep (default) | egodex | 200 | 13.1 | 31.5 | 0.998 | 0.04 / 0.03 |
| drop | egodex | 200 | 13.0 | 30.7 | 0.989 | – |
| keep (default) | egoverse_aria | 199 | 12.0 | 49.2 | 0.978 | 0.16 / 0.14 |
| drop | egoverse_aria | 199 | 11.6 | 45.8 | 0.905 | – |

```bash
bash scripts/run.sh --backend dynhamr --dataset egodex --clips leaderboard --tag dynhamr_nofill --opt filled=drop
# the keep row is the leaderboard run: results/dynhamr/egodex/leaderboard.json
# "Filled share": hand_filled_share in the predictions' extras (out/dynhamr/egodex/<clip>.npz)
```

Upstream's HaMeR fork already interpolates the detection boxes across short gaps, so few frames are left for the
optimiser to fill (3 to 4 % on EgoDex, about 15 % on aria) and dropping them changes little. What sets Dyn-HaMR's
numbers is elsewhere: its optimised world scale (the factor on the camera translation) comes out negative on 95 of
the 200 EgoDex clips and 65 of the 199 aria clips, and the optimisation diverges on 32 aria clips (camera-space hand
error above 1 m). Without those 32 its aria RA-MPJPE is 40.1 mm instead of 49.2 mm. On one more aria clip
(`2025-12-17-19-51-37`) the loss turns NaN and upstream stops the run, so it is not scored.
