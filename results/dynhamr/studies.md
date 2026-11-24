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
| keep (default) | egodex | 20 | 13.1 | 29.1 | 0.998 | 0.03 / 0.02 |
| drop | egodex | 20 | 13.0 | 28.0 | 0.989 | – |
| keep (default) | egoverse_aria | 5 | 10.8 | 46.8 | 0.999 | 0.05 / 0.07 |
| drop | egoverse_aria | 5 | 10.5 | 44.2 | 0.962 | – |

```bash
bash scripts/run.sh --backend dynhamr --dataset egodex --clips leaderboard --tag dynhamr_nofill --opt filled=drop
# the keep row is the leaderboard run: results/dynhamr/egodex/leaderboard.json
# "Filled share": hand_filled_share in the predictions' extras (out/dynhamr/egodex/<clip>.npz)
```

Upstream's HaMeR fork already interpolates the detection boxes across short gaps, so few frames are left for the
optimiser to fill (2 to 7 %) and dropping them changes little. What sets Dyn-HaMR's numbers is elsewhere: its
optimised world scale (the factor on the camera translation) comes out negative on 10 of the 20 EgoDex clips and 2
of the 5 aria clips, and the optimisation diverges on one aria clip (`2025-09-20-17-42-51`: camera-space MPJPE 1.7 m,
RA-MPJPE 82 mm), which is most of the aria RA-MPJPE above.
