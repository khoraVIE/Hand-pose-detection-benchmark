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
| keep (default) | TODO | TODO | TODO | TODO | TODO | TODO |
| drop | TODO | TODO | TODO | TODO | TODO | TODO |

```bash
bash scripts/run.sh --backend dynhamr --dataset egodex --clips leaderboard --tag dynhamr_nofill --opt filled=drop
# the keep row is the leaderboard run: results/dynhamr/egodex/leaderboard.json
# "Filled share": hand_filled_share in the predictions' extras (out/dynhamr/egodex/<clip>.npz)
```
