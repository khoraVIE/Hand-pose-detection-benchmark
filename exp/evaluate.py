"""Score a run's predictions against the dataset's ground truth.

    python -m exp.evaluate --tag mint --dataset egodex --clips smoke

Reads the predictions `run.py` wrote under <out>/<tag>/<dataset>/ and writes, under <results>/<tag>/<dataset>/:

    <clips>.csv    one row per clip, one column per metric
    <clips>.json   the summary: mean of every metric over the clips, clips without a prediction, and the cost

`python -m exp.leaderboard` turns the `leaderboard.json` summaries into results/leaderboard.csv and the README table.
"""

import argparse
import csv
import json
import math
from datetime import date
from pathlib import Path

from data_provider import DATASETS, open_dataset, select_clips
from pose_format import load
from utils.metrics import aggregate, score_clip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tag", required=True, help="the run's name: the --tag given to run.py, or its backend")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--clips", default="smoke", help="a clip set of data_provider/manifest.yaml, 'all', or ids")
    parser.add_argument("--data-root", default="data", help="folder the datasets were downloaded under")
    parser.add_argument("--out", default="out", help="folder run.py wrote its predictions to")
    parser.add_argument("--results", default="results", help="folder for the metric files")
    args = parser.parse_args(argv)

    dataset = open_dataset(args.dataset, args.data_root)
    clip_ids = select_clips(dataset, args.clips)
    pose_dir = Path(args.out) / args.tag / args.dataset

    per_clip: dict[str, dict[str, float]] = {}
    records, missing = [], []
    for clip_id in clip_ids:
        pose_file = pose_dir / f"{clip_id}.npz"
        if not pose_file.is_file():
            missing.append(clip_id)
            continue
        per_clip[clip_id] = score_clip(load(pose_file), dataset.load_ground_truth(clip_id))
        if pose_file.with_suffix(".json").is_file():
            records.append(json.loads(pose_file.with_suffix(".json").read_text()))
        print(f"[{clip_id}] " + ", ".join(f"{k}={v:.4g}" for k, v in sorted(per_clip[clip_id].items())))
    if not per_clip:
        print(f"no predictions for these clips under {pose_dir}; run run.py first")
        return 1

    # Cost counts only when every scored clip has a run record with a wall time (one GPU per run).
    timed = len(records) == len(per_clip) and all(r.get("wall_s") for r in records)
    video_s = round(sum(r["video_s"] for r in records), 2) if timed else None
    wall_s = round(sum(r["wall_s"] for r in records), 1) if timed else None
    metrics = aggregate(list(per_clip.values()))
    # A list of clip ids on the command line is not a named set.
    clip_set = "custom" if args.clips.split(",")[0].strip() in clip_ids else args.clips
    summary = {
        "tag": args.tag,
        "backend": records[0]["backend"] if records else None,
        "version": records[0]["version"] if records else None,
        "dataset": args.dataset,
        "clips": clip_set,
        "n_clips": len(per_clip),
        "missing": missing,
        "date": date.today().isoformat(),
        "metrics": {k: None if math.isnan(v) else v for k, v in metrics.items()},
        "video_s": video_s,
        "wall_s": wall_s,
        "gpu_h_per_video_h": round(wall_s / video_s, 3) if wall_s and video_s else None,
        "gpu": sorted({r["gpu"] for r in records if r.get("gpu")}) if timed else [],
    }
    results_dir = Path(args.results) / args.tag / args.dataset
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{clip_set}.json").write_text(json.dumps(summary, indent=1) + "\n")
    with open(results_dir / f"{clip_set}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_id", *sorted(metrics)])
        writer.writeheader()
        for clip_id, row in per_clip.items():
            writer.writerow({"clip_id": clip_id, **{k: f"{v:.6g}" for k, v in row.items()}})

    print(f"==> {args.tag} on {args.dataset} ({clip_set}): {len(per_clip)} clips scored, {len(missing)} missing")
    for name, value in sorted(metrics.items()):
        print(f"  {name:28s} {value:10.4f}")
    print(f"==> written {results_dir / clip_set}.json and .csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
