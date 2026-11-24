"""Run one pose backend on clips of one dataset and save its predictions in the canonical pose format.

    python run.py --backend mint --dataset egodex --clips smoke
    python run.py --backend mint --dataset egodex --clips smoke --dry-run
    python run.py --backend mint --dataset egodex --tag mint_p02 --opt presence_threshold=0.2

Writes, under <out>/<tag>/<dataset>/:

    <clip_id>.npz     the prediction (pose_format.py)
    <clip_id>.json    the run record: backend, version, wall time, video length, GPU

and the backend's job files (staged video, job log, raw export) under <out>/_jobs/<dataset>/<clip_id>/<job>/,
where <job> names the backend and its job recipe. The job folder is shared by every tag: a variant that only
changes how the export is read (`--tag mint_p02 --opt presence_threshold=0.2`) reuses the finished job, and the
backends that share a stage find each other's files next to their own.

Then score them with `python -m exp.evaluate` (same --tag, --dataset and --clips). A clip that already has a
prediction is skipped; --overwrite runs it again from an empty job folder (deleting this backend's job in the
shared clip folder, nothing else), so its wall time is a full run's.
"""

import argparse
import json
import shutil
import subprocess
import time
from datetime import date
from pathlib import Path

import yaml

from backends import BACKENDS, JobBackend
from data_provider import DATASETS, open_dataset, select_clips
from pose_format import save

REPO = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--clips", default="smoke", help="a clip set of data_provider/manifest.yaml, 'all', or ids")
    parser.add_argument("--data-root", default="data", help="folder the datasets were downloaded under")
    parser.add_argument("--out", default="out", help="folder for predictions and job files")
    parser.add_argument("--tag", default=None, help="name of this run in out/ and results/ (default: the backend)")
    parser.add_argument("--job-cmd", default=None, help="job command, e.g. to wrap the backend's launcher in srun")
    parser.add_argument(
        "--job-launcher", default=None, help="prefix put in front of the backend's own launcher (JOB_LAUNCHER)"
    )
    parser.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE", help="a backend setting")
    parser.add_argument("--overwrite", action="store_true", help="run clips again that already have a prediction")
    parser.add_argument("--dry-run", action="store_true", help="print what would run, touch nothing")
    args = parser.parse_args(argv)

    options = {key: yaml.safe_load(value) for key, value in (item.split("=", 1) for item in args.opt)}
    if args.job_cmd:
        options["cmd"] = args.job_cmd
    elif args.job_launcher and hasattr(BACKENDS[args.backend], "default_cmd"):
        options["cmd"] = f"{args.job_launcher} {REPO / BACKENDS[args.backend].default_cmd}"
    backend = BACKENDS[args.backend](**options)
    dataset = open_dataset(args.dataset, args.data_root)
    clip_ids = select_clips(dataset, args.clips)
    out_dir = Path(args.out) / (args.tag or args.backend) / args.dataset
    print(f"==> {backend.name} ({backend.version}) on {len(clip_ids)} {dataset.name} clips -> {out_dir}")

    gpu = None
    if not args.dry_run and shutil.which("nvidia-smi"):
        query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
        gpu = subprocess.run(query, capture_output=True, text=True).stdout.strip().splitlines()[0]

    failed = []
    for clip_id in clip_ids:
        pose_file, work = out_dir / f"{clip_id}.npz", Path(args.out) / "_jobs" / args.dataset / clip_id
        if args.dry_run:
            print(f"[{clip_id}] -> {pose_file}\n{backend.plan(work)}")
            continue
        if pose_file.is_file() and not args.overwrite:
            print(f"[{clip_id}] has a prediction, skipped (--overwrite to run it again)")
            continue
        if args.overwrite and isinstance(backend, JobBackend):
            shutil.rmtree(backend.paths(work)[0], ignore_errors=True)  # this backend's job; the clip's others stay
        started = time.time()
        try:
            clip = dataset.load_clip(clip_id)
            pose = backend.run(clip, dataset, work)
            save(pose, pose_file)
        except Exception as error:  # one bad clip must not stop the others; it is reported and fails the run
            failed.append(clip_id)
            print(f"[{clip_id}] FAILED: {type(error).__name__}: {error}")
            continue
        record = {
            "clip_id": clip_id,
            "backend": backend.name,
            "version": backend.version,
            "date": date.today().isoformat(),
            "wall_s": round(time.time() - started, 1),
            "video_s": round(pose.n_frames / pose.fps, 2),
            "n_frames": pose.n_frames,
            "gpu": gpu,
        }
        pose_file.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")
        print(f"[{clip_id}] {record['n_frames']} frames in {record['wall_s']:.0f} s")
    if failed:
        print(f"==> {len(failed)} of {len(clip_ids)} clips failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
