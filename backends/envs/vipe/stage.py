"""The ViPE camera stage: one staged video in, a metric camera trajectory out. Runs in the ViPE env, on one GPU.

    stage.py --video <input.mp4> --out <stage dir> --models <cache dir> [--intrinsics fx,fy,cx,cy] [--max-width <px>]

Runs the pinned upstream (third_party/vipe) `default` pipeline as `vipe infer` does, with two changes:

- no dense depth (`post.depth_align_model` is null): the trajectory and its metric scale come from SLAM with the
  UniDepth keyframe prior, which is all the hand backends need;
- the clip's calibration, when given, replaces GeoCalib's estimate (`init.intrinsics=gt`, so bundle adjustment
  keeps the focal length fixed); without one upstream's GeoCalib estimate is used, as upstream does.

Frames wider than `--max-width` are downscaled first (ffmpeg): SLAM works at about 512x384 anyway and upstream keeps
every full frame in host memory. Weights upstream downloads at first use land under `--models` (torch hub and
Hugging Face caches). Writes `camera.npz` in the `khora_camera_v1` layout: camera_to_world (T, 4, 4) OpenCV axes,
`valid` (T,) for the frames SLAM covered, `intrinsics` (4,) in the clip's own pixels.
"""

import argparse
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # backends/envs: the shared tolerance module
from tolerance import frame_counts_match  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "third_party" / "vipe"
SOURCE_REVISION = "ead2e008bc055310121736a49ff306bba50d10dc"  # third_party/vipe
PIPELINE = "default"
DEFAULT_MAX_WIDTH = 960
STAGE_RECIPE = f"vipe-{PIPELINE}-{SOURCE_REVISION[:7]}"  # the stage folder's name under a clip's _stages


def check_source() -> None:
    try:
        head = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain"], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"Cannot check the ViPE source: {SOURCE} must be a git checkout") from error
    if head != SOURCE_REVISION or changes:
        raise ValueError(f"ViPE source must be the unmodified revision {SOURCE_REVISION}")


def downscale(video: Path, target: Path, width: int, height: int, max_width: int, rate: float) -> tuple[Path, float]:
    """A copy of the video at most `max_width` wide (even sizes), and the factor its pixels are scaled by."""
    if width <= max_width:
        return video, 1.0
    new_width = max_width // 2 * 2
    new_height = round(height * new_width / width) // 2 * 2
    if not target.is_file():
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required on PATH to downscale the video for ViPE")
        subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(video), "-vf", f"scale={new_width}:{new_height}:flags=bilinear",
             "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", "-r", f"{rate:g}", str(target)],
            check=True,
        )  # fmt: skip
    return target, new_width / width


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", type=Path, required=True, help="the staged mp4, with its .json next to it")
    parser.add_argument("--out", type=Path, required=True, help="the stage folder; camera.npz lands here")
    parser.add_argument("--models", type=Path, required=True, help="where upstream's downloaded weights live")
    parser.add_argument("--intrinsics", default=None, help="fx,fy,cx,cy of the clip in its own pixels (pinhole)")
    parser.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH, help="downscale wider frames to this")
    args = parser.parse_args()
    video, out, models = args.video.resolve(), args.out.resolve(), args.models.resolve()
    timings: dict[str, float] = {}
    check_source()

    info = json.loads(video.with_suffix(".json").read_text())
    staged, width, height = int(info["n_frames"]), int(info["width"]), int(info["height"])
    rate = float(info["fps"] or 30.0)
    out.mkdir(parents=True, exist_ok=True)
    source, factor = downscale(video, out / "input_small.mp4", width, height, args.max_width, rate)
    calib = None
    if args.intrinsics:
        calib = np.array([float(value) for value in args.intrinsics.split(",")]) * factor

    # Upstream's caches: torch hub (DROID, GeoCalib, SAM, DeAOT, GroundingDINO) and Hugging Face (UniDepth, BERT).
    os.environ["TORCH_HOME"] = str(models / "torch")
    os.environ["HF_HOME"] = str(models / "hf")
    os.environ.setdefault("XDG_CACHE_HOME", str(models / "xdg"))
    import torch
    from vipe import make_pipeline
    from vipe.config import parse_typed_config
    from vipe.pipeline import default as default_pipeline
    from vipe.pipeline.processors import IntrinsicEstimationProcessor
    from vipe.streams.base import ProcessedVideoStream
    from vipe.streams.raw_mp4_stream import RawMp4Stream
    from vipe.utils.cameras import CameraType

    if not torch.cuda.is_available():
        raise RuntimeError("ViPE requires a CUDA GPU; launch inside a GPU allocation")

    overrides = [
        f"pipeline={PIPELINE}",
        f"pipeline.output.path={out / 'vipe'}",
        "pipeline.output.save_artifacts=true",
        "pipeline.output.save_viz=false",
        "pipeline.post.depth_align_model=null",
    ]
    if calib is not None:
        overrides.append("pipeline.init.intrinsics=gt")
        fx, fy, cx, cy = calib

        class KnownIntrinsicsProcessor(IntrinsicEstimationProcessor):
            """The clip's own calibration in place of GeoCalib's estimate (square pixels, centred, like upstream's)."""

            def __init__(self, video_stream, gap_sec: float = 1.0, camera_type=CameraType.PINHOLE, model_cache=None):
                super().__init__(video_stream, gap_sec)
                if camera_type != CameraType.PINHOLE:
                    raise ValueError("a given calibration needs the pinhole camera type")
                frame_height = video_stream.frame_size()[0]
                self.fov_y = 2 * math.atan(frame_height / (2 * float(np.mean([fx, fy]))))
                self.camera_type = camera_type

        default_pipeline.GeoCalibIntrinsicsProcessor = KnownIntrinsicsProcessor
    config = parse_typed_config("default", hydra_args=overrides)

    print(
        f"==> ViPE {PIPELINE} on {source.name} ({'given' if calib is not None else 'GeoCalib'} intrinsics)...",
        flush=True,
    )
    start = time.perf_counter()
    pipeline = make_pipeline(config.pipeline)
    stream = ProcessedVideoStream(RawMp4Stream(source), []).cache(desc="Reading video stream")
    n = len(stream)
    if n == 0 or not frame_counts_match(n, staged):
        raise ValueError(f"ViPE decoded {n} frames, the staged video has {staged}")
    pipeline.run(stream)
    torch.cuda.synchronize()
    timings["vipe_s"] = time.perf_counter() - start
    timings["gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30

    name = source.stem
    with np.load(out / "vipe" / "pose" / f"{name}.npz") as poses:
        matrices, inds = np.asarray(poses["data"], np.float64), np.asarray(poses["inds"], int)
    with np.load(out / "vipe" / "intrinsics" / f"{name}.npz") as k_file:
        k = np.asarray(k_file["data"], np.float64)
    ba_residual = None
    meta = out / "vipe" / "vipe" / f"{name}_info.pkl"
    if meta.is_file():
        ba_residual = float(pickle.loads(meta.read_bytes()).get("ba_residual", np.nan))
    camera = np.tile(np.eye(4), (n, 1, 1))
    valid = np.zeros(n, bool)
    keep = (inds >= 0) & (inds < n)
    camera[inds[keep]] = matrices[keep]
    valid[inds[keep]] = np.isfinite(matrices[keep]).all(axis=(1, 2))
    if not valid.any():
        raise RuntimeError("ViPE returned no camera pose")
    # Frames SLAM did not cover take the nearest covered pose, so the trajectory has no holes; `valid` says which.
    covered = np.flatnonzero(valid)
    nearest = covered[np.abs(np.arange(n)[:, None] - covered[None, :]).argmin(axis=1)]
    camera = camera[nearest]
    intrinsics = calib / factor if calib is not None else np.median(k, axis=0) / factor
    info.update(n_frames=n, staged_n_frames=staged, stage="vipe", slam_width=round(width * factor))

    np.savez_compressed(
        out / "camera.npz",
        format=np.str_("khora_camera_v1"),
        source_info=np.str_(json.dumps(info)),
        camera_to_world=camera,
        valid=valid,
        intrinsics=np.asarray(intrinsics, np.float64),
        focal_given=calib is not None,
        scale=1.0,
        extras=np.str_(
            json.dumps(
                dict(
                    scale_source="vipe_unidepth_prior",
                    ba_residual=ba_residual,
                    pipeline=PIPELINE,
                    estimated_intrinsics=(np.median(k, axis=0) / factor).tolist(),
                )
            )
        ),  # fmt: skip
        timings=np.str_(json.dumps(timings)),
    )
    print(f"==> Wrote {out / 'camera.npz'}: {int(valid.sum())}/{n} frames; {json.dumps(timings)}", flush=True)


if __name__ == "__main__":
    main()
