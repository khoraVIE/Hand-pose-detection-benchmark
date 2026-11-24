"""Put an up-to-scale camera trajectory on the metric scale with Metric3D depth. Runs in the HaWoR env, on one GPU.

    metric_scale.py --video <input.mp4> --stage <dir> --models <hawor models> --intrinsics fx,fy,cx,cy

Reads the LingBot-Map stage's `camera_raw.npz` and `depth_samples.npz` (backends/envs/lingbot/stage.py), predicts
metric depth with Metric3D v2 (the model and weights HaWoR ships, with the clip's calibration) on the same sampled
frames, fits one scale per frame with HaWoR's robust depth alignment (`est_scale_hybrid`: iterative median, then a
robust least squares) on the pixels LingBot-Map is confident about, and takes the median over the frames, as HaWoR
does for its SLAM depth. Writes `camera.npz` (the `khora_camera_v1` layout, translations scaled) and `scale.json`.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "third_party" / "HaWoR"
METRIC3D_WEIGHTS = "thirdparty/Metric3D/weights/metric_depth_vit_large_800k.pth"
CONFIDENCE = 1.5  # upstream's viewer threshold on LingBot-Map's depth confidence (expp1 activation, >= 1)
NEAR, FAR = 0.3, 6.0  # metres of Metric3D depth that take part in the fit (indoor, egocentric)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", type=Path, required=True, help="the staged mp4")
    parser.add_argument("--stage", type=Path, required=True, help="the LingBot-Map stage folder")
    parser.add_argument("--models", type=Path, required=True, help="the HaWoR model folder (Metric3D weights)")
    parser.add_argument("--intrinsics", required=True, help="fx,fy,cx,cy of the clip, in its own pixels")
    args = parser.parse_args()
    video, stage, models = args.video.resolve(), args.stage.resolve(), args.models.resolve()
    calib = np.array([float(value) for value in args.intrinsics.split(",")])
    timings: dict[str, float] = {}

    with np.load(stage / "camera_raw.npz", allow_pickle=False) as raw:
        if str(raw["format"]) != "khora_lingbot_camera_v1":
            raise ValueError("Unsupported LingBot-Map camera file")
        info = json.loads(str(raw["source_info"]))
        camera = np.asarray(raw["camera_to_world"], np.float64)
        predicted_k = np.asarray(raw["intrinsics_per_frame"], np.float64)
        is_keyframe = np.asarray(raw["is_keyframe"])
        stage_timings = json.loads(str(raw["timings"]))
    with np.load(stage / "depth_samples.npz", allow_pickle=False) as samples:
        frames = np.asarray(samples["frames"], int)
        depth = np.asarray(samples["depth"], np.float32)
        conf = np.asarray(samples["conf"], np.float32)
        w, h = (int(value) for value in samples["size"])
        crop_top, full_h = int(samples["crop_top"]), int(samples["full_height"])

    for root in (SOURCE, SOURCE / "thirdparty/Metric3D"):
        sys.path.insert(0, str(root))
    os.chdir(models)  # Metric3D's config names its weights relative to the working directory
    import torch
    from lib.pipeline.est_scale import est_scale_hybrid
    from metric import Metric3D

    if not torch.cuda.is_available():
        raise RuntimeError("Metric3D requires a CUDA GPU; launch inside a GPU allocation")
    print("==> Loading Metric3D...", flush=True)
    start = time.perf_counter()
    metric = Metric3D(METRIC3D_WEIGHTS)
    timings["load_s"] = time.perf_counter() - start

    print(f"==> Metric depth on {len(frames)} frames, aligning LingBot-Map's depth...", flush=True)
    start = time.perf_counter()
    capture = cv2.VideoCapture(str(video))
    scales = []
    for i, frame_index in enumerate(frames):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = capture.read()
        if not ok:
            print(f"    frame {frame_index}: not decodable, skipped")
            continue
        metric_depth = metric(frame[:, :, ::-1].copy(), calib.copy())
        # Onto LingBot-Map's working grid: the same resize, then the same centre crop.
        metric_depth = cv2.resize(metric_depth, (w, full_h), interpolation=cv2.INTER_NEAREST)[crop_top : crop_top + h]
        unsure = (conf[i] < CONFIDENCE).astype(np.uint8)  # est_scale_hybrid drops pixels where the mask is set
        scale = est_scale_hybrid(depth[i].astype(np.float64), metric_depth.astype(np.float64), sigma=0.5,
                                 msk=unsure, near_thresh=NEAR, far_thresh=FAR)  # fmt: skip
        if np.isfinite(scale) and scale > 0:
            scales.append(float(scale))
    capture.release()
    timings["scale_s"] = time.perf_counter() - start
    if not scales:
        raise RuntimeError("Metric3D alignment found no usable frame")
    scale = float(np.median(scales))
    spread = float(np.percentile(scales, 75) / np.percentile(scales, 25)) if len(scales) > 3 else float("nan")
    print(f"==> Scale {scale:.4f} (median of {len(scales)}; interquartile ratio {spread:.3f})", flush=True)

    camera[:, :3, 3] *= scale
    n = len(camera)
    timings.update({f"lingbot_{key}": value for key, value in stage_timings.items()})
    np.savez_compressed(
        stage / "camera.npz",
        format=np.str_("khora_camera_v1"),
        source_info=np.str_(json.dumps(dict(info, stage="lingbot"))),
        camera_to_world=camera,
        valid=np.ones(n, bool),
        intrinsics=calib,
        focal_given=True,
        scale=scale,
        extras=np.str_(
            json.dumps(
                dict(
                    scale_source="metric3d_v2",
                    scale_frames=len(scales),
                    scale_iqr_ratio=spread,
                    keyframes=int(is_keyframe.sum()),
                    predicted_intrinsics_median=np.median(predicted_k, axis=0).tolist(),
                )
            )
        ),  # fmt: skip
        timings=np.str_(json.dumps(timings)),
    )
    (stage / "scale.json").write_text(json.dumps(dict(scale=scale, per_frame=scales, frames=frames.tolist())) + "\n")
    print(f"==> Wrote {stage / 'camera.npz'}", flush=True)


if __name__ == "__main__":
    main()
