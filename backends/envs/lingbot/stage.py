"""The LingBot-Map camera stage: one staged video in, an up-to-scale trajectory and sampled depth maps out.

    stage.py --video <input.mp4> --out <stage dir> --models <dir> [--depth-samples <n>]

Runs the pinned upstream (third_party/lingbot-map) in its streaming mode, as its demo does: every frame resized to
518 px wide, the first 8 frames as scale frames, then one frame at a time with the KV cache, keyframes every
ceil(n / 320) frames so the cache never holds more than the 320 views the model was trained on. Attention runs
through PyTorch (upstream's `use_sdpa`), not FlashInfer, so nothing is compiled.

The model takes no intrinsics and predicts a scene up to one global scale. This stage writes

    camera_raw.npz      camera_to_world (T, 4, 4) OpenCV axes, up to scale; intrinsics_per_frame (T, 4) fx fy cx cy
                        predicted, in the clip's own pixels; is_keyframe (T,)
    depth_samples.npz   `depth` (K, h, w) z-depth and `conf` (K, h, w) at `frames` (K,) spread over the clip, at the
                        model's working size (`size` = w, h), for the metric alignment that follows
                        (backends/envs/hawor/metric_scale.py, Metric3D in the HaWoR env writes camera.npz).
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # backends/envs: the shared tolerance module
from download_models import SOURCE, SOURCE_REVISION, verify_models  # noqa: E402
from tolerance import frame_counts_match  # noqa: E402

CHECKPOINT = "lingbot-map.pt"
STAGE_RECIPE = f"lingbot-stream-{SOURCE_REVISION[:7]}-metric3d"  # the stage folder's name under a clip's _stages
IMAGE_SIZE = 518  # upstream's working width
PATCH = 14
SCALE_FRAMES = 8
TRAINED_VIEWS = 320  # upstream: keep the KV cache within the training length
MAX_FRAME_NUM = 1024


def working_size(width: int, height: int) -> tuple[int, int]:
    """Upstream's `crop` preprocessing: width 518, height rounded to the patch size (and cropped to 518 if taller)."""
    new_h = round(height * IMAGE_SIZE / width / PATCH) * PATCH
    return IMAGE_SIZE, min(new_h, IMAGE_SIZE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", type=Path, required=True, help="the staged mp4, with its .json next to it")
    parser.add_argument("--out", type=Path, required=True, help="the stage folder")
    parser.add_argument("--models", type=Path, required=True, help="folder filled by download_models.py")
    parser.add_argument("--depth-samples", type=int, default=24, help="frames whose depth is kept for the scale")
    args = parser.parse_args()
    video, out, models = args.video.resolve(), args.out.resolve(), args.models.resolve()
    timings: dict[str, float] = {}

    try:
        revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain"], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"Cannot check the LingBot-Map source: {SOURCE} must be a git checkout") from error
    if revision != SOURCE_REVISION or changes:
        raise ValueError(f"LingBot-Map source must be the unmodified revision {SOURCE_REVISION}")
    bad = verify_models(models)
    if bad:
        raise ValueError(f"LingBot-Map weights missing or changed ({', '.join(bad)}); run download_models.py")

    import torch
    from lingbot_map.models.gct_stream import GCTStream
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri

    if not torch.cuda.is_available():
        raise RuntimeError("LingBot-Map requires a CUDA GPU; launch inside a GPU allocation")
    device = torch.device("cuda")
    torch.manual_seed(42)

    info = json.loads(video.with_suffix(".json").read_text())
    staged, width, height = int(info["n_frames"]), int(info["width"]), int(info["height"])
    w, h = working_size(width, height)
    full_h = round(height * IMAGE_SIZE / width / PATCH) * PATCH  # before the centre crop, if any
    crop_top = (full_h - h) // 2

    print(f"==> Decoding {staged} frames at {w}x{h}...", flush=True)
    start = time.perf_counter()
    capture = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.resize(frame, (IMAGE_SIZE, full_h), interpolation=cv2.INTER_CUBIC)[crop_top : crop_top + h]
        frames.append(frame[:, :, ::-1].copy())
    capture.release()
    n = len(frames)
    if n == 0 or not frame_counts_match(n, staged):
        raise ValueError(f"LingBot-Map decoded {n} frames, the staged video has {staged}")
    images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div_(255.0)  # (n, 3, h, w) in [0, 1]
    del frames
    timings["decode_s"] = time.perf_counter() - start

    print("==> Loading the model...", flush=True)
    start = time.perf_counter()
    model = GCTStream(
        img_size=IMAGE_SIZE,
        patch_size=PATCH,
        enable_3d_rope=True,
        max_frame_num=MAX_FRAME_NUM,
        kv_cache_sliding_window=64,
        kv_cache_scale_frames=SCALE_FRAMES,
        kv_cache_cross_frame_special=True,
        kv_cache_include_scale_frames=True,
        use_sdpa=True,
    )
    checkpoint = torch.load(models / CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=False)
    model = model.to(device).eval()
    timings["load_s"] = time.perf_counter() - start

    keyframe_interval = 1 if n <= TRAINED_VIEWS else math.ceil(n / TRAINED_VIEWS)
    print(f"==> Streaming inference over {n} frames (keyframe interval {keyframe_interval})...", flush=True)
    start = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        predictions = model.inference_streaming(
            images,
            num_scale_frames=SCALE_FRAMES,
            keyframe_interval=keyframe_interval,
            output_device=torch.device("cpu"),
        )
    torch.cuda.synchronize()
    timings["inference_s"] = time.perf_counter() - start
    timings["gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30

    extrinsics, intrinsics = pose_encoding_to_extri_intri(predictions["pose_enc"].float(), (h, w))
    extrinsics = extrinsics[0].numpy().astype(np.float64)  # (n, 3, 4) camera-to-world
    k = intrinsics[0].numpy().astype(np.float64)  # (n, 3, 3) in working pixels
    camera = np.tile(np.eye(4), (n, 1, 1))
    camera[:, :3, :] = extrinsics
    # Back to the clip's pixels: x follows the width, y the (uncropped) height, the crop shifts cy.
    sx, sy = width / w, height / full_h
    per_frame = np.stack([k[:, 0, 0] * sx, k[:, 1, 1] * sy, k[:, 0, 2] * sx, (k[:, 1, 2] + crop_top) * sy], axis=1)
    is_keyframe = np.asarray(predictions["is_keyframe"])[0] if "is_keyframe" in predictions else np.ones(n, bool)
    depth = predictions["depth"][0, ..., 0].float().numpy()  # (n, h, w)
    conf = predictions["depth_conf"][0].float().numpy()
    samples = np.unique(np.linspace(0, n - 1, min(args.depth_samples, n)).round().astype(int))

    out.mkdir(parents=True, exist_ok=True)
    info.update(n_frames=n, staged_n_frames=staged, working_width=w, working_height=h, crop_top=crop_top)
    np.savez_compressed(
        out / "camera_raw.npz",
        format=np.str_("khora_lingbot_camera_v1"),
        source_info=np.str_(json.dumps(info)),
        camera_to_world=camera,
        intrinsics_per_frame=per_frame,
        is_keyframe=is_keyframe,
        keyframe_interval=keyframe_interval,
        timings=np.str_(json.dumps(timings)),
    )
    np.savez_compressed(
        out / "depth_samples.npz",
        frames=samples,
        depth=depth[samples].astype(np.float32),
        conf=conf[samples].astype(np.float32),
        size=np.array([w, h]),
        crop_top=crop_top,
        full_height=full_h,
    )
    print(f"==> Wrote {out / 'camera_raw.npz'}: {n} frames; {json.dumps(timings)}", flush=True)


if __name__ == "__main__":
    main()
