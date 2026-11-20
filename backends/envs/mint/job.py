"""The MINT job: one staged video in, `pose_export.npz` out. Runs in the MINT env (run_job.sh), on one GPU.

    run_job.sh --video <input.mp4> --out <dir>

Wraps the pinned upstream (third_party/wuji-ego-mint) without changing it: its engine over the whole video in
32-frame windows with chunked cameras and the smooth hand mode, its camera decoder and its MANO decoder. The export
layout is described in backends/mint.py, which reads it.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from download_models import SOURCE_REVISION, verify_checkpoint

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "third_party" / "wuji-ego-mint"
# GPU memory kept free for the model and the forward pass (peak about 9 GB), and the frames per host-to-GPU copy
# when preprocessing on the GPU.
GPU_RESERVE_BYTES = 12 * 2**30
PREPROCESS_CHUNK = 256
MANO_BATCH = 128
# The decoded frame count may differ a little from the staged one (OpenCV can drop the last frame of an H.264
# stream); the same tolerance as backends/base.py, which the adapter applies to the export.
FRAME_COUNT_TOLERANCE_MIN = 10
FRAME_COUNT_TOLERANCE_RATIO = 0.005


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", type=Path, required=True, help="the staged mp4, with its .json next to it")
    parser.add_argument("--out", type=Path, required=True, help="the result folder")
    parser.add_argument("--models", type=Path, required=True, help="folder filled by download_models.py")
    args = parser.parse_args()
    video, out, models = args.video.resolve(), args.out.resolve(), args.models.resolve()
    timings: dict[str, float | bool | int] = {}

    # The recipe is the pinned source and checkpoint; refuse to run anything else under its name.
    checkpoint = models / "model.safetensors"
    try:
        revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain"], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"Cannot check the MINT source: {SOURCE} must be a git checkout and git on the PATH"
        ) from error
    if revision != SOURCE_REVISION or changes:
        raise ValueError(f"MINT source must be the unmodified revision {SOURCE_REVISION}: git submodule update --init")
    if not verify_checkpoint(models):
        raise ValueError("MINT checkpoint missing or changed; run download_models.py")
    for side in ("LEFT", "RIGHT"):
        if not (models / "mano" / f"MANO_{side}.pkl").is_file():
            raise FileNotFoundError(f"Missing MANO_{side}.pkl; run download_models.py")

    # Upstream's own import roots: the repo, its model code and the libraries vendored with it (the engine adds the
    # last two itself, but only once it is built).
    for root in (SOURCE, SOURCE / "model_train", SOURCE / "model_train" / "_vendor"):
        sys.path.insert(0, str(root))
    import torch
    from data.transforms import preprocess_frames
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
    from mint.inference.engine import StudentEngine
    from mint.inference.video import read_video
    from mint.visualization import mano
    from mint.visualization.render import hands_to_world, prediction_to_hands

    if not torch.cuda.is_available():
        raise RuntimeError("MINT requires a CUDA GPU; launch inside a GPU allocation")
    torch.manual_seed(42)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))  # run_job.sh sets it for every math library
    # Point the upstream MANO loader at our model folder instead of linking assets into its checkout.
    mano._MANO_DIR = mano._MANO_RIGHT_DIR = mano._MANO_LEFT_DIR = models / "mano"

    print("==> Loading the model...", flush=True)
    start = time.perf_counter()
    # Build the weights on the GPU: the engine otherwise initialises a 4.5 GB random model on the CPU first.
    with torch.device("cuda"):
        engine = StudentEngine(
            str(SOURCE / "configs/training/mint_step2.yaml"),
            ckpt=str(checkpoint),
            devices="cuda:0",
            window=32,
            compile_mode="off",
            fp8_mode="off",
        )
    torch.cuda.synchronize()
    timings["model_load_s"] = time.perf_counter() - start

    print(f"==> Decoding {video}...", flush=True)
    info = json.loads(video.with_suffix(".json").read_text())
    start = time.perf_counter()
    frames = read_video(video, max_frames=None, target_fps=None).frames_rgb
    staged, n = info["n_frames"], len(frames)
    if abs(n - staged) > max(FRAME_COUNT_TOLERANCE_MIN, FRAME_COUNT_TOLERANCE_RATIO * staged):
        raise ValueError(f"MINT decoded {n} frames, the staged video has {staged}")
    info.update(n_frames=n, staged_n_frames=staged)  # the export's frame axis is the decoded one
    timings["decode_s"] = time.perf_counter() - start

    print(f"==> Inference on {n} frames...", flush=True)
    start = time.perf_counter()
    # The engine converts the whole video to float32 on the CPU (5 s per 60 s of video). Its own conversion, run on
    # the GPU chunk by chunk, gives the same values in 0.1 s. Without room for the tensor the engine does it.
    height, width = engine.size_hw
    on_gpu = n * 3 * height * width * 4 + GPU_RESERVE_BYTES < torch.cuda.mem_get_info()[0]
    if on_gpu:
        tensor = torch.empty((n, 3, height, width), dtype=torch.float32, device="cuda")
        for first in range(0, n, PREPROCESS_CHUNK):
            chunk = torch.from_numpy(frames[first : first + PREPROCESS_CHUNK]).cuda()
            tensor[first : first + PREPROCESS_CHUNK] = preprocess_frames(chunk, (height, width))
        frames = tensor
    prediction = engine.predict(
        frames, cam_mode="chunked", window_batch_size=1, hand_mode="smooth", preprocessed=on_gpu
    )
    del frames
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    timings["inference_s"] = time.perf_counter() - start
    timings["gpu_preprocess"] = on_gpu

    # Upstream's camera decoder returns OpenCV world-to-camera extrinsics; the pose format wants camera-to-world.
    extrinsic, intrinsics = pose_encoding_to_extri_intri(
        torch.from_numpy(prediction["pose_enc"])[None], image_size_hw=(info["height"], info["width"])
    )
    w2c = np.tile(np.eye(4), (n, 1, 1))
    w2c[:, :3, :4] = extrinsic[0].numpy()
    camera = np.linalg.inv(w2c)
    if prediction.get("hand_confidence") is None:
        raise ValueError("MINT returned no hand presence; the checkpoint must have the presence head")
    confidence = np.asarray(prediction["hand_confidence"], dtype=np.float64)
    if confidence.shape != (n, 2) or not np.isfinite(confidence).all():
        raise ValueError("MINT hand presence does not match the video's frames")

    print("==> Decoding the hands (MANO)...", flush=True)
    start = time.perf_counter()
    hands = prediction_to_hands(prediction["hand"])
    # Upstream's renderer uses the clip-mean hand shape; do the same, but in batches so GPU memory does not grow
    # with the clip's length.
    for values in hands.values():
        values["betas"] = np.repeat(values["betas"].mean(0, keepdims=True), n, axis=0)
    joints = np.empty((n, 2, 21, 3), dtype=np.float32)
    for first in range(0, n, MANO_BATCH):
        end = min(n, first + MANO_BATCH)
        batch = {side: {key: value[first:end] for key, value in values.items()} for side, values in hands.items()}
        world = hands_to_world(batch, camera[first:end], average_shape=False)
        for i, side in enumerate(("left", "right")):
            joints[first:end, i] = world[side]["joints"]
    timings["mano_s"] = time.perf_counter() - start
    timings["gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "pose_export.npz",
        format=np.str_("khora_mint_v1"),
        source_info=np.str_(json.dumps(info)),
        camera_to_world=camera,
        joints_world=joints,
        confidence=confidence,
        hand_camera=prediction["hand"],
        intrinsics_per_frame=intrinsics[0].numpy(),
        timings=np.str_(json.dumps(timings)),
        model_timings=np.str_(json.dumps(prediction.get("_timings", {}))),
    )
    print(f"==> Exported {out / 'pose_export.npz'}: {n} frames; {json.dumps(timings)}", flush=True)


if __name__ == "__main__":
    main()
