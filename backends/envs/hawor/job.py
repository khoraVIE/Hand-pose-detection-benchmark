"""The HaWoR job: one staged video in, `pose_export.npz` out. Runs in the HaWoR env (run_job.sh), on one GPU.

    run_job.sh --video <input.mp4> --out <dir> [--focal <px>] [--slam-buffer <n>]

Wraps the pinned upstream (third_party/HaWoR) without changing it: the four stages of its demo.py in order, with
their own caching under the result folder (a stage that finished is not run again):

1. `detect_track_video`: frames to JPEGs at 30 fps, WiLoR's detector tracks the hands;
2. `hawor_motion_estimation`: HaWoR on every tracked span, 16 frames at a time, camera-space MANO parameters
   and the hand masks SLAM needs;
3. `hawor_slam`: masked DROID-SLAM over every frame, Metric3D on the keyframes for the metric scale;
4. `hawor_infiller`: the camera-space hands to the SLAM world frame, then the infiller writes a hand on every
   frame the model did not see (`valid` is 1 everywhere afterwards; `detected` says which frames were seen).

The joints come from upstream's MANO layers on the world-space parameters. The export layout is described in
backends/hawor.py, which reads it. The focal length is the clip's; without one upstream assumes 600 px.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from download_models import SOURCE_REVISION, verify_models

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "third_party" / "HaWoR"
UPSTREAM_FOCAL = 600.0  # upstream's fallback when no focal length is given
UPSTREAM_SLAM_BUFFER = 512
# The extracted frame count may differ a little from the staged one; the same tolerance as backends/base.py,
# which the adapter applies to the export.
FRAME_COUNT_TOLERANCE_MIN = 10
FRAME_COUNT_TOLERANCE_RATIO = 0.005


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", type=Path, required=True, help="the staged mp4, with its .json next to it")
    parser.add_argument("--out", type=Path, required=True, help="the result folder")
    parser.add_argument("--models", type=Path, required=True, help="folder filled by download_models.py")
    parser.add_argument("--focal", type=float, default=None, help="the clip's focal length in pixels")
    parser.add_argument("--slam-buffer", type=int, default=UPSTREAM_SLAM_BUFFER, help="DROID's keyframe buffer")
    args = parser.parse_args()
    video, out, models = args.video.resolve(), args.out.resolve(), args.models.resolve()
    if args.focal is not None and not args.focal > 0:
        raise ValueError("--focal must be positive")
    if args.slam_buffer < 64:
        raise ValueError("--slam-buffer must be at least 64 keyframes")
    timings: dict[str, float | int] = {}

    # The recipe is the pinned source and weights; refuse to run anything else under its name.
    try:
        revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain"], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"Cannot check the HaWoR source: {SOURCE} must be a git checkout and git on the PATH"
        ) from error
    if revision != SOURCE_REVISION or changes:
        raise ValueError(
            f"HaWoR source must be the unmodified revision {SOURCE_REVISION}: "
            "git submodule update --init --recursive third_party/HaWoR"
        )
    bad = verify_models(models)
    if bad:
        raise ValueError(f"HaWoR weights missing or changed ({', '.join(bad)}); run download_models.py")

    # Upstream reads its weights and MANO files by paths relative to the working directory, and writes its
    # working files next to the video: the model folder is the former, a link to the video in the result folder
    # keeps the latter under it.
    out.mkdir(parents=True, exist_ok=True)
    link = out / "input.mp4"
    if not link.exists():
        link.symlink_to(os.path.relpath(video, out))
    info = json.loads(video.with_suffix(".json").read_text())
    # Upstream's import roots: its repo, and DROID-SLAM's two folders that its SLAM module adds relative to the
    # working directory (which is the model folder here, not the checkout).
    for root in (SOURCE, SOURCE / "thirdparty/DROID-SLAM", SOURCE / "thirdparty/DROID-SLAM/droid_slam"):
        sys.path.insert(0, str(root))
    os.chdir(models)
    import torch
    from hawor.utils.process import run_mano, run_mano_left
    from lib.eval_utils.custom_utils import load_slam_cam
    from lib.pipeline import masked_droid_slam
    from scripts.scripts_test_video.detect_track_video import detect_track_video
    from scripts.scripts_test_video.hawor_slam import hawor_slam
    from scripts.scripts_test_video.hawor_video import hawor_infiller, hawor_motion_estimation

    if not torch.cuda.is_available():
        raise RuntimeError("HaWoR requires a CUDA GPU; launch inside a GPU allocation")
    torch.manual_seed(42)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))  # run_job.sh sets it for every math library
    masked_droid_slam.args.buffer = args.slam_buffer
    upstream = argparse.Namespace(
        img_focal=args.focal,
        video_path=str(link),
        input_type="file",
        checkpoint=str(models / "weights/hawor/checkpoints/hawor.ckpt"),
        infiller_weight=str(models / "weights/hawor/checkpoints/infiller.pt"),
        vis_mode="world",
    )

    print("==> Detecting and tracking the hands...", flush=True)
    start = time.perf_counter()
    start_idx, end_idx, seq_folder, imgfiles = detect_track_video(upstream)
    n, staged = len(imgfiles), info["n_frames"]
    if abs(n - staged) > max(FRAME_COUNT_TOLERANCE_MIN, FRAME_COUNT_TOLERANCE_RATIO * staged):
        raise ValueError(f"HaWoR extracted {n} frames, the staged video has {staged}")
    info.update(n_frames=n, staged_n_frames=staged)  # the export's frame axis is the extracted one
    timings["detect_track_s"] = time.perf_counter() - start

    print(f"==> Hand motion on {n} frames...", flush=True)
    start = time.perf_counter()
    frame_chunks_all, img_focal = hawor_motion_estimation(upstream, start_idx, end_idx, seq_folder)
    torch.cuda.synchronize()
    timings["motion_s"] = time.perf_counter() - start

    print("==> Camera (masked DROID-SLAM + Metric3D)...", flush=True)
    start = time.perf_counter()
    slam_path = Path(seq_folder) / "SLAM" / f"hawor_slam_w_scale_{start_idx}_{end_idx}.npz"
    if not slam_path.is_file():
        hawor_slam(upstream, start_idx, end_idx)
    torch.cuda.synchronize()
    timings["slam_s"] = time.perf_counter() - start
    with np.load(slam_path, allow_pickle=True) as slam:
        scale, keyframes = float(slam["scale"]), np.asarray(slam["tstamp"])
        center = np.asarray(slam["img_center"], dtype=np.float64)
    _, _, r_c2w, t_c2w = load_slam_cam(str(slam_path))

    print("==> Hands to the world frame, infilling the gaps...", flush=True)
    start = time.perf_counter()
    pred_trans, pred_rot, pred_hand_pose, pred_betas, pred_valid = hawor_infiller(
        upstream, start_idx, end_idx, frame_chunks_all
    )
    timings["infiller_s"] = time.perf_counter() - start

    print("==> Decoding the hands (MANO)...", flush=True)
    start = time.perf_counter()
    joints = np.full((n, 2, 21, 3), np.nan, dtype=np.float32)
    for side, mano in ((0, run_mano_left), (1, run_mano)):  # upstream's hand index: 0 left, 1 right
        output = mano(
            pred_trans[side : side + 1], pred_rot[side : side + 1], pred_hand_pose[side : side + 1],
            betas=pred_betas[side : side + 1],
        )  # fmt: skip
        joints[:, side] = output["joints"][0, :, :21].detach().cpu().numpy()
    timings["mano_s"] = time.perf_counter() - start
    timings["gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30

    camera = np.tile(np.eye(4), (n, 1, 1))
    camera[:, :3, :3] = r_c2w[:n].numpy()
    camera[:, :3, 3] = t_c2w[:n].numpy()
    detected = np.zeros((n, 2))
    for side in (0, 1):
        for chunk in frame_chunks_all.get(side, []):
            detected[np.asarray(chunk, dtype=int), side] = 1.0
    valid = np.asarray(pred_valid, dtype=np.float64).T
    focal = UPSTREAM_FOCAL if img_focal is None else float(img_focal)

    np.savez_compressed(
        out / "pose_export.npz",
        format=np.str_("khora_hawor_v1"),
        source_info=np.str_(json.dumps(info)),
        camera_to_world=camera,
        joints_world=joints,
        valid=valid,
        detected=detected,
        mano_trans=pred_trans.numpy().transpose(1, 0, 2),
        mano_root_orient=pred_rot.numpy().transpose(1, 0, 2),
        mano_hand_pose=pred_hand_pose.numpy().transpose(1, 0, 2),
        mano_betas=pred_betas.numpy().transpose(1, 0, 2),
        intrinsics=np.array([focal, focal, center[0], center[1]]),
        focal_given=args.focal is not None,
        slam_scale=scale,
        slam_keyframes=keyframes,
        slam_buffer=args.slam_buffer,
        timings=np.str_(json.dumps(timings)),
    )
    print(f"==> Exported {out / 'pose_export.npz'}: {n} frames; {json.dumps(timings)}", flush=True)


if __name__ == "__main__":
    main()
