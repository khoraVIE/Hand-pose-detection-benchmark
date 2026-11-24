"""The ACE job: one staged video in, `pose_export.npz` out. Runs in the ACE env (run_job.sh), on one GPU.

    run_job.sh --camera <vipe|hawor|lingbot> --video <input.mp4> --out <dir> --intrinsics fx,fy,cx,cy --stages <dir>

Three backends share this job: ACE-Ego-Hand gives camera-space hands, a camera stage gives the trajectory, this job
puts them together. Each stage lives in its own folder under `--stages` (the clip's `_stages` folder, next to the job
folders of every backend), named after what it computes, so the hand stage runs once for the three backends and the
camera stage of a clip is reused by whatever needs it:

    ace-hands-<recipe>/hands.npz      backends/envs/ace/hands.py (this env)
    vipe-<recipe>/camera.npz          backends/envs/vipe/run_stage.sh (the ViPE env)
    lingbot-<recipe>/camera.npz       backends/envs/lingbot/run_stage.sh (the LingBot-Map env, then Metric3D)
    hawor-cam-<recipe>/camera.npz     read from the HaWoR backend's job next door (run first if it is missing)

A finished stage is not run again. The export (`khora_ace_v1`, read by backends/ace.py) keeps the hands in camera
space with the camera trajectory next to them; the adapter does the world transform and the presence gating:

    source_info        JSON: n_frames (the staged axis), fps, width, height
    camera_to_world    (T, 4, 4)       the camera stage, nearest covered pose where it has none
    camera_valid       (T,)            which frames the camera stage covered
    joints_cam         (T, 2, 21, 3)   left, right; MANO-21 (OpenPose order); camera space; NaN past the hand stage's frames
    joints_cam_direct  (T, 2, 21, 3)   the model's directly regressed joints, same layout
    exists_2d, exists_3d  (T, 2)       the model's presence scores (in frame; in frame or occluded), 0 where no prediction
    mano_global_orient (T, 2, 3, 3), mano_hand_pose (T, 2, 15, 3, 3), mano_betas (T, 2, 10), mano_cam_trans (T, 2, 3)
    intrinsics         (4,)            fx fy cx cy the hand stage used (the clip's)
    camera_intrinsics  (4,)            what the camera stage used or estimated; camera_focal_given, camera_scale
    stages             JSON: the stage folders and their recipes; timings  JSON: every stage's
"""

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ENVS = REPO / "backends" / "envs"
sys.path.insert(0, str(ENVS))
from download_models import SOURCE_REVISION as ACE_REVISION  # noqa: E402


def constant_of(env: str, module_name: str, name: str) -> str:
    """A constant of another env's module (its stage recipe or source pin), imported by path: the envs share no
    package, each runs in its own interpreter."""
    path = ENVS / env / f"{module_name}.py"
    # Every env folder has its own download_models.py: keep this one's out of the way while the other loads.
    shadowed = {key: sys.modules.pop(key) for key in ("download_models", "stage") if key in sys.modules}
    sys.path.insert(0, str(ENVS / env))
    try:
        spec = importlib.util.spec_from_file_location(f"{env}_{module_name}", path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return getattr(module, name)
    finally:
        sys.path.remove(str(ENVS / env))
        for key in ("download_models", "stage"):
            sys.modules.pop(key, None)
        sys.modules.update(shadowed)


HANDS_RECIPE = f"k-{ACE_REVISION[:7]}-tiled-w832"  # the calibrated checkpoint, upstream's inference settings
CAMERA_RECIPES = {
    "vipe": lambda: constant_of("vipe", "stage", "STAGE_RECIPE"),
    "lingbot": lambda: constant_of("lingbot", "stage", "STAGE_RECIPE"),
    "hawor": lambda: f"hawor-cam-v1-{constant_of('hawor', 'download_models', 'SOURCE_REVISION')[:7]}",
}


def run(command: list[str]) -> None:
    print(f"$ {' '.join(command)}", flush=True)
    subprocess.run(command, check=True, cwd=REPO)


def quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    """(N, 4) quaternions, scalar last (x, y, z, w), to (N, 3, 3) rotation matrices."""
    x, y, z, w = (q[:, i] / np.linalg.norm(q, axis=1) for i in range(4))
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def hawor_camera(video: Path, stage: Path, intrinsics: np.ndarray, staged: int, info: dict) -> None:
    """The HaWoR backend's camera (masked DROID-SLAM, Metric3D scale) as a camera stage: read from its job folder next
    door, running that job first when it is missing (the same job the `hawor` backend runs, so its result is shared)."""
    job = stage.parent.parent / f"hawor-v1-{constant_of('hawor', 'download_models', 'SOURCE_REVISION')[:7]}"
    slam_dir = job / "result" / "input" / "SLAM"
    if not any(slam_dir.glob("hawor_slam_w_scale_*.npz")):
        run([str(ENVS / "hawor" / "run_job.sh"), "--video", str(video), "--out", str(job / "result"), "--focal",
             f"{float(np.mean(intrinsics[:2])):.4f}"])  # fmt: skip
    slam_file = sorted(slam_dir.glob("hawor_slam_w_scale_*.npz"))[0]
    with np.load(slam_file, allow_pickle=True) as slam:
        traj = np.asarray(slam["traj"], np.float64)  # (T, 7): translation, quaternion (x y z w), camera to world
        scale = float(slam["scale"])
        keyframes = int(np.asarray(slam["tstamp"]).size)
    n = min(len(traj), staged)
    camera = np.tile(np.eye(4), (staged, 1, 1))
    camera[:n, :3, :3] = quaternion_to_matrix(traj[:n, 3:])
    camera[:n, :3, 3] = traj[:n, :3] * scale
    valid = np.zeros(staged, bool)
    valid[:n] = np.isfinite(traj[:n]).all(axis=1)
    camera[~valid] = camera[valid][-1] if valid.any() else np.eye(4)
    stage.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        stage / "camera.npz",
        format=np.str_("khora_camera_v1"),
        source_info=np.str_(json.dumps(dict(info, n_frames=n, staged_n_frames=staged, stage="hawor"))),
        camera_to_world=camera,
        valid=valid,
        intrinsics=intrinsics,
        focal_given=True,
        scale=scale,
        extras=np.str_(json.dumps(dict(scale_source="metric3d_v2", slam_keyframes=keyframes, job=str(job)))),
        timings=np.str_(json.dumps({})),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--camera", required=True, choices=sorted(CAMERA_RECIPES))
    parser.add_argument("--video", type=Path, required=True, help="the staged mp4, with its .json next to it")
    parser.add_argument("--out", type=Path, required=True, help="the result folder")
    parser.add_argument("--models", type=Path, required=True, help="folder filled by download_models.py")
    parser.add_argument("--intrinsics", required=True, help="fx,fy,cx,cy of the clip, in its own pixels")
    parser.add_argument("--stages", type=Path, required=True, help="the clip's shared stage folder")
    parser.add_argument("--chunk", type=int, default=None, help="frames per hand-stage pass (hands.py --chunk)")
    args = parser.parse_args()
    video, out, stages = args.video.resolve(), args.out.resolve(), args.stages.resolve()
    intrinsics = np.array([float(value) for value in args.intrinsics.split(",")])
    info = json.loads(video.with_suffix(".json").read_text())
    staged = int(info["n_frames"])
    started = time.perf_counter()

    hands_dir = stages / f"ace-hands-{HANDS_RECIPE}"
    if not (hands_dir / "hands.npz").is_file():
        command = [sys.executable, str(ENVS / "ace" / "hands.py"), "--video", str(video), "--out", str(hands_dir),
                   "--models", str(args.models), "--intrinsics", args.intrinsics]  # fmt: skip
        if args.chunk:
            command += ["--chunk", str(args.chunk)]
        run(command)
    else:
        print(f"==> Hand stage already done: {hands_dir}")

    camera_dir = stages / CAMERA_RECIPES[args.camera]()
    if not (camera_dir / "camera.npz").is_file():
        if args.camera == "hawor":
            hawor_camera(video, camera_dir, intrinsics, staged, info)
        else:
            run([str(ENVS / args.camera / "run_stage.sh"), "--video", str(video), "--out", str(camera_dir),
                 "--intrinsics", args.intrinsics])  # fmt: skip
    else:
        print(f"==> Camera stage already done: {camera_dir}")

    print("==> Combining the hands and the camera...", flush=True)
    with np.load(hands_dir / "hands.npz", allow_pickle=False) as hands:
        if str(hands["format"]) != "khora_ace_hands_v1":
            raise ValueError("Unsupported ACE hand file")
        hands_info = json.loads(str(hands["source_info"]))
        hand_arrays = {
            key: np.asarray(hands[key]) for key in hands.files if key not in ("format", "source_info", "timings")
        }
        hand_timings = json.loads(str(hands["timings"]))
    with np.load(camera_dir / "camera.npz", allow_pickle=False) as cam:
        if str(cam["format"]) != "khora_camera_v1":
            raise ValueError("Unsupported camera file")
        camera_info = json.loads(str(cam["source_info"]))
        camera = np.asarray(cam["camera_to_world"], np.float64)
        camera_valid = np.asarray(cam["valid"], bool)
        camera_k = np.asarray(cam["intrinsics"], np.float64)
        focal_given, scale = bool(cam["focal_given"]), float(cam["scale"])
        camera_extras = json.loads(str(cam["extras"]))
        camera_timings = json.loads(str(cam["timings"]))

    def on_staged_axis(array: np.ndarray, fill: float) -> np.ndarray:
        """The array's frames placed on the staged frame axis, `fill` where a stage produced none."""
        out_array = np.full((staged, *array.shape[1:]), fill, dtype=array.dtype if array.dtype.kind == "f" else float)
        n = min(len(array), staged)
        out_array[:n] = array[:n]
        return out_array

    n_hands = int(hands_info["n_frames"])
    export = dict(
        format=np.str_("khora_ace_v1"),
        source_info=np.str_(
            json.dumps(dict(info, hands_n_frames=n_hands, camera_n_frames=int(camera_info["n_frames"])))
        ),
        camera_to_world=on_staged_axis(camera, 0.0) if len(camera) >= staged else None,
        camera_valid=on_staged_axis(camera_valid.astype(float), 0.0) > 0,
        joints_cam=on_staged_axis(hand_arrays["joints_cam"].astype(np.float64), np.nan),
        joints_cam_direct=on_staged_axis(hand_arrays["joints_cam_direct"].astype(np.float64), np.nan),
        exists_2d=on_staged_axis(hand_arrays["exists_2d"].astype(np.float64), 0.0),
        exists_3d=on_staged_axis(hand_arrays["exists_3d"].astype(np.float64), 0.0),
        mano_global_orient=on_staged_axis(hand_arrays["global_orient"].astype(np.float64), np.nan),
        mano_hand_pose=on_staged_axis(hand_arrays["hand_pose"].astype(np.float64), np.nan),
        mano_betas=on_staged_axis(hand_arrays["betas"].astype(np.float64), np.nan),
        mano_cam_trans=on_staged_axis(hand_arrays["cam_trans"].astype(np.float64), np.nan),
        intrinsics=intrinsics,
        camera_intrinsics=camera_k,
        camera_focal_given=focal_given,
        camera_scale=scale,
        camera_extras=np.str_(json.dumps(camera_extras)),
        pnp_accept_frac=float(hand_arrays["pnp_accept_frac"]),
        stages=np.str_(
            json.dumps(
                dict(
                    hands=str(hands_dir),
                    camera=str(camera_dir),
                    hands_recipe=HANDS_RECIPE,
                    camera_recipe=camera_dir.name,
                )
            )
        ),  # fmt: skip
    )
    if export["camera_to_world"] is None:  # the camera stage stopped short: hold the last pose
        padded = np.tile(camera[-1], (staged, 1, 1))
        padded[: len(camera)] = camera
        export["camera_to_world"] = padded
    timings = {
        **{f"hands_{k}": v for k, v in hand_timings.items()},
        **{f"camera_{k}": v for k, v in camera_timings.items()},
    }
    timings["job_s"] = time.perf_counter() - started
    export["timings"] = np.str_(json.dumps(timings))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "pose_export.npz", **export)
    print(f"==> Exported {out / 'pose_export.npz'}: {staged} frames; {json.dumps(timings)}", flush=True)


if __name__ == "__main__":
    main()
