"""The Dyn-HaMR job: one staged video in, `pose_export.npz` out. Runs in the Dyn-HaMR env (run_job.sh), on one GPU.

    run_job.sh --video <input.mp4> --out <dir> --intrinsics fx,fy,cx,cy --stages <dir>

Runs the pinned upstream (third_party/Dyn-HaMR with its HaMeR fork) the way its `run_opt.py data=video_vipe` does,
with the camera from the ViPE stage this repo shares between backends (backends/envs/vipe):

1. the ViPE camera stage (`<stages>/vipe-.../camera.npz`, run when missing), written as upstream's `cameras.npz`;
2. frames to JPEGs (upstream's extractor), WiLoR's detector and HaMeR on every frame (upstream's fork `run.py`,
   without its renderings), exported to upstream's per-track JSON files;
3. `run_opt.py`: upstream's two optimisation stages (root fit, then the smooth fit of pose, shape, translation and
   the world scale of the camera translation) over the whole clip at once; the motion prior stage stays off, as in
   upstream's default configuration.

Upstream keeps a track only when a hand was detected on more than 60 frames, so a hand seen briefly is dropped and
the job fails when both are. The export (`khora_dynhamr_v1`, read by backends/dynhamr.py):

    source_info        JSON: n_frames (the staged axis), fps, width, height
    camera_to_world    (T, 4, 4)       upstream's world (ViPE's, rescaled by its world scale); ViPE's pose, mapped
                                       into that world, on the frames outside the optimised span
    camera_valid       (T,)            the frames ViPE covered
    joints_world       (T, 2, 21, 3)   left, right; MANO-21 (OpenPose order); NaN outside a hand's optimised span
    detected           (T, 2)          1 where HaMeR saw the hand; the span between detections is interpolated
    optimised          (T, 2)          1 on the frames the optimiser produced the hand
    mano_trans, mano_root_orient, mano_hand_pose, mano_betas   (T, 2, 3 | 3 | 45 | 10), world space, axis-angle
    intrinsics (4,)    the clip's; world_scale; camera_intrinsics, camera_focal_given, camera_extras (the ViPE stage)
    timings            JSON
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ENVS = REPO / "backends" / "envs"
sys.path.insert(0, str(ENVS / "dynhamr"))
sys.path.insert(0, str(ENVS))
from download_models import HAMER_REVISION, SOURCE, SOURCE_REVISION, verify_models  # noqa: E402
from tolerance import frame_counts_match  # noqa: E402

HAMER = SOURCE / "third-party" / "hamer"
DYN = SOURCE / "dyn-hamr"
SEQ = "clip"  # upstream names its files after the video; the staged video is always input.mp4
SMOOTH_ITERS = 300  # upstream's final smooth-fit iteration, the result file it names
FILLED_CONFIDENCE_NOTE = "frames between detections are interpolated by upstream, see backends/dynhamr.py"


def constant_of(env: str, module_name: str, name: str) -> str:
    """A constant of another env's module, imported by path (the envs share no package)."""
    shadowed = {key: sys.modules.pop(key) for key in ("download_models", "stage") if key in sys.modules}
    sys.path.insert(0, str(ENVS / env))
    try:
        spec = importlib.util.spec_from_file_location(f"{env}_{module_name}", ENVS / env / f"{module_name}.py")
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return getattr(module, name)
    finally:
        sys.path.remove(str(ENVS / env))
        for key in ("download_models", "stage"):
            sys.modules.pop(key, None)
        sys.modules.update(shadowed)


def check_source(path: Path, revision: str, name: str) -> None:
    try:
        head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"Cannot check the {name} source: {path} must be a git checkout") from error
    if head != revision or changes:
        raise ValueError(f"{name} source must be the unmodified revision {revision}: git submodule update --init")


def run(command: list[str], cwd: Path, env: dict | None = None) -> None:
    print(f"$ (cd {cwd} && {' '.join(command)})", flush=True)
    subprocess.run(command, check=True, cwd=cwd, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", type=Path, required=True, help="the staged mp4, with its .json next to it")
    parser.add_argument("--out", type=Path, required=True, help="the result folder")
    parser.add_argument("--models", type=Path, required=True, help="folder filled by download_models.py")
    parser.add_argument("--intrinsics", required=True, help="fx,fy,cx,cy of the clip, in its own pixels")
    parser.add_argument("--stages", type=Path, required=True, help="the clip's shared stage folder")
    args = parser.parse_args()
    video, out, models, stages = args.video.resolve(), args.out.resolve(), args.models.resolve(), args.stages.resolve()
    intrinsics = np.array([float(value) for value in args.intrinsics.split(",")])
    info = json.loads(video.with_suffix(".json").read_text())
    staged, width, height = int(info["n_frames"]), int(info["width"]), int(info["height"])
    timings: dict[str, float] = {}
    started = time.perf_counter()

    check_source(SOURCE, SOURCE_REVISION, "Dyn-HaMR")
    check_source(HAMER, HAMER_REVISION, "HaMeR (Dyn-HaMR fork)")
    bad = verify_models(models)
    if bad:
        raise ValueError(f"Dyn-HaMR weights missing or changed ({', '.join(bad)}); run download_models.py")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ENVS / "dynhamr" / "shims"), str(HAMER), env.get("PYTHONPATH", "")])

    # 1. The camera: the shared ViPE stage, as upstream's cameras.npz (world to camera, the clip's calibration).
    stage = stages / constant_of("vipe", "stage", "STAGE_RECIPE")
    if not (stage / "camera.npz").is_file():
        run([str(ENVS / "vipe" / "run_stage.sh"), "--video", str(video), "--out", str(stage),
             "--intrinsics", args.intrinsics], cwd=REPO)  # fmt: skip
    with np.load(stage / "camera.npz", allow_pickle=False) as cam:
        if str(cam["format"]) != "khora_camera_v1":
            raise ValueError("Unsupported camera file")
        camera_c2w = np.asarray(cam["camera_to_world"], np.float64)
        camera_valid = np.asarray(cam["valid"], bool)
        camera_k = np.asarray(cam["intrinsics"], np.float64)
        camera_focal_given = bool(cam["focal_given"])
        camera_extras = json.loads(str(cam["extras"]))
        camera_timings = json.loads(str(cam["timings"]))
    if len(camera_c2w) < staged:  # hold the last pose over a short tail
        camera_c2w = np.concatenate([camera_c2w, np.repeat(camera_c2w[-1:], staged - len(camera_c2w), axis=0)])
        camera_valid = np.concatenate([camera_valid, np.zeros(staged - len(camera_valid), bool)])
    camera_c2w, camera_valid = camera_c2w[:staged], camera_valid[:staged]

    # Upstream's data layout, under the result folder: root/videos/<seq>.mp4, root/images/<seq>/, root/dynhamr/...
    root = out / "root"
    (root / "videos").mkdir(parents=True, exist_ok=True)
    link = root / "videos" / f"{SEQ}.mp4"
    if not link.exists():
        link.symlink_to(video)
    images = root / "images" / SEQ
    sys.path.insert(0, str(ENVS / "dynhamr" / "shims"))
    sys.path.insert(0, str(DYN))
    os.chdir(DYN)  # upstream's relative imports and paths assume its own folder
    from data.vidproc import preprocess_frames
    from preproc.export_hamer import export_sequence_results

    print("==> Frames to JPEGs...", flush=True)
    start = time.perf_counter()
    preprocess_frames(str(images), str(link))
    frames = sorted(images.glob("*.jpg"))
    n = len(frames)
    if n == 0 or not frame_counts_match(n, staged):
        raise ValueError(f"Dyn-HaMR extracted {n} frames, the staged video has {staged}")
    timings["frames_s"] = time.perf_counter() - start

    cameras = root / "dynhamr" / "cameras" / SEQ / "shot-0"
    if not (cameras / "cameras.npz").is_file():
        cameras.mkdir(parents=True, exist_ok=True)
        w2c = np.linalg.inv(camera_c2w[:n])
        np.savez(cameras / "cameras.npz", height=float(height), width=float(width), focal=float(intrinsics[:2].mean()),
                 intrins=np.tile(intrinsics.astype(np.float32), (n, 1)), w2c=w2c.astype(np.float32))  # fmt: skip

    # 2. Hands on every frame: upstream's HaMeR fork (WiLoR's detector, one left and one right box per frame),
    #    without its renderings, then upstream's export to per-track JSON files.
    tracks = root / "dynhamr" / "track_preds" / SEQ
    shots = root / "dynhamr" / "shot_idcs" / f"{SEQ}.json"
    hamer_out = root / "dynhamr" / "hamer_out" / SEQ
    result_pkl = hamer_out / f"{SEQ}.pkl"
    start = time.perf_counter()
    if not result_pkl.is_file():
        demo_pkl = hamer_out / "results" / f"demo_{SEQ}.pkl"
        print("==> HaMeR on every frame...", flush=True)
        run([sys.executable, "-u", "run.py", "--img_folder", str(images), "--res_folder", str(demo_pkl),
             "--batch_size=48", "--full_frame", "--type", "videos", "--checkpoint", str(SOURCE),
             "--yolo_model", str(models / "detector" / "detector.pt")], cwd=HAMER, env=env)  # fmt: skip
        shutil.move(str(demo_pkl), str(result_pkl))
    if not tracks.is_dir() or not shots.is_file():
        export_sequence_results(str(result_pkl), str(tracks), str(shots))
    timings["hamer_s"] = time.perf_counter() - start

    # 3. The optimisation: upstream's run_opt.py with its video_vipe configuration (the cameras above are found and
    #    used; ViPE is not run again). Hydra writes under --out.
    logs = out / "logs"
    run_dir = logs / "video-custom" / "run" / f"{SEQ}-all-shot-0-0--1"
    results = sorted(run_dir.glob(f"smooth_fit/{SEQ}_*_world_results.npz"))
    start = time.perf_counter()
    if not results:
        # Upstream resumes from the checkpoints it writes every iteration, and a resumed run loses the parameters'
        # gradients (`element 0 of tensors does not require grad`): an unfinished run starts over.
        if run_dir.is_dir():
            shutil.rmtree(run_dir)
        print("==> Dyn-HaMR optimisation...", flush=True)
        run([sys.executable, "-u", "run_opt.py", "data=video_vipe", f"data.root={root}", f"data.seq={SEQ}",
             f"data.vipe_dir={stage}", "run_opt=True", "run_vis=False", "run_prior=False", "is_static=False",
             f"log_root={logs}", "exp_name=run", "gpu=0"], cwd=DYN, env=env)  # fmt: skip
        results = sorted(run_dir.glob(f"smooth_fit/{SEQ}_*_world_results.npz"))
        if not results:
            raise RuntimeError(f"Dyn-HaMR wrote no smooth-fit result under {run_dir}")
    timings["optim_s"] = time.perf_counter() - start
    final = results[-1]
    print(f"==> Reading {final.name}", flush=True)
    res = {key: np.asarray(value) for key, value in np.load(final, allow_pickle=True).items()}
    track_info = json.loads((run_dir / "track_info.json").read_text())

    # Joints from upstream's MANO layer on its parameters (its run_mano mirrors the left hand).
    import torch
    from body_model import MANO
    from body_model.utils import run_mano

    trans = torch.as_tensor(res["trans"], dtype=torch.float32)  # (B, T, 3)
    root_orient = torch.as_tensor(res["root_orient"], dtype=torch.float32)
    body_pose = torch.as_tensor(res.get("pose_body", res.get("latent_pose")), dtype=torch.float32)
    b, t = trans.shape[:2]
    body_pose = body_pose.reshape(b, t, -1)
    betas = torch.as_tensor(res["betas"], dtype=torch.float32)
    betas = betas.reshape(b, -1, 10)[:, 0] if betas.ndim == 3 else betas.reshape(b, 10)
    is_right = torch.as_tensor(res["is_right"], dtype=torch.float32).reshape(b, -1)
    is_right = is_right[:, :1].expand(b, t) if is_right.shape[1] == 1 else is_right[:, :t]
    hand_model = MANO(batch_size=b * t, pose2rot=True, model_path=str(models / "data" / "mano"), gender="neutral",
                      num_hand_joints=15, mean_params=str(models / "data" / "mano_mean_params.npz"),
                      create_body_pose=False)  # fmt: skip
    with torch.no_grad():
        joints_bt = run_mano(hand_model, trans, root_orient, body_pose, is_right, betas=betas)["joints"].numpy()
    world_scale = float(np.asarray(res.get("world_scale", 1.0)).reshape(-1)[0])

    # Onto the staged frame axis: upstream's T frames start at the first detection of any track.
    sidx = int(track_info["meta"]["seq_interval"][0]) + int(track_info["meta"]["data_interval"][0])
    frames_of = np.arange(sidx, sidx + t)
    keep = frames_of < staged
    joints = np.full((staged, 2, 21, 3), np.nan)
    detected = np.zeros((staged, 2))
    optimised = np.zeros((staged, 2))
    mano = {"trans": np.full((staged, 2, 3), np.nan), "root_orient": np.full((staged, 2, 3), np.nan),
            "hand_pose": np.full((staged, 2, 45), np.nan), "betas": np.full((staged, 2, 10), np.nan)}  # fmt: skip
    tracks_by_index = sorted(track_info["tracks"].items(), key=lambda item: item[1]["index"])
    for _tid, track in tracks_by_index:
        i = int(track["index"])
        side = int(round(float(is_right[i, 0])))  # upstream: track id = is_right (0 left, 1 right)
        vis = np.asarray(track["vis_mask"], bool)
        seen = np.flatnonzero(vis)
        span = np.zeros(len(vis), bool)
        if len(seen):
            span[seen[0] : seen[-1] + 1] = True
        on = frames_of[keep]
        inside = span[on] if len(vis) >= on.max() + 1 else np.ones(len(on), bool)
        joints[on[inside], side] = joints_bt[i, keep][inside]
        optimised[on[inside], side] = 1.0
        detected[np.flatnonzero(vis[:staged]), side] = 1.0
        mano["trans"][on[inside], side] = res["trans"][i, keep][inside]
        mano["root_orient"][on[inside], side] = res["root_orient"][i, keep][inside]
        mano["hand_pose"][on[inside], side] = body_pose.numpy()[i, keep][inside]
        mano["betas"][on[inside], side] = betas.numpy()[i]

    # The camera: upstream's (world to camera, translation on its world scale) where it optimised, ViPE's mapped into
    # the same world elsewhere (same rotations; translations differ by the scale and one constant offset).
    cam_r = np.asarray(res["cam_R"], np.float64)[0, :t]
    cam_t = np.asarray(res["cam_t"], np.float64)[0, :t]
    vipe_w2c = np.linalg.inv(camera_c2w)
    offset = np.mean(cam_t[keep] - world_scale * vipe_w2c[frames_of[keep], :3, 3], axis=0)
    w2c = vipe_w2c.copy()
    w2c[:, :3, 3] = world_scale * vipe_w2c[:, :3, 3] + offset
    w2c[frames_of[keep], :3, :3] = cam_r[keep]
    w2c[frames_of[keep], :3, 3] = cam_t[keep]
    camera = np.linalg.inv(w2c)

    timings.update({f"camera_{key}": value for key, value in camera_timings.items()})
    timings["job_s"] = time.perf_counter() - started
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "pose_export.npz.tmp",
        format=np.str_("khora_dynhamr_v1"),
        source_info=np.str_(
            json.dumps(dict(info, n_frames=staged, extracted_n_frames=n, optimised_span=[sidx, sidx + t]))
        ),
        camera_to_world=camera,
        camera_valid=camera_valid,
        joints_world=joints,
        detected=detected,
        optimised=optimised,
        mano_trans=mano["trans"],
        mano_root_orient=mano["root_orient"],
        mano_hand_pose=mano["hand_pose"],
        mano_betas=mano["betas"],
        intrinsics=intrinsics,
        world_scale=world_scale,
        camera_intrinsics=camera_k,
        camera_focal_given=camera_focal_given,
        camera_extras=np.str_(json.dumps(camera_extras)),
        tracks=np.str_(json.dumps({tid: int(track["index"]) for tid, track in tracks_by_index})),
        timings=np.str_(json.dumps(timings)),
    )
    (out / "pose_export.npz.tmp.npz").replace(out / "pose_export.npz")
    print(
        f"==> Exported {out / 'pose_export.npz'}: {staged} frames, {len(tracks_by_index)} tracks; {json.dumps(timings)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
