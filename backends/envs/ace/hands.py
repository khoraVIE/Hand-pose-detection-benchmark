"""The ACE-Ego-Hand hand stage: one staged video in, `hands.npz` out. Runs in the ACE env (run_job.sh), on one GPU.

    hands.py --video <input.mp4> --out <stage dir> --models <dir> --intrinsics fx,fy,cx,cy [--chunk <frames>]

Wraps the pinned upstream (third_party/ACE-Ego-Hand, with the Wan2.2 backbone code of third_party/VideoX-Fun)
without changing it: the calibrated (K-given) checkpoint, upstream's inference settings (tiled 22-latent windows,
frames downscaled to 832 px wide, DiT block 15), as `infer_video.py` runs them, with one difference: the clip is
processed in chunks of `--chunk` frames (a multiple of 81, upstream's window stride, so the windows fall where a
whole-clip run would put them) because upstream encodes the whole video at once and a 7,000-frame clip does not fit.

Both hand slots are predicted on every frame (slot 0 left, slot 1 right), in camera space. Nothing is gated here:
`exists_2d` is the model's in-frame presence, the adapter (backends/ace.py) decides the threshold. The joints are
MANO-21 in OpenPose order from upstream's MANO forward on the predicted parameters, plus the camera translation.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # backends/envs: the shared tolerance module
from download_models import SOURCE, SOURCE_REVISION, VIDEOX_REVISION, verify_models  # noqa: E402
from tolerance import frame_counts_match  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
VIDEOX = REPO / "third_party" / "VideoX-Fun"
OPTIONS = "options/ace_ego_hand_k.yml"
CHECKPOINT = "checkpoints/ace_ego_hand_k.pt"
TAP = 15  # upstream's default DiT block
TILE_W = 22  # latents per window, upstream's benchmark setting
ENCODE_W = 832  # upstream downscales wider frames to this
SEGMENT = 81  # pixel frames per upstream window stride
DEFAULT_CHUNK = 5 * SEGMENT
MANO_BATCH = 512


def check_source(path: Path, revision: str, name: str) -> None:
    """The recipe is the pinned source; refuse to run anything else under its name."""
    try:
        head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        # Untracked files are allowed: download_models.py and setup_env.sh put links in the ACE checkout.
        changes = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"Cannot check the {name} source: {path} must be a git checkout and git on the PATH"
        ) from error
    if head != revision or changes:
        raise ValueError(f"{name} source must be the unmodified revision {revision}: git submodule update --init")


def encode_size(width: int, height: int) -> tuple[int, int]:
    """Upstream's rule: frames wider than ENCODE_W are downscaled to it, both axes snapped to the VAE grid (32)."""
    scale = min(width, ENCODE_W) / width
    return max(32, round(width * scale / 32) * 32), max(32, round(height * scale / 32) * 32)


def read_chunk(capture: cv2.VideoCapture, count: int, size: tuple[int, int]) -> np.ndarray:
    """Up to `count` frames from the capture, resized to `size` (w, h), as (F, 3, H, W) float32 in [-1, 1], RGB."""
    frames = []
    while len(frames) < count:
        ok, frame = capture.read()
        if not ok:
            break
        if (frame.shape[1], frame.shape[0]) != size:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        frames.append(frame[:, :, ::-1])
    if not frames:
        return np.zeros((0, 3, size[1], size[0]), np.float32)
    return (np.stack(frames).astype(np.float32) / 255.0 * 2.0 - 1.0).transpose(0, 3, 1, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", type=Path, required=True, help="the staged mp4, with its .json next to it")
    parser.add_argument("--out", type=Path, required=True, help="the stage folder; hands.npz lands here")
    parser.add_argument("--models", type=Path, required=True, help="folder filled by download_models.py")
    parser.add_argument("--intrinsics", required=True, help="fx,fy,cx,cy of the clip, in its own pixels")
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK, help="frames per pass, a multiple of 81")
    args = parser.parse_args()
    video, out, models = args.video.resolve(), args.out.resolve(), args.models.resolve()
    if args.chunk < SEGMENT or args.chunk % SEGMENT:
        raise ValueError(f"--chunk must be a positive multiple of {SEGMENT}")
    fx, fy, cx, cy = (float(value) for value in args.intrinsics.split(","))
    if min(fx, fy) <= 0:
        raise ValueError("--intrinsics needs positive focal lengths")
    timings: dict[str, float] = {}

    check_source(SOURCE, SOURCE_REVISION, "ACE-Ego-Hand")
    check_source(VIDEOX, VIDEOX_REVISION, "VideoX-Fun")
    bad = verify_models(models)
    if bad:
        raise ValueError(f"ACE weights missing or changed ({', '.join(bad)}); run download_models.py")

    info = json.loads(video.with_suffix(".json").read_text())
    staged, width, height = int(info["n_frames"]), int(info["width"]), int(info["height"])
    enc_w, enc_h = encode_size(width, height)
    intr = dict(fx=fx * enc_w / width, fy=fy * enc_h / height, cx=cx * enc_w / width, cy=cy * enc_h / height,
                image_width=enc_w, image_height=enc_h)  # fmt: skip

    # Upstream's option file names its inputs relative to its own root (ckpt/, cache/, third_party/: links made by
    # download_models.py and setup_env.sh), so that is the working directory; MANO comes from the model folder.
    os.environ["ACE_EGO_HAND_MANO_DIR"] = str(models / "mano")
    os.chdir(SOURCE)
    sys.path.insert(0, str(SOURCE))
    sys.path.insert(0, str(VIDEOX))
    import torch
    from ace_ego_hand.inference import DUMP_KEYS, predict_video
    from ace_ego_hand.mano_utils import mano_forward_batch_full
    from ace_ego_hand.models.geodit_model import GeoDitModel
    from ace_ego_hand.video_vae import encode, load_vae

    if not torch.cuda.is_available():
        raise RuntimeError("ACE-Ego-Hand requires a CUDA GPU; launch inside a GPU allocation")
    device = torch.device("cuda")
    torch.manual_seed(42)
    opt = yaml.safe_load(open(OPTIONS))

    print("==> Loading the Wan2.2 backbone, the ACE projector and the VAE...", flush=True)
    start = time.perf_counter()
    model = GeoDitModel(opt, device)
    model.load_inference(str(models / CHECKPOINT.split("/", 1)[0] / CHECKPOINT.split("/", 1)[1]))
    vae = load_vae(device)
    timings["load_s"] = time.perf_counter() - start

    print(f"==> Predicting {staged} frames at {enc_w}x{enc_h} in chunks of {args.chunk}...", flush=True)
    start = time.perf_counter()
    capture = cv2.VideoCapture(str(video))
    parts: dict[str, list[np.ndarray]] = {key: [] for key in DUMP_KEYS}
    accept = []
    n = 0
    while True:
        pixels = read_chunk(capture, args.chunk, (enc_w, enc_h))
        count = len(pixels)
        if count == 0:
            break
        n_enc = max(5, 4 * ((count + 2) // 4) + 1)  # the causal VAE wants 4k+1 frames: pad with the last one
        pixels = torch.from_numpy(pixels)
        if n_enc > count:
            pixels = torch.cat([pixels, pixels[-1:].repeat(n_enc - count, 1, 1, 1)])
        ctrl = encode(vae, pixels, device).float()
        del pixels
        pred = predict_video(model, TAP, ctrl, intr, "tiled", device, tile_w=TILE_W)
        del ctrl
        for key in DUMP_KEYS:
            parts[key].append(np.asarray(pred[key][:count]))
        if pred.get("_pnp_accept_frac") is not None:
            accept.append(float(pred["_pnp_accept_frac"]))
        n += count
        print(f"    {n} frames", flush=True)
        if count < args.chunk:
            break
    capture.release()
    torch.cuda.synchronize()
    timings["predict_s"] = time.perf_counter() - start
    if n == 0 or not frame_counts_match(n, staged):
        raise ValueError(f"ACE decoded {n} frames, the staged video has {staged}")
    info.update(n_frames=n, staged_n_frames=staged, encode_width=enc_w, encode_height=enc_h)
    pred = {key: np.concatenate(parts[key]) for key in DUMP_KEYS}
    del vae
    torch.cuda.empty_cache()

    print("==> Decoding the hands (MANO)...", flush=True)
    start = time.perf_counter()
    global_orient = pred["global_orient"].reshape(n, 2, 3, 3)
    hand_pose = pred["hand_pose"].reshape(n, 2, 15, 3, 3)
    betas = pred["betas"].reshape(n, 2, 10)
    cam_trans = pred["cam_trans"].reshape(n, 2, 3)
    joints = np.zeros((n, 2, 21, 3), np.float32)
    with torch.no_grad():
        for side, is_right in ((0, False), (1, True)):
            mano = model.mano_models[is_right]
            for lo in range(0, n, MANO_BATCH):
                hi = min(lo + MANO_BATCH, n)
                out_joints, _ = mano_forward_batch_full(
                    torch.as_tensor(global_orient[lo:hi, side], device=device),
                    torch.as_tensor(hand_pose[lo:hi, side], device=device),
                    torch.as_tensor(betas[lo:hi, side], device=device),
                    mano,
                )
                joints[lo:hi, side] = out_joints.cpu().numpy() + cam_trans[lo:hi, side, None, :]
    timings["mano_s"] = time.perf_counter() - start
    timings["gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "hands.npz.tmp",
        format=np.str_("khora_ace_hands_v1"),
        source_info=np.str_(json.dumps(info)),
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        cam_trans=cam_trans,
        exists_2d=pred["exists_2d"].reshape(n, 2),
        exists_3d=pred["exists_3d"].reshape(n, 2),
        joints_cam=joints,
        joints_cam_direct=pred["direct_joints_cam"].reshape(n, 2, 21, 3),
        joints_2d=pred["direct_joints2d"].reshape(n, 2, 21, 2),
        intrinsics=np.array([fx, fy, cx, cy]),
        intrinsics_encode=np.array([intr["fx"], intr["fy"], intr["cx"], intr["cy"]]),
        pnp_accept_frac=float(np.mean(accept)) if accept else np.nan,
        chunk=args.chunk,
        timings=np.str_(json.dumps(timings)),
    )
    (out / "hands.npz.tmp.npz").replace(out / "hands.npz")
    print(f"==> Exported {out / 'hands.npz'}: {n} frames; {json.dumps(timings)}", flush=True)


if __name__ == "__main__":
    main()
