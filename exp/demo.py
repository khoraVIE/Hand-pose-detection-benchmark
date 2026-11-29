"""Make the demo collage of the README: the raw clip next to each method's hands drawn on it.

    python -m exp.demo                                     # the EgoDex smoke clip, four methods
    python -m exp.demo --dataset egoverse_aria --clip egoverse-aria-<id> --methods mint ace_lingbot

Reads the clip from the dataset and each method's prediction from out/<method>/<dataset>/<clip>.npz (run.py). Every
hand is drawn the way the method itself sees it: its joints moved into its own camera and projected with its own
intrinsics (the clip's when the method has none). The ground truth is drawn the same way from the device's tracking.

Writes results/figures/demo_<dataset>.gif (for the README, which shows a GIF inline) and the same frames as an mp4.
"""

import argparse
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data_provider import DATASETS, open_dataset
from pose_format import load

REPO = Path(__file__).resolve().parents[1]
# MANO-21 bones: the wrist to each finger's first joint, then along each finger.
BONES = [(0, 1), (0, 5), (0, 9), (0, 13), (0, 17)] + [
    (base + i, base + i + 1) for base in (1, 5, 9, 13, 17) for i in range(3)
]
COLOURS = {"left": (0, 225, 255), "right": (255, 60, 160)}  # cyan and magenta read on skin and on wood
TITLES = {
    "mint": "MINT",
    "hawor": "HaWoR",
    "dynhamr": "Dyn-HaMR",
    "ace_vipe": "ACE-Ego-Hand",
    "ace_hawor": "ACE-Ego-Hand",
    "ace_lingbot": "ACE-Ego-Hand",
}


def project(joints_world: np.ndarray, camera_to_world: np.ndarray, k: dict, size: tuple[int, int]) -> np.ndarray:
    """Input: (T, 21, 3) world joints, (T, 4, 4) camera poses, pinhole intrinsics and the (width, height) to draw
    at. Output: (T, 21, 2) pixels, NaN where a joint is missing or behind the camera."""
    world_to_camera = np.linalg.inv(camera_to_world)
    cam = np.einsum("tij,tnj->tni", world_to_camera[:, :3, :3], joints_world) + world_to_camera[:, None, :3, 3]
    scale_x, scale_y = size[0] / float(k["width"]), size[1] / float(k["height"])
    z = np.where(cam[..., 2] > 1e-3, cam[..., 2], np.nan)
    u = (float(k["fx"]) * cam[..., 0] / z + float(k["cx"])) * scale_x
    v = (float(k["fy"]) * cam[..., 1] / z + float(k["cy"])) * scale_y
    return np.stack([u, v], axis=-1)


def draw_hand(draw: ImageDraw.ImageDraw, points: np.ndarray, colour: tuple[int, int, int], width: int) -> None:
    """Draw one hand's bones and joints; skips joints that are NaN."""
    for a, b in BONES:
        if np.isfinite(points[[a, b]]).all():
            draw.line([tuple(points[a]), tuple(points[b])], fill=colour, width=width)
    r = width * 0.6
    for x, y in points[np.isfinite(points).all(axis=1)]:
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255))


def label(image: Image.Image, text: str) -> None:
    """Write a panel title on a dark band at the top-left corner."""
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(14, image.height // 14))
    box = draw.textbbox((8, 6), text, font=font)
    draw.rectangle([0, 0, box[2] + 8, box[3] + 6], fill=(0, 0, 0))
    draw.text((8, 6), text, fill=(255, 255, 255), font=font)


def legend(image: Image.Image) -> None:
    """Say which colour is which hand, at the bottom-left corner."""
    draw = ImageDraw.Draw(image)
    size = max(12, image.height // 18)
    font = ImageFont.load_default(size=size)
    x, y = 8, image.height - 8 - size
    for side in ("left", "right"):
        draw.rectangle([x, y, x + size, y + size], fill=COLOURS[side])
        draw.text((x + size + 4, y - 2), f"{side} hand", fill=(255, 255, 255), font=font)
        x += size * 6


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="egodex", choices=sorted(DATASETS))
    parser.add_argument("--clip", default="egodex-test-pour-ep000")
    parser.add_argument("--methods", nargs="+", default=["mint", "hawor", "dynhamr", "ace_lingbot"])
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out", default="out", help="folder run.py wrote its predictions to")
    parser.add_argument("--panel-width", type=int, default=400)
    parser.add_argument("--fps", type=float, default=10.0, help="frame rate of the collage (frames are skipped)")
    parser.add_argument("--seconds", type=float, default=6.0, help="length of the collage, from the clip start")
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--dest", default=str(REPO / "results" / "figures"))
    args = parser.parse_args(argv)

    dataset = open_dataset(args.dataset, args.data_root)
    clip = dataset.load_clip(args.clip)
    gt = dataset.load_ground_truth(args.clip)
    size = (args.panel_width, round(args.panel_width * clip.height / clip.width / 2) * 2)

    # Every panel's hands as pixels: the device's tracking first, then each method.
    panels: list[tuple[str, dict[str, np.ndarray]]] = []
    if gt.camera_to_world is not None and clip.intrinsics:
        hands = {
            side: project(joints, gt.camera_to_world, clip.intrinsics, size)
            for side, joints in (("left", gt.left), ("right", gt.right))
            if joints is not None
        }
        panels.append(("Ground truth (device)", hands))
    for method in args.methods:
        pose = load(Path(args.out) / method / args.dataset / f"{args.clip}.npz")
        k = pose.intrinsics or clip.intrinsics
        if not k:
            raise ValueError(f"{method}: no intrinsics in the prediction or the clip, so its hands can't be drawn")
        hands = {
            side: project(getattr(pose, side).joints_world, pose.camera_to_world, k, size) for side in ("left", "right")
        }
        panels.append((TITLES.get(method, method), hands))

    step = max(1, round(clip.fps / args.fps))
    last = min(clip.n_frames, round(args.seconds * clip.fps))
    n_panels = 1 + len(panels)
    rows = -(-n_panels // args.columns)
    line = max(3, size[0] // 100)
    frames = []
    for index, rgb in enumerate(dataset.iter_frames(clip)):
        if index >= last:
            break
        if index % step:
            continue
        base = Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)
        tiles = [base.copy()]
        label(tiles[0], "Input video")
        legend(tiles[0])
        for title, hands in panels:
            tile = base.copy()
            draw = ImageDraw.Draw(tile)
            for side, points in hands.items():
                draw_hand(draw, points[index], COLOURS[side], line)
            label(tile, title)
            tiles.append(tile)
        sheet = Image.new("RGB", (size[0] * args.columns, size[1] * rows), (0, 0, 0))
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % args.columns) * size[0], (i // args.columns) * size[1]))
        frames.append(sheet)

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    gif = dest / f"demo_{args.dataset}.gif"
    # One shared palette keeps the colours steady from frame to frame and the file small.
    # The hand colours are few pixels, so a strip of them is added to the frame the palette is learnt from.
    sample = frames[len(frames) // 2].copy()
    swatch = sample.height // 10
    for i, colour in enumerate([*COLOURS.values(), (255, 255, 255)] * 3):
        sample.paste(colour, (i * swatch, 0, (i + 1) * swatch, swatch))
    palette = sample.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    quantized = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    quantized[0].save(gif, save_all=True, append_images=quantized[1:], duration=round(1000 / args.fps), loop=0)

    mp4 = dest / f"demo_{args.dataset}.mp4"
    with av.open(mp4.as_posix(), "w") as container:
        stream = container.add_stream("libx264", rate=round(args.fps))
        stream.width, stream.height, stream.pix_fmt = frames[0].width, frames[0].height, "yuv420p"
        stream.options = {"crf": "23"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_image(frame)):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    print(f"==> {len(frames)} frames, {n_panels} panels -> {gif} ({gif.stat().st_size / 1e6:.1f} MB), {mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
