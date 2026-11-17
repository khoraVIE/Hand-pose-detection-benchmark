"""EgoVerse (github.com/GaTech-RL2/EgoVerse), the Project Aria episodes of the original release.

Local layout under the root (download steps in data_provider/README.md):

    processed_v3/aria/<episode id>.zarr/

Each <episode id>.zarr holds one episode: JPEG frames (`images.front_1`), per-frame poses (`obs_head_pose`,
`<side>.obs_aria_keypoints`, ...) and episode metadata in its attributes (fps, total_frames, intrinsics, ...). One
episode is one clip: clip id `egoverse-aria-<episode id>`.

Ground truth is the Aria device's own tracking (MPS): 21 hand landmarks per hand and the RGB camera's pose. Only the
aria episodes are used here: the release's other sub-sources carry poses estimated by a partner's pipeline, which are
model output, not device labels.
"""

import json
from collections.abc import Iterator
from typing import Any

import av
import numpy as np
import zarr

from data_provider.base import Clip, Dataset, GroundTruth
from utils.joints import aria_to_mano21

EPISODES = "processed_v3/aria"
PREFIX = "egoverse-aria-"


class EgoVerseAria(Dataset):
    """EgoVerse aria episodes: 640x480 frames, hands and camera from Aria MPS."""

    name = "egoverse_aria"

    def clip_ids(self) -> list[str]:
        # An episode counts only if its zarr metadata is there, so an interrupted download is not listed.
        return sorted(PREFIX + p.stem for p in (self.root / EPISODES).glob("*.zarr") if (p / "zarr.json").is_file())

    def load_clip(self, clip_id: str) -> Clip:
        episode, attrs = self.open_episode(clip_id)
        k = attrs["intrinsics"]["front_1"]  # 3x4 K matrix
        height, width, _ = attrs["features"]["images.front_1"]["shape"]
        return Clip(
            clip_id=clip_id,
            dataset=self.name,
            video=(self.root / EPISODES / f"{clip_id.removeprefix(PREFIX)}.zarr" / "images.front_1").as_posix(),
            fps=float(attrs["fps"]),
            n_frames=int(attrs["total_frames"]),  # the arrays are padded to a multiple of 100 rows; this is real
            width=width,
            height=height,
            intrinsics={
                "model": "pinhole",
                "fx": k[0][0],
                "fy": k[1][1],
                "cx": k[0][2],
                "cy": k[1][2],
                "width": width,
                "height": height,
                "distortion": None,
            },
            metadata={"task_description": str(attrs.get("task_description") or attrs.get("task") or "")},
        )

    def load_ground_truth(self, clip_id: str) -> GroundTruth:
        episode, attrs = self.open_episode(clip_id)
        n_frames = int(attrs["total_frames"])

        def read(name: str) -> np.ndarray | None:
            """One array cut to the real length; missing rows (all zero, or the 1e9 sentinel) become NaN."""
            if name not in episode:
                return None
            array = episode[name]
            assert isinstance(array, zarr.Array)
            data = np.asarray(array[:n_frames], dtype=np.float64)
            missing = (np.abs(data) > 1e8).any(axis=1) | (data == 0).all(axis=1)
            data[missing] = np.nan
            return data

        # The raw MPS points are `obs_aria_keypoints`; a few legacy episodes have no such array and keep the raw
        # points in `obs_keypoints`. In newer episodes `obs_keypoints` is a MANO fit (model output), never used.
        legacy = not any(f"{side}.obs_aria_keypoints" in episode for side in ("left", "right"))
        raw_name = "obs_keypoints" if legacy else "obs_aria_keypoints"
        hands = {}
        for side in ("left", "right"):
            raw = read(f"{side}.{raw_name}")  # None if this hand was not recorded
            hands[side] = None if raw is None else aria_to_mano21(raw.reshape(n_frames, 21, 3))
        head_pose = read("obs_head_pose")
        return GroundTruth(
            fps=float(attrs["fps"]),
            camera_to_world=None if head_pose is None else head_pose_to_c2w(head_pose),
            left=hands["left"],
            right=hands["right"],
        )

    def iter_frames(self, clip: Clip) -> Iterator[np.ndarray]:
        frames = zarr.open_array(clip.video, mode="r")
        for index in range(clip.n_frames):
            # zarr 3 returns variable-length bytes as 0-d object arrays, sometimes nested.
            item: Any = frames[index]
            while isinstance(item, np.ndarray) and item.ndim == 0:
                item = item.item()
            data = item.tobytes() if isinstance(item, np.ndarray) else bytes(item)
            codec = av.CodecContext.create("mjpeg", "r")
            decoded = codec.decode(av.Packet(data)) + codec.decode(None)
            if not decoded:
                raise ValueError(f"{clip.clip_id}: could not decode JPEG frame {index}")
            yield decoded[0].to_ndarray(format="rgb24")

    def open_episode(self, clip_id: str) -> tuple[zarr.Group, dict[str, Any]]:
        """Open one episode and read its attributes as a plain dict."""
        if not clip_id.startswith(PREFIX):
            raise ValueError(f"not an EgoVerse aria clip id (expected {PREFIX}<episode id>): {clip_id!r}")
        path = self.root / EPISODES / f"{clip_id.removeprefix(PREFIX)}.zarr"
        if not (path / "zarr.json").is_file():
            raise FileNotFoundError(f"EgoVerse episode not found: {path} (see data_provider/README.md)")
        episode = zarr.open_group(str(path), mode="r")
        return episode, json.loads(json.dumps(dict(episode.attrs)))


def head_pose_to_c2w(head_pose: np.ndarray) -> np.ndarray:
    """(T, 7) x, y, z, qw, qx, qy, qz -> (T, 4, 4) camera-to-world; NaN rows stay NaN.

    `obs_head_pose` is the RGB camera's pose with OpenCV axes and the quaternion's w first (checked by projecting
    the MPS keypoints onto the frames).
    """
    t, q = head_pose[:, :3], head_pose[:, 3:7]
    with np.errstate(invalid="ignore", divide="ignore"):
        w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    c2w = np.tile(np.eye(4), (len(head_pose), 1, 1))
    c2w[:, :3, :3] = np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=1),
        ],
        axis=1,
    )
    c2w[:, :3, 3] = t
    return c2w
