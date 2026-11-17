"""Shared test pieces: a tiny synthetic dataset and pose, so no test needs downloaded data or a GPU."""

from collections.abc import Iterator

import numpy as np
import pytest

from data_provider.base import Clip, Dataset, GroundTruth
from pose_format import ClipPose, HandPose

N_FRAMES = 12


class ToyDataset(Dataset):
    """Twelve 64x48 frames of noise with a moving camera and two hands as ground truth."""

    name = "toy"

    def clip_ids(self) -> list[str]:
        return ["toy-000"]

    def load_clip(self, clip_id: str) -> Clip:
        intrinsics = dict(model="pinhole", fx=50.0, fy=50.0, cx=32.0, cy=24.0, width=64, height=48, distortion=None)
        return Clip(clip_id, self.name, "unused", 30.0, N_FRAMES, 64, 48, intrinsics)

    def load_ground_truth(self, clip_id: str) -> GroundTruth:
        pose = toy_pose()
        return GroundTruth(30.0, pose.camera_to_world, pose.left.joints_world, pose.right.joints_world)

    def iter_frames(self, clip: Clip) -> Iterator[np.ndarray]:
        rng = np.random.default_rng(0)
        for _ in range(clip.n_frames):
            yield rng.integers(0, 255, (clip.height, clip.width, 3), dtype=np.uint8)


def toy_pose(n: int = N_FRAMES) -> ClipPose:
    """A valid pose: the camera slides along x, both hands sit half a metre in front of it."""
    rng = np.random.default_rng(1)
    camera = np.tile(np.eye(4), (n, 1, 1))
    camera[:, 0, 3] = np.linspace(0.0, 0.3, n)
    hands = []
    for offset in (-0.1, 0.1):
        joints = rng.normal(scale=0.03, size=(1, 21, 3)) + [offset, 0.0, 0.5] + camera[:, None, :3, 3]
        hands.append(HandPose(joints, np.ones(n), np.ones(n, dtype=bool)))
    intrinsics = dict(model="pinhole", fx=50.0, fy=50.0, cx=32.0, cy=24.0, width=64, height=48, distortion=None)
    return ClipPose("toy-000", 30.0, n, camera, hands[0], hands[1], intrinsics=intrinsics)


@pytest.fixture
def pose() -> ClipPose:
    return toy_pose()


@pytest.fixture
def dataset(tmp_path) -> ToyDataset:  # type: ignore[no-untyped-def]
    return ToyDataset(tmp_path)
