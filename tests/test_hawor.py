"""The HaWoR adapter: version tags, the job arguments and the conversion of its export (no GPU, no env)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backends.hawor import HaworBackend, job_recipe, pinhole_focal, recipe
from data_provider.base import Clip
from pose_format import validate
from tests.conftest import N_FRAMES, ToyDataset, toy_pose


def test_hawor_version_tags() -> None:
    assert HaworBackend().version == "v1-66c7d41-fill0p3"
    assert HaworBackend().recipe == "v1-66c7d41"
    assert recipe("drop", 0.3, 512) == "v1-66c7d41-nofill"
    assert recipe("keep", 0.5, 1024) == "v1-66c7d41-b1024-fill0p5"
    assert job_recipe(1024) == "v1-66c7d41-b1024"
    with pytest.raises(ValueError, match="filled"):
        HaworBackend(filled="interpolate")
    with pytest.raises(ValueError, match="confidence"):
        HaworBackend(filled_confidence=0.0)
    with pytest.raises(ValueError, match="buffer"):
        HaworBackend(slam_buffer=10)


def test_job_folder_is_shared_by_the_read_time_settings(tmp_path: Path) -> None:
    keep, drop = HaworBackend(), HaworBackend(filled="drop")
    assert keep.version != drop.version
    assert keep.paths(tmp_path)[0] == drop.paths(tmp_path)[0] == tmp_path / "hawor-v1-66c7d41"
    assert HaworBackend(slam_buffer=1024).paths(tmp_path)[0] == tmp_path / "hawor-v1-66c7d41-b1024"


def test_job_args_pass_the_calibrated_focal_length(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    assert pinhole_focal(clip) == 50.0
    assert HaworBackend().job_args(clip, tmp_path) == ["--focal", "50.0000"]
    assert HaworBackend(slam_buffer=1024).job_args(clip, tmp_path) == ["--focal", "50.0000", "--slam-buffer", "1024"]
    uncalibrated = Clip(**{**clip.__dict__, "intrinsics": None})
    assert HaworBackend().job_args(uncalibrated, tmp_path) == []
    fisheye = Clip(**{**clip.__dict__, "intrinsics": {**clip.intrinsics, "model": "fisheye"}})
    assert pinhole_focal(fisheye) is None


def hawor_export(path: Path, n: int = N_FRAMES, **changes: Any) -> Path:
    """A HaWoR export of the toy clip: the left hand seen on the first half and infilled on the rest, the right
    hand never seen (infilled everywhere)."""
    pose = toy_pose(n)
    detected = np.zeros((n, 2))
    detected[: n // 2, 0] = 1.0
    fields: dict[str, Any] = dict(
        format="khora_hawor_v1",
        source_info=json.dumps(dict(n_frames=n, fps=30.0, width=64, height=48, staged_n_frames=n)),
        camera_to_world=pose.camera_to_world,
        joints_world=np.stack([pose.left.joints_world, pose.right.joints_world], axis=1),
        valid=np.ones((n, 2)),
        detected=detected,
        mano_trans=np.zeros((n, 2, 3)),
        mano_root_orient=np.zeros((n, 2, 3)),
        mano_hand_pose=np.zeros((n, 2, 45)),
        mano_betas=np.zeros((n, 2, 10)),
        intrinsics=np.array([50.0, 50.0, 32.0, 24.0]),
        focal_given=True,
        slam_scale=1.7,
        slam_keyframes=np.arange(0, n, 3),
        slam_buffer=512,
        timings=json.dumps(dict(slam_s=1.0)),
    )
    fields.update(changes)
    np.savez(path, **fields)
    return path


def test_read_export_marks_seen_filled_and_unseen_hands(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    export = hawor_export(tmp_path / "pose_export.npz")
    pose = HaworBackend().read_export(export, clip)
    validate(pose)
    half = N_FRAMES // 2
    assert pose.left.confidence[:half].tolist() == [1.0] * half
    assert pose.left.confidence[half:].tolist() == [0.3] * (N_FRAMES - half)
    assert np.isfinite(pose.left.joints_world).all()
    assert pose.left.visible.tolist() == [True] * half + [False] * (N_FRAMES - half)
    # A hand the model never saw is dropped although the infiller wrote it.
    assert pose.right.confidence.tolist() == [0.0] * N_FRAMES
    assert np.isnan(pose.right.joints_world).all()
    assert pose.intrinsics == clip.intrinsics
    assert pose.extras["slam_scale"] == 1.7
    assert pose.extras["hand_filled_share"] == [pytest.approx(1 - half / N_FRAMES), 0.0]
    assert pose.extras["mano_space"] == "world"
    assert pose.left.mano["hand_pose"].shape == (N_FRAMES, 45)

    dropped = HaworBackend(filled="drop").read_export(export, clip)
    assert dropped.left.confidence[half:].tolist() == [0.0] * (N_FRAMES - half)
    assert np.isnan(dropped.left.joints_world[half:]).all()
    assert np.isfinite(dropped.left.joints_world[:half]).all()


def test_read_export_uses_the_job_focal_when_the_clip_has_none(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = Clip(**{**dataset.load_clip("toy-000").__dict__, "intrinsics": None})
    pose = HaworBackend().read_export(hawor_export(tmp_path / "e.npz", focal_given=False), clip)
    assert pose.extras["camera_intrinsics_estimated"] is True
    assert pose.intrinsics == dict(
        model="pinhole", fx=50.0, fy=50.0, cx=32.0, cy=24.0, width=64, height=48, distortion=None
    )


def test_read_export_rejects_bad_exports(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    backend = HaworBackend()
    with pytest.raises(ValueError, match="Unsupported"):
        backend.read_export(hawor_export(tmp_path / "a.npz", format="khora_mint_v1"), clip)
    with pytest.raises(ValueError, match="frame count"):
        backend.read_export(hawor_export(tmp_path / "b.npz", n=N_FRAMES * 2), clip)
    with pytest.raises(ValueError, match="finite"):
        camera = toy_pose().camera_to_world.copy()
        camera[0, 0, 0] = np.nan
        backend.read_export(hawor_export(tmp_path / "c.npz", camera_to_world=camera), clip)
    with pytest.raises(ValueError, match="frame axis"):
        backend.read_export(hawor_export(tmp_path / "d.npz", detected=np.zeros((N_FRAMES, 3))), clip)
