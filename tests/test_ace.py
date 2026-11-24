"""The ACE adapters: version tags, the job arguments and the conversion of the shared export (no GPU, no env)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backends import BACKENDS
from backends.ace import HANDS_RECIPE, AceHaworBackend, AceLingbotBackend, AceVipeBackend, job_recipe, recipe
from data_provider.base import Clip
from pose_format import validate
from tests.conftest import N_FRAMES, ToyDataset, toy_pose


def test_ace_version_tags() -> None:
    assert HANDS_RECIPE == "k-59da83b-tiled-w832"
    assert AceVipeBackend().version == "v1-k-59da83b-tiled-w832-vipe-p0p5"
    assert AceHaworBackend().recipe == "v1-k-59da83b-tiled-w832-hawor"
    assert AceLingbotBackend(presence_threshold=0.3).version == "v1-k-59da83b-tiled-w832-lingbot-p0p3"
    assert recipe("vipe", 0.5) == job_recipe("vipe") + "-p0p5"
    assert {name: BACKENDS[name] for name in ("ace_vipe", "ace_hawor", "ace_lingbot")} == {
        "ace_vipe": AceVipeBackend,
        "ace_hawor": AceHaworBackend,
        "ace_lingbot": AceLingbotBackend,
    }
    with pytest.raises(ValueError, match="presence threshold"):
        AceVipeBackend(presence_threshold=2)


def test_the_three_backends_share_the_hand_stage_but_not_the_job_folder(tmp_path: Path) -> None:
    folders = {cls().paths(tmp_path)[0] for cls in (AceVipeBackend, AceHaworBackend, AceLingbotBackend)}
    assert len(folders) == 3
    assert AceVipeBackend().paths(tmp_path)[0] == AceVipeBackend(presence_threshold=0.2).paths(tmp_path)[0]
    assert AceVipeBackend("srun launcher.sh").cmd == "srun launcher.sh --camera vipe"


def test_job_args_pass_the_calibration_and_the_shared_stage_folder(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    work = tmp_path / "_jobs" / "toy" / "toy-000" / "ace_vipe-x"
    assert AceVipeBackend().job_args(clip, work) == [
        "--intrinsics", "50.0000,50.0000,32.0000,24.0000", "--stages", str(work.parent / "_stages")
    ]  # fmt: skip
    assert AceHaworBackend().job_args(clip, work)[-2:] == ["--hawor-job", "hawor-v1-66c7d41"]
    with pytest.raises(ValueError, match="calibration"):
        AceVipeBackend().job_args(Clip(**{**clip.__dict__, "intrinsics": None}), work)


def ace_export(path: Path, n: int = N_FRAMES, **changes: Any) -> Path:
    """An ACE export of the toy clip: hands given in camera space, the camera covering the first half of the clip."""
    pose = toy_pose(n)
    camera = pose.camera_to_world
    world = np.stack([pose.left.joints_world, pose.right.joints_world], axis=1)
    inverse = np.linalg.inv(camera)
    joints_cam = np.einsum("tij,thkj->thki", inverse[:, :3, :3], world) + inverse[:, None, None, :3, 3]
    exists = np.stack([np.linspace(0.0, 1.0, n), np.full(n, 0.9)], axis=1)
    valid = np.zeros(n, bool)
    valid[: n // 2] = True
    fields: dict[str, Any] = dict(
        format="khora_ace_v1",
        source_info=json.dumps(dict(n_frames=n, fps=30.0, width=64, height=48)),
        camera_to_world=camera,
        camera_valid=valid,
        joints_cam=joints_cam,
        joints_cam_direct=joints_cam,
        exists_2d=exists,
        exists_3d=np.ones((n, 2)),
        mano_global_orient=np.zeros((n, 2, 3, 3)),
        mano_hand_pose=np.zeros((n, 2, 15, 3, 3)),
        mano_betas=np.zeros((n, 2, 10)),
        mano_cam_trans=np.zeros((n, 2, 3)),
        intrinsics=np.array([50.0, 50.0, 32.0, 24.0]),
        camera_intrinsics=np.array([48.0, 48.0, 32.0, 24.0]),
        camera_focal_given=False,
        camera_scale=1.3,
        camera_extras=json.dumps(dict(scale_source="test")),
        pnp_accept_frac=0.9,
        stages=json.dumps(dict(hands="h", camera="c")),
        timings=json.dumps(dict(hands_predict_s=1.0)),
    )
    fields.update(changes)
    np.savez(path, **fields)
    return path


def test_read_export_moves_the_hands_to_the_world_and_gates_presence(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    export = ace_export(tmp_path / "pose_export.npz")
    pose = AceVipeBackend().read_export(export, clip)
    validate(pose)
    expected = toy_pose()
    kept = np.linspace(0.0, 1.0, N_FRAMES) >= 0.5
    assert pose.left.visible.tolist() == kept.tolist()
    assert np.allclose(pose.left.joints_world[kept], expected.left.joints_world[kept])
    assert np.isnan(pose.left.joints_world[~kept]).all() and (pose.left.confidence[~kept] == 0).all()
    assert np.allclose(pose.right.joints_world, expected.right.joints_world)
    assert pose.right.confidence.tolist() == [pytest.approx(0.9)] * N_FRAMES
    assert pose.extras["camera_coverage"] == pytest.approx(0.5)
    assert pose.extras["camera_intrinsics_estimated"] is True
    assert pose.extras["camera_scale"] == 1.3
    assert pose.intrinsics == clip.intrinsics
    assert pose.left.mano["hand_pose"].shape == (N_FRAMES, 15, 3, 3)

    lenient = AceVipeBackend(presence_threshold=0.0).read_export(export, clip)
    assert lenient.left.visible.all()


def test_read_export_rejects_bad_exports(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    backend = AceHaworBackend()
    with pytest.raises(ValueError, match="Unsupported"):
        backend.read_export(ace_export(tmp_path / "a.npz", format="khora_mint_v1"), clip)
    with pytest.raises(ValueError, match="frame count"):
        backend.read_export(ace_export(tmp_path / "b.npz", n=N_FRAMES * 2), clip)
    with pytest.raises(ValueError, match="presence"):
        backend.read_export(ace_export(tmp_path / "c.npz", exists_2d=np.full((N_FRAMES, 2), 1.5)), clip)
    with pytest.raises(ValueError, match="finite"):
        camera = toy_pose().camera_to_world.copy()
        camera[0, 0, 0] = np.nan
        backend.read_export(ace_export(tmp_path / "d.npz", camera_to_world=camera), clip)
