"""The Dyn-HaMR adapter: version tags, the job arguments and the conversion of its export (no GPU, no env)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backends import BACKENDS
from backends.dynhamr import JOB_RECIPE, DynhamrBackend, recipe
from data_provider.base import Clip
from pose_format import validate
from tests.conftest import N_FRAMES, ToyDataset, toy_pose


def test_dynhamr_version_tags() -> None:
    assert JOB_RECIPE == "v1-fa9cd74-2a5b8ee-vipe"
    assert DynhamrBackend().version == "v1-fa9cd74-2a5b8ee-vipe-fill0p3"
    assert DynhamrBackend().recipe == JOB_RECIPE
    assert recipe("drop", 0.3) == "v1-fa9cd74-2a5b8ee-vipe-nofill"
    assert BACKENDS["dynhamr"] is DynhamrBackend
    with pytest.raises(ValueError, match="filled"):
        DynhamrBackend(filled="interpolate")
    with pytest.raises(ValueError, match="confidence"):
        DynhamrBackend(filled_confidence=0.0)


def test_job_args_pass_the_calibration_and_the_shared_stage_folder(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    work = tmp_path / "_jobs" / "toy" / "toy-000" / "dynhamr-x"
    assert DynhamrBackend().job_args(clip, work) == [
        "--intrinsics", "50.0000,50.0000,32.0000,24.0000", "--stages", str(work.parent / "_stages")
    ]  # fmt: skip
    assert DynhamrBackend().paths(tmp_path)[0] == DynhamrBackend(filled="drop").paths(tmp_path)[0]
    with pytest.raises(ValueError, match="calibration"):
        DynhamrBackend().job_args(Clip(**{**clip.__dict__, "intrinsics": None}), work)


def dynhamr_export(path: Path, n: int = N_FRAMES, **changes: Any) -> Path:
    """A Dyn-HaMR export of the toy clip: the left hand detected on the first half and interpolated on the second
    quarter, the right hand never tracked; the camera covers everything."""
    pose = toy_pose(n)
    joints = np.stack([pose.left.joints_world, pose.right.joints_world], axis=1)
    joints[:, 1] = np.nan
    detected = np.zeros((n, 2))
    detected[: n // 2, 0] = 1.0
    optimised = np.zeros((n, 2))
    optimised[: 3 * n // 4, 0] = 1.0
    joints[3 * n // 4 :, 0] = np.nan
    fields: dict[str, Any] = dict(
        format="khora_dynhamr_v1",
        source_info=json.dumps(dict(n_frames=n, fps=30.0, width=64, height=48)),
        camera_to_world=pose.camera_to_world,
        camera_valid=np.ones(n, bool),
        joints_world=joints,
        detected=detected,
        optimised=optimised,
        mano_trans=np.zeros((n, 2, 3)),
        mano_root_orient=np.zeros((n, 2, 3)),
        mano_hand_pose=np.zeros((n, 2, 45)),
        mano_betas=np.zeros((n, 2, 10)),
        intrinsics=np.array([50.0, 50.0, 32.0, 24.0]),
        world_scale=1.2,
        camera_intrinsics=np.array([50.0, 50.0, 32.0, 24.0]),
        camera_focal_given=True,
        camera_extras=json.dumps(dict(scale_source="test")),
        tracks=json.dumps({"000": 0}),
        timings=json.dumps(dict(optim_s=1.0)),
    )
    fields.update(changes)
    np.savez(path, **fields)
    return path


def test_read_export_marks_seen_filled_and_untracked_hands(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    export = dynhamr_export(tmp_path / "pose_export.npz")
    pose = DynhamrBackend().read_export(export, clip)
    validate(pose)
    half, span = N_FRAMES // 2, 3 * N_FRAMES // 4
    assert pose.left.confidence[:half].tolist() == [1.0] * half
    assert pose.left.confidence[half:span].tolist() == [0.3] * (span - half)
    assert pose.left.confidence[span:].tolist() == [0.0] * (N_FRAMES - span)
    assert pose.left.visible.tolist() == [True] * half + [False] * (N_FRAMES - half)
    assert np.allclose(pose.left.joints_world[:span], toy_pose().left.joints_world[:span])
    assert np.isnan(pose.right.joints_world).all() and (pose.right.confidence == 0).all()
    assert pose.extras["world_scale"] == 1.2
    assert pose.extras["hand_filled_share"] == [pytest.approx((span - half) / N_FRAMES), 0.0]
    assert pose.extras["mano_space"] == "world"
    assert pose.intrinsics == clip.intrinsics

    dropped = DynhamrBackend(filled="drop").read_export(export, clip)
    assert dropped.left.confidence[half:].tolist() == [0.0] * (N_FRAMES - half)
    assert np.isnan(dropped.left.joints_world[half:]).all()


def test_read_export_rejects_bad_exports(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    backend = DynhamrBackend()
    with pytest.raises(ValueError, match="Unsupported"):
        backend.read_export(dynhamr_export(tmp_path / "a.npz", format="khora_ace_v1"), clip)
    with pytest.raises(ValueError, match="frame count"):
        backend.read_export(dynhamr_export(tmp_path / "b.npz", n=N_FRAMES * 2), clip)
    with pytest.raises(ValueError, match="finite"):
        camera = toy_pose().camera_to_world.copy()
        camera[0, 0, 0] = np.nan
        backend.read_export(dynhamr_export(tmp_path / "c.npz", camera_to_world=camera), clip)
