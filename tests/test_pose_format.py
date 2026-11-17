import numpy as np
import pytest

from pose_format import HAND_JOINT_NAMES, ClipPose, load, save, validate


def test_joint_order_is_mano_21() -> None:
    assert len(HAND_JOINT_NAMES) == 21
    assert HAND_JOINT_NAMES[0] == "wrist"
    assert HAND_JOINT_NAMES[4] == "thumb_tip"
    assert HAND_JOINT_NAMES[-1] == "pinky_tip"


def test_valid_pose_passes(pose: ClipPose) -> None:
    validate(pose)


def test_untracked_hand_needs_zero_confidence(pose: ClipPose) -> None:
    pose.left.joints_world[3] = np.nan
    with pytest.raises(ValueError, match="confidence 0"):
        validate(pose)
    pose.left.confidence[3] = 0.0
    validate(pose)


def test_camera_must_be_finite_and_homogeneous(pose: ClipPose) -> None:
    pose.camera_to_world[0, 3] = [0.0, 0.0, 0.0, 2.0]
    with pytest.raises(ValueError, match="bottom row"):
        validate(pose)
    pose.camera_to_world[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate(pose)


def test_wrong_shapes_are_rejected(pose: ClipPose) -> None:
    pose.right.joints_world = pose.right.joints_world[:, :20]
    with pytest.raises(ValueError, match="right.joints_world"):
        validate(pose)


def test_save_load_round_trip(pose: ClipPose, tmp_path) -> None:  # type: ignore[no-untyped-def]
    pose.left.joints_world[2] = np.nan
    pose.left.confidence[2] = 0.0
    pose.left.mano = {"betas": np.zeros((pose.n_frames, 10))}
    pose.extras = {"backend": {"name": "toy", "version": "v0"}, "presence": np.arange(pose.n_frames)}
    loaded = load(save(pose, tmp_path / "pose.npz"))
    validate(loaded)
    assert (loaded.clip_id, loaded.fps, loaded.n_frames) == (pose.clip_id, pose.fps, pose.n_frames)
    np.testing.assert_allclose(loaded.camera_to_world, pose.camera_to_world)
    np.testing.assert_allclose(loaded.left.joints_world, pose.left.joints_world, atol=1e-6)
    assert loaded.left.visible is not None and loaded.left.visible.all()
    assert loaded.left.mano is not None and loaded.left.mano["betas"].shape == (pose.n_frames, 10)
    assert loaded.right.mano is None
    assert loaded.intrinsics == pose.intrinsics
    assert loaded.extras["backend"] == {"name": "toy", "version": "v0"}
    np.testing.assert_array_equal(loaded.extras["presence"], np.arange(pose.n_frames))


def test_load_rejects_other_files(tmp_path) -> None:  # type: ignore[no-untyped-def]
    np.savez(tmp_path / "other.npz", format="something_else")
    with pytest.raises(ValueError, match="not a khora_pose_v1"):
        load(tmp_path / "other.npz")
