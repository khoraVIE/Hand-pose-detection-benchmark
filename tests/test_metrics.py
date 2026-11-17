import numpy as np

from data_provider.base import GroundTruth
from pose_format import ClipPose
from utils.alignment import align_poses, umeyama
from utils.joints import ARIA_MPS_NAMES, EGODEX_25, aria_to_mano21, egodex_to_mano21
from utils.metrics import aggregate, average_precision, camera_metrics, mpjpe, pa_mpjpe, score_clip


def rotation(axis: list[float], degrees: float) -> np.ndarray:
    """Rodrigues' formula."""
    x, y, z = np.asarray(axis) / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = np.radians(degrees)
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def moved(pose: ClipPose, r: np.ndarray, t: np.ndarray) -> ClipPose:
    """The same motion seen from another world frame."""
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = r, t
    pose.camera_to_world = transform @ pose.camera_to_world
    for hand in (pose.left, pose.right):
        hand.joints_world = hand.joints_world @ r.T + t
    return pose


def test_umeyama_recovers_a_similarity() -> None:
    rng = np.random.default_rng(0)
    src = rng.normal(size=(30, 3))
    r, t = rotation([1, 2, 3], 40), np.array([0.5, -1.0, 2.0])
    s_fit, r_fit, t_fit = umeyama(src, 1.7 * src @ r.T + t, with_scale=True)
    assert np.isclose(s_fit, 1.7)
    np.testing.assert_allclose(r_fit, r, atol=1e-9)
    np.testing.assert_allclose(t_fit, t, atol=1e-9)


def test_pa_mpjpe_ignores_pose_and_scale_but_not_shape() -> None:
    rng = np.random.default_rng(0)
    gt = rng.normal(scale=0.05, size=(5, 21, 3))
    pred = 1.3 * gt @ rotation([0, 1, 0], 70).T + [1.0, 2.0, 3.0]
    assert pa_mpjpe(pred, gt) < 1e-9
    assert mpjpe(pred, gt) > 1.0
    pred[:, 4] += [0.02, 0.0, 0.0]
    assert pa_mpjpe(pred, gt) > 1e-4


def test_metrics_skip_missing_joints() -> None:
    gt = np.random.default_rng(0).normal(size=(3, 21, 3))
    pred = gt.copy()
    pred[0] = np.nan
    gt[1, 1] = np.nan
    assert pa_mpjpe(pred, gt) < 1e-9
    assert mpjpe(pred, gt) == 0.0
    assert np.isnan(mpjpe(np.full_like(gt, np.nan), gt))


def test_camera_metrics_are_zero_for_the_same_motion_in_another_frame(pose: ClipPose) -> None:
    gt = pose.camera_to_world.copy()
    pred = moved(pose, rotation([1, 0, 1], 25), np.array([3.0, 0.0, -1.0])).camera_to_world
    metrics = camera_metrics(pred, gt)
    assert metrics["cam_ate_m"] < 1e-9
    assert metrics["cam_rot_err_deg"] < 1e-5
    assert np.isclose(metrics["cam_scale"], 1.0)
    assert np.isclose(metrics["cam_path_len_pred_m"], metrics["cam_path_len_gt_m"])
    _, r, _ = align_poses(pred, gt, with_scale=False)
    np.testing.assert_allclose(r, rotation([1, 0, 1], 25).T, atol=1e-9)


def test_camera_scale_error_shows_in_ate_and_scale(pose: ClipPose) -> None:
    gt = pose.camera_to_world.copy()
    pred = gt.copy()
    pred[:, :3, 3] *= 2.0
    metrics = camera_metrics(pred, gt)
    assert metrics["cam_ate_m"] > 0.05
    assert metrics["cam_ate_scaled_m"] < 1e-9
    assert np.isclose(metrics["cam_scale"], 0.5)


def test_average_precision() -> None:
    box = np.tile([10.0, 10.0, 30.0, 30.0], (4, 1))
    conf = np.ones(4)
    assert average_precision(box, conf, box) == 1.0
    assert average_precision(box + 100, conf, box) == 0.0
    assert average_precision(np.full((4, 4), np.nan), np.zeros(4), box) == 0.0
    assert np.isnan(average_precision(box, conf, np.full((4, 4), np.nan)))
    # A detection on a frame without ground truth is a false positive, ranked last here.
    gt = box.copy()
    gt[3] = np.nan
    assert average_precision(box, np.array([0.9, 0.8, 0.7, 0.1]), gt) == 1.0
    assert average_precision(box, np.array([0.1, 0.8, 0.7, 0.9]), gt) < 1.0


def test_score_clip_is_zero_for_a_perfect_prediction_in_another_frame(pose: ClipPose) -> None:
    gt = GroundTruth(30.0, pose.camera_to_world.copy(), pose.left.joints_world.copy(), pose.right.joints_world.copy())
    metrics = score_clip(moved(pose, rotation([0, 0, 1], 90), np.array([1.0, 1.0, 1.0])), gt)
    for name in ("hand_pa_mpjpe_mm", "hand_ra_mpjpe_mm", "hand_cam_mpjpe_mm", "hand_ga_mpjpe_mm", "cam_ate_m"):
        assert metrics[name] < 1e-4, name
    assert metrics["hand_frames_scored"] == 1.0
    assert metrics["hand_det_map"] == 1.0


def test_score_clip_counts_untracked_frames_and_works_without_a_camera(pose: ClipPose) -> None:
    gt = GroundTruth(30.0, None, pose.left.joints_world.copy(), None)
    pose.left.joints_world[:6] = np.nan
    pose.left.confidence[:6] = 0.0
    metrics = score_clip(pose, gt)
    assert metrics["hand_frames_scored"] == 0.5
    assert metrics["hand_pa_mpjpe_mm"] < 1e-4
    assert metrics["hand_ra_mpjpe_mm"] < 1e-4
    assert "cam_ate_m" not in metrics and "hand_cam_mpjpe_mm" not in metrics


def test_aggregate_ignores_nan_and_absent_metrics() -> None:
    mean = aggregate([{"a": 1.0, "b": float("nan")}, {"a": 3.0}, {"a": float("nan"), "b": 2.0}])
    assert mean == {"a": 2.0, "b": 2.0}


def test_joint_maps() -> None:
    egodex = np.arange(25, dtype=float)[None, :, None].repeat(3, axis=2)
    mapped = egodex_to_mano21(egodex)[0, :, 0]
    assert mapped[0] == EGODEX_25.index("Hand")
    assert mapped[8] == EGODEX_25.index("IndexFingerTip")
    assert EGODEX_25.index("IndexFingerMetacarpal") not in mapped
    aria = np.arange(21, dtype=float)[None, :, None].repeat(3, axis=2)
    mapped = aria_to_mano21(aria)[0, :, 0]
    assert mapped[0] == ARIA_MPS_NAMES.index("WRIST")
    assert np.isnan(mapped[1])  # no thumb base in Aria
    assert mapped[20] == ARIA_MPS_NAMES.index("PINKY_FINGERTIP")
