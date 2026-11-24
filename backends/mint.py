"""MINT (wuji-technology/wuji-ego-mint): one model that predicts the camera, both hands and their presence.

The reference backend: copy this file to add your own. The job (backends/envs/mint/) runs MINT over the whole clip
in 32-frame windows with the upstream smooth hand mode, on a 518x378 copy of the video, and writes
`pose_export.npz` in the `khora_mint_v1` layout:

    source_info           JSON: n_frames, fps, width, height (staged), original_width, original_height
    camera_to_world       (T, 4, 4)
    joints_world          (T, 2, 21, 3)   left, right; MANO-21 order
    confidence            (T, 2)          the model's hand presence
    hand_camera           (T, 218)        per hand 109 values: camera translation 3, orientation 6D, pose 90, betas 10
    intrinsics_per_frame  (T, 3, 3)       the predicted pinhole calibration, in staged pixels
    timings, model_timings  JSON

Two read-time settings change the result and are part of the version tag (not of the job folder's name, so
variants share one job):

- `presence_threshold` (default 0.6): a hand is kept on a frame when its presence is at least this.
- `focal_correction` (default off): when the clip has calibrated intrinsics, move each hand along the camera's z
  axis by the ratio of the true focal length to the one MINT predicted.
"""

import json
from pathlib import Path

import numpy as np

from backends.base import JobBackend
from backends.envs.mint.download_models import SOURCE_REVISION
from backends.envs.tolerance import frame_counts_match
from data_provider.base import Clip
from pose_format import ClipPose, HandPose, validate

# Checkpoint v1 at the pinned upstream commit (the one the job enforces), 32-frame windows, smooth hands.
BASE_RECIPE = f"v1-{SOURCE_REVISION[:7]}-w32-smooth"
# The job folder's name: what the job computes, without the two read-time settings.
JOB_RECIPE = BASE_RECIPE + "-r378x518"


class MintBackend(JobBackend):
    """MINT's own camera track, smoothed MANO hands and predicted per-frame pinhole calibration."""

    name = "mint"
    default_cmd = "backends/envs/mint/run_job.sh"
    staged_size = (518, 378)

    def __init__(self, cmd: str | None = None, presence_threshold: float = 0.6, focal_correction: bool = False) -> None:
        super().__init__(cmd)
        if not np.isfinite(presence_threshold) or not 0 <= presence_threshold <= 1:
            raise ValueError("MINT presence threshold must be finite and within [0, 1]")
        self.presence_threshold = presence_threshold
        self.focal_correction = focal_correction
        self.recipe = JOB_RECIPE
        self.version = recipe(presence_threshold, focal_correction)

    def read_export(self, export: Path, clip: Clip) -> ClipPose:
        with np.load(export, allow_pickle=False) as data:
            if str(data["format"]) != "khora_mint_v1":
                raise ValueError("Unsupported MINT export")
            info = json.loads(str(data["source_info"]))
            n, fps = int(info["n_frames"]), float(info["fps"])
            staged_width, staged_height = int(info["width"]), int(info["height"])
            width = int(info.get("original_width", staged_width))
            height = int(info.get("original_height", staged_height))
            if min(width, height, staged_width, staged_height) <= 0:
                raise ValueError("MINT source and staged dimensions must be positive")
            if not frame_counts_match(n, clip.n_frames):
                raise ValueError("MINT export frame count differs from clip")
            if not np.isclose(clip.fps, fps):
                raise ValueError("MINT export FPS differs from clip")
            joints = np.asarray(data["joints_world"], float)
            presence = np.asarray(data["confidence"], float)
            raw_hand = np.asarray(data["hand_camera"], float)
            calibration = np.asarray(data["intrinsics_per_frame"], float)
            camera = np.asarray(data["camera_to_world"], float)
            timings = json.loads(str(data["timings"]))
        if joints.shape != (n, 2, 21, 3) or presence.shape != (n, 2) or raw_hand.shape != (n, 218):
            raise ValueError("MINT hand arrays do not match the source frame axis")
        if not np.isfinite(presence).all() or np.any((presence < 0) | (presence > 1)):
            raise ValueError("MINT confidence must be finite and within [0, 1]")
        if (
            calibration.shape != (n, 3, 3)
            or not np.isfinite(calibration).all()
            or np.any(calibration[:, (0, 1), (0, 1)] <= 0)
        ):
            raise ValueError("MINT per-frame intrinsics must be finite pinhole matrices")
        # The calibration is predicted on the staged copy; express it in the clip's own pixels.
        calibration[:, 0, :] *= width / staged_width
        calibration[:, 1, :] *= height / staged_height

        source = clip.intrinsics or {}
        keys = ("fx", "fy", "cx", "cy", "width", "height")
        calibrated = (
            self.focal_correction
            and source.get("model", "pinhole") == "pinhole"
            and not np.any(source.get("distortion") or [])
            and all(source.get(key) is not None and np.isfinite(float(source[key])) for key in keys)
            and all(float(source[key]) > 0 for key in ("fx", "fy", "width", "height"))
        )
        depth_delta = np.zeros((n, 2))
        if calibrated:
            correction = (float(source["fx"]) / calibration[:, 0, 0] + float(source["fy"]) / calibration[:, 1, 1]) / 2
            inverse = np.linalg.inv(camera)
            local = np.einsum("tij,thkj->thki", inverse[:, :3, :3], joints) + inverse[:, None, None, :3, 3]
            depth_delta = local[:, :, 0, 2] * (correction[:, None] - 1)
            # A whole-hand translation preserves shape, unlike scaling every joint's depth.
            local[..., 2] += depth_delta[:, :, None]
            joints = np.einsum("tij,thkj->thki", camera[:, :3, :3], local) + camera[:, None, None, :3, 3]

        tracked = (presence >= self.presence_threshold) & np.isfinite(joints).all(axis=(2, 3))
        hands = []
        for side in range(2):
            parameters = raw_hand[:, 109 * side : 109 * (side + 1)].copy()
            parameters[:, 2] += depth_delta[:, side]
            mano = {
                "transl_cam": parameters[:, :3],
                "orient6d": parameters[:, 3:9],
                "pose6d": parameters[:, 9:99],
                "betas": np.repeat(parameters[:, 99:109].mean(0, keepdims=True), n, axis=0),
            }
            hands.append(
                HandPose(
                    np.where(tracked[:, side, None, None], joints[:, side], np.nan),
                    np.where(tracked[:, side], presence[:, side], 0.0),
                    tracked[:, side],
                    mano,
                )
            )
        k = np.median(calibration, axis=0)
        intrinsics = dict(source) if calibrated else dict(
            model="pinhole",
            fx=float(k[0, 0]),
            fy=float(k[1, 1]),
            cx=float(k[0, 2]),
            cy=float(k[1, 2]),
            width=width,
            height=height,
            distortion=None,
        )  # fmt: skip
        extras = dict(
            backend=dict(name=self.name, version=self.version),
            camera_intrinsics_estimated=not calibrated,
            intrinsics_per_frame=calibration,
            hand_presence=presence,
            presence_threshold=self.presence_threshold,
            mano_space="camera",
            camera_coverage=1.0,
            timings=timings,
        )
        pose = ClipPose(clip.clip_id, fps, n, camera, hands[0], hands[1], intrinsics=intrinsics, extras=extras)
        validate(pose)
        return pose


def recipe(presence_threshold: float, focal_correction: bool) -> str:
    """The version tag of a result: the job recipe plus the two read-time settings."""
    tag = BASE_RECIPE + "-p" + repr(float(presence_threshold)).replace(".", "p")
    return tag + ("-kz" if focal_correction else "") + "-r378x518"
