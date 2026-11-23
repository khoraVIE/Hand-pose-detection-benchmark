"""HaWoR (ThunderVVV/HaWoR): WiLoR hand detection, HaWoR hand motion, masked DROID-SLAM + Metric3D camera, infiller.

The job (backends/envs/hawor/) runs the four stages of upstream's demo unchanged, on the clip at its own size and
with its own focal length, and writes `pose_export.npz` in the `khora_hawor_v1` layout:

    source_info        JSON: n_frames, fps, width, height, staged_n_frames
    camera_to_world    (T, 4, 4)        DROID-SLAM's trajectory, translation in Metric3D's scale
    joints_world       (T, 2, 21, 3)    left, right; MANO-21 order; from the world-space MANO parameters
    valid              (T, 2)           1 where a hand is written (after the infiller: everywhere)
    detected           (T, 2)           1 where the model saw the hand (the infiller wrote the rest)
    mano_trans, mano_root_orient, mano_hand_pose, mano_betas   (T, 2, 3 | 3 | 45 | 10) world space, axis-angle
    intrinsics         (4,)             fx fy cx cy the job used; focal_given says whether fx came from the clip
    slam_scale, slam_keyframes, slam_buffer, timings

Two read-time settings are part of the version tag:

- `filled` ("keep", default; or "drop"): what to do with the frames the infiller made up. Kept, they get
  `filled_confidence` (0.3) so a reader can tell them from seen frames (confidence 1); dropped, they are NaN.
  A hand the model never saw on a clip has nothing to infill from and is always dropped.
- `slam_buffer` (512, upstream's default): DROID-SLAM's keyframe buffer, a job setting; raise it for long clips.
"""

import json
from pathlib import Path

import numpy as np

from backends.base import FRAME_COUNT_TOLERANCE_MIN, FRAME_COUNT_TOLERANCE_RATIO, JobBackend
from backends.envs.hawor.download_models import SOURCE_REVISION
from data_provider.base import Clip
from pose_format import ClipPose, HandPose, validate

# The published checkpoints at the pinned upstream commit (the one the job enforces), upstream's demo settings.
BASE_RECIPE = f"v1-{SOURCE_REVISION[:7]}"
UPSTREAM_SLAM_BUFFER = 512
FILLED_CHOICES = ("keep", "drop")


class HaworBackend(JobBackend):
    """HaWoR's world-space hands and DROID-SLAM camera, with the infiller's frames marked by a low confidence."""

    name = "hawor"
    default_cmd = "backends/envs/hawor/run_job.sh"
    staged_size = None  # upstream works at the clip's own size

    def __init__(
        self,
        cmd: str | None = None,
        filled: str = "keep",
        filled_confidence: float = 0.3,
        slam_buffer: int = UPSTREAM_SLAM_BUFFER,
    ) -> None:
        super().__init__(cmd)
        if filled not in FILLED_CHOICES:
            raise ValueError(f"HaWoR filled must be one of {FILLED_CHOICES}")
        if not np.isfinite(filled_confidence) or not 0 < filled_confidence <= 1:
            raise ValueError("HaWoR filled confidence must be finite and within (0, 1]")
        if int(slam_buffer) != slam_buffer or slam_buffer < 64:
            raise ValueError("HaWoR SLAM buffer must be an integer of at least 64")
        self.filled = filled
        self.filled_confidence = float(filled_confidence)
        self.slam_buffer = int(slam_buffer)
        self.recipe = job_recipe(self.slam_buffer)
        self.version = recipe(self.filled, self.filled_confidence, self.slam_buffer)

    def job_args(self, clip: Clip, work: Path) -> list[str]:
        """The clip's focal length when it is calibrated (pinhole, in its own pixels); DROID's buffer if changed."""
        args = []
        focal = pinhole_focal(clip)
        if focal is not None:
            args += ["--focal", f"{focal:.4f}"]
        if self.slam_buffer != UPSTREAM_SLAM_BUFFER:
            args += ["--slam-buffer", str(self.slam_buffer)]
        return args

    def read_export(self, export: Path, clip: Clip) -> ClipPose:
        with np.load(export, allow_pickle=False) as data:
            if str(data["format"]) != "khora_hawor_v1":
                raise ValueError("Unsupported HaWoR export")
            info = json.loads(str(data["source_info"]))
            n, fps = int(info["n_frames"]), float(info["fps"])
            width, height = int(info["width"]), int(info["height"])
            if min(width, height, n) <= 0:
                raise ValueError("HaWoR source dimensions and frame count must be positive")
            if abs(clip.n_frames - n) > max(FRAME_COUNT_TOLERANCE_MIN, FRAME_COUNT_TOLERANCE_RATIO * n):
                raise ValueError("HaWoR export frame count differs from clip")
            if not np.isclose(clip.fps, fps):
                raise ValueError("HaWoR export FPS differs from clip")
            camera = np.asarray(data["camera_to_world"], float)
            joints = np.asarray(data["joints_world"], float)
            valid = np.asarray(data["valid"], float) > 0
            detected = np.asarray(data["detected"], float) > 0
            mano = {
                key: np.asarray(data[f"mano_{key}"], float) for key in ("trans", "root_orient", "hand_pose", "betas")
            }
            calibration = np.asarray(data["intrinsics"], float)
            focal_given = bool(data["focal_given"])
            scale = float(data["slam_scale"])
            keyframes = int(np.asarray(data["slam_keyframes"]).size)
            timings = json.loads(str(data["timings"]))
        if camera.shape != (n, 4, 4) or not np.isfinite(camera).all():
            raise ValueError("HaWoR camera trajectory must be finite (n, 4, 4) poses")
        if joints.shape != (n, 2, 21, 3) or valid.shape != (n, 2) or detected.shape != (n, 2):
            raise ValueError("HaWoR hand arrays do not match the source frame axis")
        if calibration.shape != (4,) or not np.isfinite(calibration).all() or np.any(calibration[:2] <= 0):
            raise ValueError("HaWoR intrinsics must be finite fx fy cx cy with positive focal lengths")

        finite = np.isfinite(joints).all(axis=(2, 3))
        seen = detected & valid & finite
        # The infiller fills every frame; its output for a hand it never saw on the clip is made from nothing.
        filled = valid & ~detected & finite & detected.any(axis=0)[None, :]
        confidence = np.where(seen, 1.0, 0.0)
        if self.filled == "keep":
            confidence = np.where(filled, self.filled_confidence, confidence)
        tracked = confidence > 0
        hands = []
        for side in range(2):
            parameters = {key: value[:, side] for key, value in mano.items()}
            hands.append(
                HandPose(
                    np.where(tracked[:, side, None, None], joints[:, side], np.nan),
                    confidence[:, side],
                    seen[:, side],
                    parameters,
                )
            )
        source = clip.intrinsics or {}
        intrinsics = dict(source) if focal_given and pinhole_focal(clip) is not None else dict(
            model="pinhole",
            fx=float(calibration[0]),
            fy=float(calibration[1]),
            cx=float(calibration[2]),
            cy=float(calibration[3]),
            width=width,
            height=height,
            distortion=None,
        )  # fmt: skip
        extras = dict(
            backend=dict(name=self.name, version=self.version),
            camera_intrinsics_estimated=not focal_given,
            hand_detected=detected,
            hand_filled_share=[float(filled[:, side].mean()) for side in range(2)],
            filled=self.filled,
            filled_confidence=self.filled_confidence,
            mano_space="world",
            slam_scale=scale,
            slam_keyframes=keyframes,
            camera_coverage=1.0,
            timings=timings,
        )
        pose = ClipPose(clip.clip_id, fps, n, camera, hands[0], hands[1], intrinsics=intrinsics, extras=extras)
        validate(pose)
        return pose


def pinhole_focal(clip: Clip) -> float | None:
    """The clip's focal length in pixels when it has a usable pinhole calibration (mean of fx and fy), else None."""
    source = clip.intrinsics or {}
    if source.get("model", "pinhole") != "pinhole" or np.any(source.get("distortion") or []):
        return None
    values = [source.get(key) for key in ("fx", "fy")]
    if any(value is None or not np.isfinite(float(value)) or float(value) <= 0 for value in values):
        return None
    return float(np.mean([float(value) for value in values]))


def job_recipe(slam_buffer: int) -> str:
    """The job folder's name: the checkpoint and source pin plus the job settings that differ from upstream's."""
    tag = BASE_RECIPE
    if slam_buffer != UPSTREAM_SLAM_BUFFER:
        tag += f"-b{slam_buffer}"
    return tag


def recipe(filled: str, filled_confidence: float, slam_buffer: int) -> str:
    """The version tag of a result: the job recipe plus the read-time settings."""
    tag = job_recipe(slam_buffer)
    if filled == "drop":
        return tag + "-nofill"
    return tag + "-fill" + repr(filled_confidence).replace(".", "p")
