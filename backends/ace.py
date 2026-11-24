"""ACE-Ego-Hand (ggxxii/ACE-Ego-Hand) hands with three cameras: ViPE, HaWoR's masked DROID-SLAM, or LingBot-Map.

ACE-Ego-Hand predicts both hands in camera space on every frame from the video alone (a video diffusion backbone
re-purposed as a feature extractor, no hand detector) but no camera. So each `ace_*` backend pairs its hand stage
with a camera stage, and the three share one job (backends/envs/ace/): the hand stage runs once per clip, the
camera stage is the backend's own:

    ace_vipe      ViPE (nv-tlabs/vipe), metric scale from its depth prior
    ace_hawor     HaWoR's camera stage (masked DROID-SLAM, Metric3D scale), the `hawor` backend's own job
    ace_lingbot   LingBot-Map (robbyant/lingbot-map), up to scale; Metric3D depth sets the scale

The job writes `pose_export.npz` in the `khora_ace_v1` layout (backends/envs/ace/job.py describes it): camera-space
hands next to the camera trajectory. This adapter moves the hands into the camera stage's world frame and decides
presence: a hand is kept on a frame when the model's in-frame presence (`exists_2d`) is at least
`presence_threshold` (0.5, upstream's gate). That threshold is a read-time setting: part of the version tag, not of
the job folder, so variants share one job.
"""

import json
from pathlib import Path
from typing import ClassVar

import numpy as np

from backends.base import JobBackend
from backends.envs.ace.download_models import SOURCE_REVISION
from backends.envs.tolerance import frame_counts_match
from backends.hawor import UPSTREAM_SLAM_BUFFER, pinhole_focal
from backends.hawor import job_recipe as hawor_job_recipe
from data_provider.base import Clip
from pose_format import ClipPose, HandPose, validate

HANDS_RECIPE = f"k-{SOURCE_REVISION[:7]}-tiled-w832"  # the calibrated checkpoint, upstream's inference settings
UPSTREAM_PRESENCE_THRESHOLD = 0.5


class AceBackend(JobBackend):
    """ACE-Ego-Hand hands in the world frame of one camera stage; subclasses name the camera."""

    camera: ClassVar[str]  # the job's --camera: vipe, hawor, lingbot
    camera_recipe: ClassVar[str]  # what the camera stage is, for the version tag
    default_cmd = "backends/envs/ace/run_job.sh"
    staged_size = None  # the job downsizes the frames itself (hands at 832 px wide, the camera as it needs)

    def __init__(self, cmd: str | None = None, presence_threshold: float = UPSTREAM_PRESENCE_THRESHOLD) -> None:
        super().__init__(cmd)
        if not np.isfinite(presence_threshold) or not 0 <= presence_threshold <= 1:
            raise ValueError("ACE presence threshold must be finite and within [0, 1]")
        self.presence_threshold = float(presence_threshold)
        self.cmd = f"{self.cmd} --camera {self.camera}"
        self.recipe = job_recipe(self.camera_recipe)
        self.version = recipe(self.camera_recipe, self.presence_threshold)

    def job_args(self, clip: Clip, work: Path) -> list[str]:
        """The clip's calibration (the calibrated checkpoint needs one) and the clip's shared stage folder."""
        source = clip.intrinsics or {}
        if pinhole_focal(clip) is None or any(source.get(key) is None for key in ("cx", "cy")):
            raise ValueError(f"{clip.clip_id}: the ACE backends need a pinhole calibration (fx, fy, cx, cy)")
        intrinsics = ",".join(f"{float(source[key]):.4f}" for key in ("fx", "fy", "cx", "cy"))
        args = ["--intrinsics", intrinsics, "--stages", str(work.parent / "_stages")]
        if self.camera == "hawor":  # the hawor backend's own job folder, next to this one, named by its recipe
            args += ["--hawor-job", f"hawor-{hawor_job_recipe(UPSTREAM_SLAM_BUFFER)}"]
        return args

    def read_export(self, export: Path, clip: Clip) -> ClipPose:
        with np.load(export, allow_pickle=False) as data:
            if str(data["format"]) != "khora_ace_v1":
                raise ValueError("Unsupported ACE export")
            info = json.loads(str(data["source_info"]))
            n, fps = int(info["n_frames"]), float(info["fps"])
            width, height = int(info["width"]), int(info["height"])
            if min(width, height, n) <= 0:
                raise ValueError("ACE source dimensions and frame count must be positive")
            if not frame_counts_match(n, clip.n_frames):
                raise ValueError("ACE export frame count differs from clip")
            if not np.isclose(clip.fps, fps):
                raise ValueError("ACE export FPS differs from clip")
            camera = np.asarray(data["camera_to_world"], float)
            camera_valid = np.asarray(data["camera_valid"], bool)
            joints_cam = np.asarray(data["joints_cam"], float)
            exists_2d = np.asarray(data["exists_2d"], float)
            exists_3d = np.asarray(data["exists_3d"], float)
            mano = {
                key: np.asarray(data[f"mano_{key}"], float)
                for key in ("global_orient", "hand_pose", "betas", "cam_trans")
            }
            calibration = np.asarray(data["intrinsics"], float)
            camera_k = np.asarray(data["camera_intrinsics"], float)
            camera_focal_given = bool(data["camera_focal_given"])
            camera_scale = float(data["camera_scale"])
            camera_extras = json.loads(str(data["camera_extras"]))
            stages = json.loads(str(data["stages"]))
            timings = json.loads(str(data["timings"]))
        if camera.shape != (n, 4, 4) or not np.isfinite(camera).all():
            raise ValueError("ACE camera trajectory must be finite (n, 4, 4) poses")
        if joints_cam.shape != (n, 2, 21, 3) or exists_2d.shape != (n, 2) or camera_valid.shape != (n,):
            raise ValueError("ACE hand arrays do not match the source frame axis")
        if not np.isfinite(exists_2d).all() or np.any((exists_2d < 0) | (exists_2d > 1)):
            raise ValueError("ACE presence must be finite and within [0, 1]")
        if calibration.shape != (4,) or not np.isfinite(calibration).all() or np.any(calibration[:2] <= 0):
            raise ValueError("ACE intrinsics must be finite fx fy cx cy with positive focal lengths")

        # Camera space to the camera stage's world frame. Frames the camera stage did not cover carry its nearest
        # pose, so the hands stay consistent with the camera on every frame (the camera metrics skip nothing).
        joints = np.einsum("tij,thkj->thki", camera[:, :3, :3], joints_cam) + camera[:, None, None, :3, 3]
        tracked = (exists_2d >= self.presence_threshold) & np.isfinite(joints).all(axis=(2, 3))
        hands = []
        for side in range(2):
            hands.append(
                HandPose(
                    np.where(tracked[:, side, None, None], joints[:, side], np.nan),
                    np.where(tracked[:, side], exists_2d[:, side], 0.0),
                    tracked[:, side],
                    {key: value[:, side] for key, value in mano.items()},
                )
            )
        source = clip.intrinsics or {}
        intrinsics = dict(source) if source else dict(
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
            camera_intrinsics_estimated=not camera_focal_given,
            camera_intrinsics=camera_k.tolist(),
            camera_scale=camera_scale,
            camera_stage=camera_extras,
            camera_coverage=float(camera_valid.mean()),
            hand_presence=exists_2d,
            hand_presence_3d=exists_3d,
            presence_threshold=self.presence_threshold,
            mano_space="camera",
            stages=stages,
            timings=timings,
        )
        pose = ClipPose(clip.clip_id, fps, n, camera, hands[0], hands[1], intrinsics=intrinsics, extras=extras)
        validate(pose)
        return pose


class AceVipeBackend(AceBackend):
    """ACE-Ego-Hand hands on ViPE's camera."""

    name = "ace_vipe"
    camera = "vipe"
    camera_recipe = "vipe"


class AceHaworBackend(AceBackend):
    """ACE-Ego-Hand hands on HaWoR's camera (masked DROID-SLAM with Metric3D scale)."""

    name = "ace_hawor"
    camera = "hawor"
    camera_recipe = "hawor"


class AceLingbotBackend(AceBackend):
    """ACE-Ego-Hand hands on LingBot-Map's camera, put on the metric scale with Metric3D depth."""

    name = "ace_lingbot"
    camera = "lingbot"
    camera_recipe = "lingbot"


def job_recipe(camera: str) -> str:
    """The job folder's name: the hand stage recipe and the camera stage."""
    return f"v1-{HANDS_RECIPE}-{camera}"


def recipe(camera: str, presence_threshold: float) -> str:
    """The version tag of a result: the job recipe plus the read-time presence threshold."""
    return job_recipe(camera) + "-p" + repr(float(presence_threshold)).replace(".", "p")
