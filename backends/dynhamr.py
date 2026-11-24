"""Dyn-HaMR (ZhengdiYu/Dyn-HaMR): HaMeR hands per frame, then a joint optimisation over the clip on ViPE's camera.

The job (backends/envs/dynhamr/) runs upstream's pipeline as its `run_opt.py data=video_vipe` does: WiLoR's
detector and HaMeR (upstream's fork) on every frame, the camera from the ViPE stage this repo shares between
backends, then upstream's two optimisation stages over the whole clip (root fit, then the smooth fit of pose, shape,
translation and the world scale of the camera translation); the motion prior stays off, as in upstream's default
configuration. It writes `pose_export.npz` in the `khora_dynhamr_v1` layout (backends/envs/dynhamr/job.py
describes it): world-space hands and camera on the staged frame axis, with `detected` (HaMeR saw the hand) and
`optimised` (the optimiser produced it: between a hand's first and last detection, upstream interpolates the gaps).

One read-time setting is part of the version tag: `filled` ("keep", default; or "drop"): what to do with the frames
between detections, which upstream interpolates. Kept, they get `filled_confidence` (0.3); dropped, they are NaN.
"""

import json
from pathlib import Path

import numpy as np

from backends.base import JobBackend
from backends.envs.dynhamr.download_models import HAMER_REVISION, SOURCE_REVISION
from backends.envs.tolerance import frame_counts_match
from backends.hawor import pinhole_focal
from data_provider.base import Clip
from pose_format import ClipPose, HandPose, validate

# Upstream's pinned source and its HaMeR fork, ViPE's camera, upstream's default optimisation settings.
JOB_RECIPE = f"v1-{SOURCE_REVISION[:7]}-{HAMER_REVISION[:7]}-vipe"
FILLED_CHOICES = ("keep", "drop")


class DynhamrBackend(JobBackend):
    """Dyn-HaMR's optimised world-space hands and its rescaled ViPE camera."""

    name = "dynhamr"
    default_cmd = "backends/envs/dynhamr/run_job.sh"
    staged_size = None  # upstream works at the clip's own size

    def __init__(self, cmd: str | None = None, filled: str = "keep", filled_confidence: float = 0.3) -> None:
        super().__init__(cmd)
        if filled not in FILLED_CHOICES:
            raise ValueError(f"Dyn-HaMR filled must be one of {FILLED_CHOICES}")
        if not np.isfinite(filled_confidence) or not 0 < filled_confidence <= 1:
            raise ValueError("Dyn-HaMR filled confidence must be finite and within (0, 1]")
        self.filled = filled
        self.filled_confidence = float(filled_confidence)
        self.recipe = JOB_RECIPE
        self.version = recipe(self.filled, self.filled_confidence)

    def job_args(self, clip: Clip, work: Path) -> list[str]:
        """The clip's calibration (upstream's cameras need one) and the clip's shared stage folder."""
        source = clip.intrinsics or {}
        if pinhole_focal(clip) is None or any(source.get(key) is None for key in ("cx", "cy")):
            raise ValueError(f"{clip.clip_id}: the Dyn-HaMR backend needs a pinhole calibration (fx, fy, cx, cy)")
        intrinsics = ",".join(f"{float(source[key]):.4f}" for key in ("fx", "fy", "cx", "cy"))
        return ["--intrinsics", intrinsics, "--stages", str(work.parent / "_stages")]

    def read_export(self, export: Path, clip: Clip) -> ClipPose:
        with np.load(export, allow_pickle=False) as data:
            if str(data["format"]) != "khora_dynhamr_v1":
                raise ValueError("Unsupported Dyn-HaMR export")
            info = json.loads(str(data["source_info"]))
            n, fps = int(info["n_frames"]), float(info["fps"])
            width, height = int(info["width"]), int(info["height"])
            if min(width, height, n) <= 0:
                raise ValueError("Dyn-HaMR source dimensions and frame count must be positive")
            if not frame_counts_match(n, clip.n_frames):
                raise ValueError("Dyn-HaMR export frame count differs from clip")
            if not np.isclose(clip.fps, fps):
                raise ValueError("Dyn-HaMR export FPS differs from clip")
            camera = np.asarray(data["camera_to_world"], float)
            camera_valid = np.asarray(data["camera_valid"], bool)
            joints = np.asarray(data["joints_world"], float)
            detected = np.asarray(data["detected"], float) > 0
            optimised = np.asarray(data["optimised"], float) > 0
            mano = {
                key: np.asarray(data[f"mano_{key}"], float) for key in ("trans", "root_orient", "hand_pose", "betas")
            }
            calibration = np.asarray(data["intrinsics"], float)
            world_scale = float(data["world_scale"])
            camera_k = np.asarray(data["camera_intrinsics"], float)
            camera_focal_given = bool(data["camera_focal_given"])
            camera_extras = json.loads(str(data["camera_extras"]))
            timings = json.loads(str(data["timings"]))
        if camera.shape != (n, 4, 4) or not np.isfinite(camera).all():
            raise ValueError("Dyn-HaMR camera trajectory must be finite (n, 4, 4) poses")
        if joints.shape != (n, 2, 21, 3) or detected.shape != (n, 2) or optimised.shape != (n, 2):
            raise ValueError("Dyn-HaMR hand arrays do not match the source frame axis")
        if calibration.shape != (4,) or not np.isfinite(calibration).all() or np.any(calibration[:2] <= 0):
            raise ValueError("Dyn-HaMR intrinsics must be finite fx fy cx cy with positive focal lengths")

        finite = np.isfinite(joints).all(axis=(2, 3))
        seen = detected & optimised & finite
        filled = optimised & ~detected & finite
        confidence = np.where(seen, 1.0, 0.0)
        if self.filled == "keep":
            confidence = np.where(filled, self.filled_confidence, confidence)
        tracked = confidence > 0
        hands = []
        for side in range(2):
            hands.append(
                HandPose(
                    np.where(tracked[:, side, None, None], joints[:, side], np.nan),
                    confidence[:, side],
                    seen[:, side],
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
            camera_stage=camera_extras,
            camera_coverage=float(camera_valid.mean()),
            world_scale=world_scale,
            hand_detected=detected,
            hand_filled_share=[float(filled[:, side].mean()) for side in range(2)],
            hand_optimised_share=[float(optimised[:, side].mean()) for side in range(2)],
            filled=self.filled,
            filled_confidence=self.filled_confidence,
            mano_space="world",
            timings=timings,
        )
        pose = ClipPose(clip.clip_id, fps, n, camera, hands[0], hands[1], intrinsics=intrinsics, extras=extras)
        validate(pose)
        return pose


def recipe(filled: str, filled_confidence: float) -> str:
    """The version tag of a result: the job recipe plus the read-time setting."""
    if filled == "drop":
        return JOB_RECIPE + "-nofill"
    return JOB_RECIPE + "-fill" + repr(float(filled_confidence)).replace(".", "p")
