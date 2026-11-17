"""The canonical pose format: the one thing every backend writes and every metric reads.

Per frame of a clip:

- a camera pose, camera-to-world, 4x4 (OpenCV camera axes: x right, y down, z forward)
- left and right hands as 21 3D joints in the world frame, metres, in MANO-21 order
- a per-hand confidence in [0, 1]

A hand that is not tracked on a frame has NaN joints and confidence 0. Camera poses are never NaN. The world frame is
the backend's own reconstruction frame; the metrics align it to the ground truth where they need to.

MANO parameters, intrinsics and other backend outputs are optional (`HandPose.mano`, `ClipPose.intrinsics`,
`ClipPose.extras`). `save` / `load` store a ClipPose as one .npz file.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "khora_pose_v1"
N_HAND_JOINTS = 21

# Joint order: MANO / OpenPose-hand convention. Wrist first, then each finger from the palm out.
HAND_JOINT_LAYOUT = "mano_21"
HAND_JOINT_NAMES: list[str] = ["wrist"] + [
    f"{finger}_{part}"
    for finger, parts in [
        ("thumb", ["cmc", "mcp", "ip", "tip"]),
        ("index", ["mcp", "pip", "dip", "tip"]),
        ("middle", ["mcp", "pip", "dip", "tip"]),
        ("ring", ["mcp", "pip", "dip", "tip"]),
        ("pinky", ["mcp", "pip", "dip", "tip"]),
    ]
    for part in parts
]
assert len(HAND_JOINT_NAMES) == N_HAND_JOINTS


@dataclass
class HandPose:
    """One hand over a clip, in the world frame."""

    joints_world: np.ndarray  # (T, 21, 3) metres
    confidence: np.ndarray  # (T,) in [0, 1]; per-joint (T, 21) is allowed
    visible: np.ndarray | None = None  # (T,) bool, if the backend reports visibility separately
    mano: dict[str, np.ndarray] | None = None  # optional, e.g. {"betas": (T, 10), "pose6d": (T, 90)}


@dataclass
class ClipPose:
    """Canonical pose output for one clip."""

    clip_id: str
    fps: float
    n_frames: int
    camera_to_world: np.ndarray  # (T, 4, 4)
    left: HandPose
    right: HandPose
    intrinsics: dict[str, Any] | None = None  # {model, fx, fy, cx, cy, width, height, distortion}, if known
    extras: dict[str, Any] = field(default_factory=dict)  # backend outputs: numbers, strings, lists, arrays


def validate(pose: ClipPose) -> None:
    """Check shapes and value ranges of a ClipPose; raises ValueError on the first problem."""
    t = pose.n_frames
    if t <= 0 or pose.fps <= 0:
        raise ValueError(f"n_frames and fps must be positive: n_frames={t} fps={pose.fps}")
    cam = np.asarray(pose.camera_to_world)
    if cam.shape != (t, 4, 4):
        raise ValueError(f"camera_to_world must be ({t}, 4, 4), got {cam.shape}")
    if not np.isfinite(cam).all():
        raise ValueError("camera_to_world contains NaN or inf")
    if not np.allclose(cam[:, 3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError("camera_to_world bottom row must be [0, 0, 0, 1]")

    for side in ("left", "right"):
        hand: HandPose = getattr(pose, side)
        joints = np.asarray(hand.joints_world)
        conf = np.asarray(hand.confidence)
        if joints.shape != (t, N_HAND_JOINTS, 3):
            raise ValueError(f"{side}.joints_world must be ({t}, {N_HAND_JOINTS}, 3), got {joints.shape}")
        if conf.shape not in {(t,), (t, N_HAND_JOINTS)}:
            raise ValueError(f"{side}.confidence must be ({t},) or ({t}, {N_HAND_JOINTS}), got {conf.shape}")
        if not np.isfinite(conf).all() or conf.min() < 0.0 or conf.max() > 1.0:
            raise ValueError(f"{side}.confidence must be finite and within [0, 1]")
        if np.isinf(joints).any():
            raise ValueError(f"{side}.joints_world contains inf")
        nan_frames = np.isnan(joints).any(axis=(1, 2))
        frame_conf = conf if conf.ndim == 1 else conf.max(axis=1)
        if (frame_conf[nan_frames] > 0).any():
            raise ValueError(f"{side}: frames with NaN joints must have confidence 0")
        if hand.visible is not None and np.asarray(hand.visible).shape != (t,):
            raise ValueError(f"{side}.visible must be ({t},), got {np.asarray(hand.visible).shape}")


def save(pose: ClipPose, path: str | Path) -> Path:
    """Write a validated ClipPose to one .npz file and return its path.

    Arrays are stored as arrays (`left.joints_world`, `extras.<name>`, `left.mano.<name>`); everything else in
    `extras` and the intrinsics go into two JSON strings. No pickle is used.
    """
    validate(pose)
    arrays: dict[str, Any] = {
        "format": FORMAT,
        "hand_joint_layout": HAND_JOINT_LAYOUT,
        "clip_id": pose.clip_id,
        "fps": float(pose.fps),
        "n_frames": int(pose.n_frames),
        "camera_to_world": np.asarray(pose.camera_to_world, dtype=np.float64),
        "intrinsics_json": json.dumps(pose.intrinsics),
    }
    for side in ("left", "right"):
        hand: HandPose = getattr(pose, side)
        arrays[f"{side}.joints_world"] = np.asarray(hand.joints_world, dtype=np.float32)
        arrays[f"{side}.confidence"] = np.asarray(hand.confidence, dtype=np.float32)
        if hand.visible is not None:
            arrays[f"{side}.visible"] = np.asarray(hand.visible, dtype=bool)
        for name, value in (hand.mano or {}).items():
            arrays[f"{side}.mano.{name}"] = np.asarray(value)
    plain = {}
    for name, value in pose.extras.items():
        if isinstance(value, np.ndarray):
            arrays[f"extras.{name}"] = value
        else:
            plain[name] = value
    arrays["extras_json"] = json.dumps(plain)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return out


def load(path: str | Path) -> ClipPose:
    """Read a ClipPose written by `save`; raises ValueError if the file is in another format."""
    with np.load(path, allow_pickle=False) as d:
        if "format" not in d or str(d["format"]) != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} file")
        hands = {}
        for side in ("left", "right"):
            mano = {k.split(".", 2)[2]: d[k] for k in d.files if k.startswith(f"{side}.mano.")}
            hands[side] = HandPose(
                joints_world=d[f"{side}.joints_world"].astype(np.float64),
                confidence=d[f"{side}.confidence"].astype(np.float64),
                visible=d[f"{side}.visible"] if f"{side}.visible" in d else None,
                mano=mano or None,
            )
        extras: dict[str, Any] = json.loads(str(d["extras_json"]))
        extras.update({k.split(".", 1)[1]: d[k] for k in d.files if k.startswith("extras.")})
        return ClipPose(
            clip_id=str(d["clip_id"]),
            fps=float(d["fps"]),
            n_frames=int(d["n_frames"]),
            camera_to_world=d["camera_to_world"],
            left=hands["left"],
            right=hands["right"],
            intrinsics=json.loads(str(d["intrinsics_json"])),
            extras=extras,
        )
