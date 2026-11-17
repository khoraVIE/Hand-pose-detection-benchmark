"""The dataset interface: what a clip is, what its ground truth is, and how a backend gets its frames.

A dataset turns its own storage layout into three things the rest of the repo understands:

- `Clip`: where the video is and what is known about the camera
- `GroundTruth`: the device's camera poses and hand joints, already in the canonical conventions
  (camera-to-world with OpenCV axes, hands as MANO-21 world joints in metres, NaN where missing)
- frames: `iter_frames(clip)` yields RGB images, so a backend never has to read the dataset's own format

To add a dataset, subclass `Dataset` in a new file, register it in `data_provider/__init__.py` and give it a section
in `manifest.yaml` (see `data_provider/README.md`).
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import av
import numpy as np


@dataclass
class Clip:
    """One video with what is known about its camera."""

    clip_id: str  # file-name safe, unique across datasets, e.g. "egodex-test-pour-ep000"
    dataset: str
    video: str  # path of the container (or frame store) that holds the clip
    fps: float
    n_frames: int
    width: int
    height: int
    intrinsics: dict[str, Any] | None  # {model, fx, fy, cx, cy, width, height, distortion} or None if unknown
    start_s: float = 0.0  # the clip's time range inside `video` (several clips may share one file)
    end_s: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GroundTruth:
    """Device tracking for one clip, in the canonical conventions. Any part a dataset lacks is None."""

    fps: float
    camera_to_world: np.ndarray | None  # (T, 4, 4)
    left: np.ndarray | None  # (T, 21, 3) MANO-21 world joints, NaN where the hand or a joint is missing
    right: np.ndarray | None


class Dataset(ABC):
    """One source of clips with ground truth."""

    name: ClassVar[str]

    def __init__(self, root: str | Path) -> None:
        """Input: the local folder the dataset was downloaded to."""
        self.root = Path(root)

    @abstractmethod
    def clip_ids(self) -> list[str]:
        """Every clip found under the root, sorted."""

    @abstractmethod
    def load_clip(self, clip_id: str) -> Clip:
        """The clip record; reads metadata only, decodes no video."""

    @abstractmethod
    def load_ground_truth(self, clip_id: str) -> GroundTruth:
        """The device's labels for the clip."""

    def iter_frames(self, clip: Clip) -> Iterator[np.ndarray]:
        """Yield the clip's frames in order as (H, W, 3) uint8 RGB.

        This default decodes the time range `start_s .. end_s` of a video container; a dataset that stores frames
        another way overrides it.
        """
        with av.open(clip.video, mode="r") as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            if stream.time_base is None:
                raise ValueError(f"{clip.clip_id}: video stream has no time base")
            if clip.start_s > 0:
                # Seek to the keyframe at or before the start; frames before it are decoded and dropped.
                container.seek(int(clip.start_s / stream.time_base), stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                t = float(frame.pts * stream.time_base) if frame.pts is not None else float(frame.time or 0.0)
                if t < clip.start_s - 1e-6:
                    continue
                if clip.end_s is not None and t >= clip.end_s - 1e-6:
                    break
                yield frame.to_ndarray(format="rgb24")
