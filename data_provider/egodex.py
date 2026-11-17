"""EgoDex (Apple, github.com/apple-aiml-research/ml-egodex), read from its LeRobot v3.0 port.

Local layout under the root (download steps in data_provider/README.md):

    test/<task>/meta/info.json                                         task-level info (fps, episode count)
    test/<task>/meta/episodes/chunk-000/file-000.parquet               one row per episode
    test/<task>/data/chunk-000/file-000.parquet                        one row per frame, all episodes of the task
    test/<task>/videos/observation.images.camera/chunk-000/file-000.mp4   all episodes back to back

One episode is one clip: clip id `egodex-test-<task>-ep<NNN>`, where NNN is Apple's file number N (Apple's test.zip
holds <N>.mp4 + <N>.hdf5). The port ordered episodes by sorting file names as STRINGS ("0", "1", "10", ..., "2"), so
LeRobot's episode_index is the position of str(N) in that sorted list, e.g. add_remove_lid N=17 -> episode_index 9.
The port's poses were checked bit-identical against Apple's files.

Only the test split is supported: some train folders were split into "-part*" folders by the port, which breaks the
numbering rule above.

Ground truth is ARKit tracking on Apple Vision Pro: a camera pose and 25 joints per hand on every frame, in metres,
in a world frame fixed during the episode. It is device tracking, not motion capture.
"""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data_provider.base import Clip, Dataset, GroundTruth
from utils.joints import EGODEX_25, egodex_to_mano21

SPLIT = "test"
VIDEO_KEY = "observation.images.camera"
CLIP_ID = re.compile(rf"egodex-{SPLIT}-(?P<task>.+)-ep(?P<n>\d+)")


class EgoDex(Dataset):
    """EgoDex test episodes: 1080p video, camera and both hands from ARKit, camera intrinsics."""

    name = "egodex"

    def clip_ids(self) -> list[str]:
        ids = []
        for info_path in sorted(self.root.glob(f"{SPLIT}/*/meta/info.json")):
            task = info_path.parent.parent.name
            n_episodes = json.loads(info_path.read_text(encoding="utf-8"))["total_episodes"]
            ids += [f"egodex-{SPLIT}-{task}-ep{n:03d}" for n in range(n_episodes)]
        return ids

    def load_clip(self, clip_id: str) -> Clip:
        task_dir, info, episode = self.open_episode(clip_id)
        height, width, _ = info["features"][VIDEO_KEY]["shape"]
        video_file = task_dir / info["video_path"].format(
            video_key=VIDEO_KEY,
            chunk_index=episode[f"videos/{VIDEO_KEY}/chunk_index"],
            file_index=episode[f"videos/{VIDEO_KEY}/file_index"],
        )
        # Intrinsics are stored on every frame (constant); read the episode's first frame.
        frames = pq.read_table(self.data_file(task_dir, info, episode), columns=["episode_index", "camera_intrinsics"])
        first = frames.filter(pc.equal(frames["episode_index"], episode["episode_index"]))["camera_intrinsics"][0]
        k = np.asarray(first.as_py())  # 3x3 K
        return Clip(
            clip_id=clip_id,
            dataset=self.name,
            video=video_file.as_posix(),
            fps=float(info["fps"]),
            n_frames=int(episode["length"]),
            width=width,
            height=height,
            intrinsics={
                "model": "pinhole",
                "fx": float(k[0, 0]),
                "fy": float(k[1, 1]),
                "cx": float(k[0, 2]),
                "cy": float(k[1, 2]),
                "width": width,
                "height": height,
                "distortion": None,
            },
            start_s=float(episode[f"videos/{VIDEO_KEY}/from_timestamp"]),
            end_s=float(episode[f"videos/{VIDEO_KEY}/to_timestamp"]),
            metadata={"task_description": episode["tasks"][0], "episode_index": episode["episode_index"]},
        )

    def load_ground_truth(self, clip_id: str) -> GroundTruth:
        task_dir, info, episode = self.open_episode(clip_id)
        columns = ["observation.state.camera"] + [
            f"observation.state.{side}{joint}" for side in ("left", "right") for joint in EGODEX_25
        ]
        table = pq.read_table(self.data_file(task_dir, info, episode), columns=["episode_index"] + columns)
        table = table.filter(pc.equal(table["episode_index"], episode["episode_index"]))
        n_frames = table.num_rows
        # Each column stores one 4x4 pose per frame as nested lists; a joint's position is its translation.
        poses = {
            column: table[column]
            .combine_chunks()
            .flatten()
            .flatten()
            .to_numpy()
            .astype(np.float64)
            .reshape(n_frames, 4, 4)
            for column in columns
        }
        hands = {
            side: np.stack([poses[f"observation.state.{side}{joint}"][:, :3, 3] for joint in EGODEX_25], axis=1)
            for side in ("left", "right")
        }
        return GroundTruth(
            fps=float(info["fps"]),
            camera_to_world=poses["observation.state.camera"],
            left=egodex_to_mano21(hands["left"]),
            right=egodex_to_mano21(hands["right"]),
        )

    def open_episode(self, clip_id: str) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        """Find one episode: its task folder, the task's info.json and the episode's metadata row."""
        match = CLIP_ID.fullmatch(clip_id)
        if match is None:
            raise ValueError(f"not an EgoDex clip id (expected egodex-{SPLIT}-<task>-ep<NNN>): {clip_id!r}")
        task_dir = self.root / SPLIT / match["task"]
        if not (task_dir / "meta/info.json").is_file():
            raise FileNotFoundError(f"EgoDex task not found: {task_dir} (see data_provider/README.md)")
        info = json.loads((task_dir / "meta/info.json").read_text(encoding="utf-8"))
        n, n_episodes = int(match["n"]), info["total_episodes"]
        if n >= n_episodes:
            raise ValueError(f"{clip_id}: task has only {n_episodes} episodes (0..{n_episodes - 1})")
        episode_index = sorted(str(i) for i in range(n_episodes)).index(str(n))  # string-sort rule, see module doc
        episodes = pq.read_table(sorted(task_dir.glob("meta/episodes/*/*.parquet")))
        row = episodes.filter(pc.equal(episodes["episode_index"], episode_index)).to_pylist()[0]
        return task_dir, info, row

    def data_file(self, task_dir: Path, info: dict[str, Any], episode: dict[str, Any]) -> Path:
        return task_dir / info["data_path"].format(
            chunk_index=episode["data/chunk_index"], file_index=episode["data/file_index"]
        )
