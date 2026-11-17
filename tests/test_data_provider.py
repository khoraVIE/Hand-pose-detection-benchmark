import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
import zarr

from data_provider import DATASETS, MANIFEST, open_dataset, select_clips
from data_provider.egodex import VIDEO_KEY, EgoDex
from data_provider.egoverse import EgoVerseAria, head_pose_to_c2w
from utils.joints import EGODEX_25

N_EPISODES, EPISODE_FRAMES = 12, 3


def pose_at(x: float) -> list[list[float]]:
    matrix = np.eye(4)
    matrix[0, 3] = x
    return matrix.tolist()


@pytest.fixture
def egodex_root(tmp_path: Path) -> Path:
    """One task with 12 episodes of 3 frames, in the LeRobot v3.0 layout. A pose's x says where it came from:
    camera x = episode_index, joint x = episode_index + (joint number + 1) / 100."""
    task = tmp_path / "test" / "pour"
    (task / "meta/episodes/chunk-000").mkdir(parents=True)
    (task / "data/chunk-000").mkdir(parents=True)
    info = {
        "total_episodes": N_EPISODES,
        "fps": 30,
        "features": {VIDEO_KEY: {"shape": [1080, 1920, 3]}},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    (task / "meta/info.json").write_text(json.dumps(info))
    episodes = [
        {
            "episode_index": e,
            "length": EPISODE_FRAMES,
            "tasks": ["pour water"],
            "data/chunk_index": 0,
            "data/file_index": 0,
            f"videos/{VIDEO_KEY}/chunk_index": 0,
            f"videos/{VIDEO_KEY}/file_index": 0,
            f"videos/{VIDEO_KEY}/from_timestamp": e * 0.1,
            f"videos/{VIDEO_KEY}/to_timestamp": (e + 1) * 0.1,
        }
        for e in range(N_EPISODES)
    ]
    pq.write_table(pa.Table.from_pylist(episodes), task / "meta/episodes/chunk-000/file-000.parquet")
    frames = []
    for e in range(N_EPISODES):
        for _ in range(EPISODE_FRAMES):
            row = {
                "episode_index": e,
                "camera_intrinsics": [[700.0, 0, 960.0], [0, 710.0, 540.0], [0, 0, 1.0]],
                "observation.state.camera": pose_at(e),
            }
            for side in ("left", "right"):
                for j, joint in enumerate(EGODEX_25):
                    row[f"observation.state.{side}{joint}"] = pose_at(e + (j + 1) / 100)
            frames.append(row)
    pq.write_table(pa.Table.from_pylist(frames), task / "data/chunk-000/file-000.parquet")
    return tmp_path


def test_manifest_names_registered_datasets_with_a_smoke_set() -> None:
    manifest = yaml.safe_load(MANIFEST.read_text())["datasets"]
    assert set(manifest) == set(DATASETS)
    for name, entry in manifest.items():
        assert len(entry["clip_sets"]["smoke"]) == 2, name
        assert "leaderboard" in entry["clip_sets"], name


def test_select_clips(egodex_root: Path) -> None:
    dataset = EgoDex(egodex_root)
    assert select_clips(dataset, "smoke")[0] == "egodex-test-pour-ep000"
    assert len(select_clips(dataset, "all")) == N_EPISODES
    assert select_clips(dataset, "egodex-test-pour-ep003, egodex-test-pour-ep004") == [
        "egodex-test-pour-ep003",
        "egodex-test-pour-ep004",
    ]


def test_open_dataset_joins_the_data_root_and_rejects_unknown_names(tmp_path: Path) -> None:
    assert open_dataset("egodex", tmp_path).root == tmp_path / "egodex_lerobot"
    with pytest.raises(KeyError, match="known"):
        open_dataset("nope", tmp_path)


def test_egodex_clip(egodex_root: Path) -> None:
    dataset = EgoDex(egodex_root)
    assert dataset.clip_ids()[:3] == ["egodex-test-pour-ep000", "egodex-test-pour-ep001", "egodex-test-pour-ep002"]
    clip = dataset.load_clip("egodex-test-pour-ep002")
    # Apple's file number 2 is LeRobot episode 4: the port sorted "0", "1", "10", "11", "2" as strings.
    assert clip.metadata["episode_index"] == 4
    assert (clip.start_s, clip.end_s) == (pytest.approx(0.4), pytest.approx(0.5))
    assert (clip.n_frames, clip.fps, clip.width, clip.height) == (EPISODE_FRAMES, 30.0, 1920, 1080)
    assert clip.intrinsics is not None and (clip.intrinsics["fx"], clip.intrinsics["cy"]) == (700.0, 540.0)
    assert clip.video.endswith(f"videos/{VIDEO_KEY}/chunk-000/file-000.mp4")


def test_egodex_ground_truth_is_the_right_episode_in_mano_order(egodex_root: Path) -> None:
    gt = EgoDex(egodex_root).load_ground_truth("egodex-test-pour-ep002")
    assert gt.camera_to_world is not None and gt.left is not None and gt.right is not None
    assert gt.camera_to_world.shape == (EPISODE_FRAMES, 4, 4)
    assert gt.left.shape == gt.right.shape == (EPISODE_FRAMES, 21, 3)
    assert (gt.camera_to_world[:, 0, 3] == 4).all()
    np.testing.assert_allclose(gt.left[0, 0, 0], 4 + (EGODEX_25.index("Hand") + 1) / 100)
    np.testing.assert_allclose(gt.left[0, 8, 0], 4 + (EGODEX_25.index("IndexFingerTip") + 1) / 100)


def test_egodex_rejects_bad_ids(egodex_root: Path) -> None:
    dataset = EgoDex(egodex_root)
    with pytest.raises(ValueError, match="not an EgoDex clip id"):
        dataset.load_clip("egoverse-aria-1")
    with pytest.raises(ValueError, match="only 12 episodes"):
        dataset.load_clip("egodex-test-pour-ep012")
    with pytest.raises(FileNotFoundError, match="data_provider/README.md"):
        dataset.load_clip("egodex-test-missing_task-ep000")


def test_egoverse_aria_clip_and_ground_truth(tmp_path: Path) -> None:
    n = 4
    episode = zarr.open_group(str(tmp_path / "processed_v3/aria/2026-01-01-00-00-00-000000.zarr"), mode="w")
    episode.attrs.update(
        fps=30,
        total_frames=n,
        intrinsics={"front_1": [[300.0, 0, 320.0, 0], [0, 301.0, 240.0, 0], [0, 0, 1.0, 0]]},
        features={"images.front_1": {"shape": [480, 640, 3]}},
        task="fold towel",
    )
    # Arrays are padded past total_frames; row 1 of the left hand is the missing-value sentinel.
    left = np.random.default_rng(0).normal(size=(n + 2, 63))
    left[1] = 1e9
    episode.create_array("left.obs_aria_keypoints", data=left)
    head = np.tile([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0], (n + 2, 1))
    head[2] = 0.0
    episode.create_array("obs_head_pose", data=head)

    dataset = EgoVerseAria(tmp_path)
    clip_id = "egoverse-aria-2026-01-01-00-00-00-000000"
    assert dataset.clip_ids() == [clip_id]
    clip = dataset.load_clip(clip_id)
    assert (clip.n_frames, clip.width, clip.height) == (n, 640, 480)
    assert clip.intrinsics is not None and clip.intrinsics["fy"] == 301.0
    assert clip.video.endswith(".zarr/images.front_1")

    gt = dataset.load_ground_truth(clip_id)
    assert gt.right is None and gt.left is not None and gt.camera_to_world is not None
    assert gt.left.shape == (n, 21, 3)
    assert np.isnan(gt.left[1]).all()
    assert np.isnan(gt.left[0, 1]).all() and np.isfinite(gt.left[0, 0]).all()  # no thumb base in Aria
    np.testing.assert_allclose(gt.camera_to_world[0], [[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
    assert np.isnan(gt.camera_to_world[2, :3]).all()
    with pytest.raises(FileNotFoundError, match="data_provider/README.md"):
        dataset.load_clip("egoverse-aria-nope")


def test_head_pose_quaternion_is_w_first() -> None:
    half = np.sqrt(0.5)
    c2w = head_pose_to_c2w(np.array([[0.0, 0.0, 0.0, half, 0.0, 0.0, half]]))  # 90 degrees about z
    np.testing.assert_allclose(c2w[0, :3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
