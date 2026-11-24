import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backends import BACKENDS, STUDY
from backends.base import JobBackend, stage_video
from backends.mint import JOB_RECIPE, MintBackend, recipe
from data_provider.base import Clip
from pose_format import ClipPose, save, validate
from tests.conftest import N_FRAMES, ToyDataset, toy_pose

# A job that needs no GPU: it writes a canonical pose file as its export.
FAKE_JOB = """
import argparse, json, sys
from pathlib import Path
from typing import Any
sys.path.insert(0, {repo!r})
from pose_format import save
from tests.conftest import toy_pose
p = argparse.ArgumentParser()
p.add_argument("--video"); p.add_argument("--out"); p.add_argument("--fail", action="store_true")
a = p.parse_args()
assert Path(a.video).is_file() and Path(a.video).with_suffix(".json").is_file()
if a.fail:
    print("the model exploded"); sys.exit(3)
save(toy_pose(), Path(a.out) / "pose_export.npz")
"""


class FakeJobBackend(JobBackend):
    name = "fake"
    version = "v0"
    default_cmd = "unused"

    def read_export(self, export: Path, clip: Clip) -> ClipPose:
        from pose_format import load

        return load(export)


@pytest.fixture
def fake_cmd(tmp_path: Path) -> str:
    script = tmp_path / "fake_job.py"
    script.write_text(FAKE_JOB.format(repo=str(Path(__file__).resolve().parents[1])))
    return f"{sys.executable} {script}"


def test_every_registered_backend_is_part_of_the_study() -> None:
    assert set(BACKENDS) <= set(STUDY)
    assert all(name == cls.name for name, cls in BACKENDS.items())


def test_job_backend_stages_runs_and_reads(dataset: ToyDataset, fake_cmd: str, tmp_path: Path) -> None:
    backend = FakeJobBackend(fake_cmd)
    clip = dataset.load_clip("toy-000")
    pose = backend.run(clip, dataset, tmp_path / "job")
    validate(pose)
    work = tmp_path / "job" / "fake-v0"
    assert json.loads((work / "input.json").read_text()) == {
        "n_frames": N_FRAMES,
        "fps": 30.0,
        "width": 64,
        "height": 48,
    }
    assert "--video" in (work / "job.log").read_text()
    # A finished job is reused: the command is not run again.
    FakeJobBackend("no-such-command").run(clip, dataset, tmp_path / "job")


def test_job_failure_reports_the_log(dataset: ToyDataset, fake_cmd: str, tmp_path: Path) -> None:
    class Failing(FakeJobBackend):
        def job_args(self, clip: Clip, work: Path) -> list[str]:
            return ["--fail"]

    with pytest.raises(RuntimeError, match="(?s)exit 3.*the model exploded"):
        Failing(fake_cmd).run(dataset.load_clip("toy-000"), dataset, tmp_path / "job")


def test_missing_job_command_points_to_the_env_setup(dataset: ToyDataset, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="backends/envs/README.md"):
        FakeJobBackend("no-such-command").run(dataset.load_clip("toy-000"), dataset, tmp_path / "job")
    assert not (tmp_path / "job").exists()


def test_plan_prints_the_job_command(tmp_path: Path) -> None:
    plan = MintBackend("srun launcher.sh").plan(tmp_path)
    assert "518x378" in plan
    assert f"$ srun launcher.sh --video {tmp_path}/mint-{JOB_RECIPE}/input.mp4 --out" in plan


def test_stage_video_rejects_odd_sizes_and_a_changed_size(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    with pytest.raises(ValueError, match="even"):
        stage_video(dataset, clip, tmp_path / "a.mp4", (33, 24))
    stage_video(dataset, clip, tmp_path / "a.mp4")
    with pytest.raises(ValueError, match="another size"):
        stage_video(dataset, clip, tmp_path / "a.mp4", (32, 24))


def test_mint_version_tags() -> None:
    assert MintBackend().version == "v1-1bd21e4-w32-smooth-p0p6-r378x518"
    assert recipe(0.5, False) == "v1-1bd21e4-w32-smooth-p0p5-r378x518"
    assert MintBackend().recipe == JOB_RECIPE == "v1-1bd21e4-w32-smooth-r378x518"
    assert recipe(0.2, True) == "v1-1bd21e4-w32-smooth-p0p2-kz-r378x518"
    with pytest.raises(ValueError, match="presence threshold"):
        MintBackend(presence_threshold=1.5)


def mint_export(path: Path, n: int = N_FRAMES, **changes: Any) -> Path:
    """A MINT export of the toy clip: staged at 32x24 from 64x48, the left hand's presence rising 0 -> 1."""
    pose = toy_pose(n)
    k = np.tile(np.array([[25.0, 0, 16.0], [0, 25.0, 12.0], [0, 0, 1.0]]), (n, 1, 1))
    fields: dict[str, Any] = dict(
        format="khora_mint_v1",
        source_info=json.dumps(dict(n_frames=n, fps=30.0, width=32, height=24, original_width=64, original_height=48)),
        camera_to_world=pose.camera_to_world,
        joints_world=np.stack([pose.left.joints_world, pose.right.joints_world], axis=1),
        confidence=np.stack([np.linspace(0.0, 1.0, n), np.ones(n)], axis=1),
        hand_camera=np.zeros((n, 218)),
        intrinsics_per_frame=k,
        timings=json.dumps({"total_s": 1.0}),
    )
    fields.update(changes)
    np.savez(path, **fields)
    return path


def test_mint_export_becomes_a_canonical_pose(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    pose = MintBackend(presence_threshold=0.5).read_export(mint_export(tmp_path / "e.npz"), clip)
    presence = np.linspace(0.0, 1.0, N_FRAMES)
    np.testing.assert_array_equal(pose.left.visible, presence >= 0.5)
    assert np.isnan(pose.left.joints_world[presence < 0.5]).all()
    assert (pose.left.confidence[presence < 0.5] == 0).all()
    assert np.isfinite(pose.right.joints_world).all()
    # The calibration comes back in the clip's own pixels, not the staged copy's.
    assert pose.intrinsics is not None
    assert (pose.intrinsics["fx"], pose.intrinsics["cx"], pose.intrinsics["width"]) == (50.0, 32.0, 64)
    assert pose.extras["backend"] == {"name": "mint", "version": recipe(0.5, False)}
    save(pose, tmp_path / "pose.npz")


def test_mint_presence_threshold_changes_what_is_kept(dataset: ToyDataset, tmp_path: Path) -> None:
    clip, export = dataset.load_clip("toy-000"), mint_export(tmp_path / "e.npz")
    kept = [
        int(np.isfinite(MintBackend(presence_threshold=t).read_export(export, clip).left.joints_world[:, 0, 0]).sum())
        for t in (0.2, 0.6, 1.0)
    ]
    assert kept[0] > kept[1] > kept[2] == 1


def test_mint_focal_correction_moves_hands_along_the_camera_axis(dataset: ToyDataset, tmp_path: Path) -> None:
    clip = dataset.load_clip("toy-000")
    # MINT predicted half the true focal length (12.5 px staged = 25 px native, against 50).
    k = np.tile(np.array([[12.5, 0, 16.0], [0, 12.5, 12.0], [0, 0, 1.0]]), (N_FRAMES, 1, 1))
    export = mint_export(tmp_path / "e.npz", intrinsics_per_frame=k)
    plain = MintBackend(presence_threshold=0.0).read_export(export, clip)
    fixed = MintBackend(presence_threshold=0.0, focal_correction=True).read_export(export, clip)
    shift = fixed.right.joints_world - plain.right.joints_world
    wrist_depth = plain.right.joints_world[:, 0, 2] - plain.camera_to_world[:, 2, 3]
    np.testing.assert_allclose(shift[..., 2], np.repeat(wrist_depth[:, None], 21, axis=1), atol=1e-9)
    np.testing.assert_allclose(shift[..., :2], 0.0, atol=1e-9)
    assert fixed.intrinsics is not None and fixed.intrinsics["fx"] == 50.0
    assert fixed.extras["camera_intrinsics_estimated"] is False


def test_mint_rejects_malformed_exports(dataset: ToyDataset, tmp_path: Path) -> None:
    clip, backend = dataset.load_clip("toy-000"), MintBackend()
    cases: dict[str, dict[str, Any]] = {
        "Unsupported": dict(format="other"),
        "frame count": dict(source_info=json.dumps(dict(n_frames=500, fps=30.0, width=32, height=24))),
        "FPS": dict(source_info=json.dumps(dict(n_frames=N_FRAMES, fps=25.0, width=32, height=24))),
        "hand arrays": dict(hand_camera=np.zeros((N_FRAMES, 100))),
        "confidence": dict(confidence=np.full((N_FRAMES, 2), 1.5)),
        "intrinsics": dict(intrinsics_per_frame=np.zeros((N_FRAMES, 3, 3))),
    }
    for message, change in cases.items():
        with pytest.raises(ValueError, match=message):
            backend.read_export(mint_export(tmp_path / "bad.npz", **change), clip)
