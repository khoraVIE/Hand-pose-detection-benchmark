"""MINT end to end on a real clip: `pytest -m gpu` from the repo root, on a GPU machine.

Needs the MINT env and models (backends/envs/README.md) and the EgoDex smoke clips under data/.
"""

from pathlib import Path

import numpy as np
import pytest

import run
from backends.base import FRAME_COUNT_TOLERANCE_MIN, FRAME_COUNT_TOLERANCE_RATIO
from data_provider import open_dataset, select_clips
from pose_format import load, validate

pytestmark = pytest.mark.gpu


def test_mint_runs_on_a_smoke_clip(tmp_path: Path) -> None:
    dataset = open_dataset("egodex")
    clip_id = select_clips(dataset, "smoke")[0]
    args = ["--backend", "mint", "--dataset", "egodex", "--clips", clip_id, "--out", str(tmp_path)]
    assert run.main(args) == 0
    result = tmp_path / "mint/egodex" / f"{clip_id}.npz"
    pose = load(result)
    validate(pose)
    expected = dataset.load_clip(clip_id).n_frames
    assert abs(pose.n_frames - expected) <= max(FRAME_COUNT_TOLERANCE_MIN, FRAME_COUNT_TOLERANCE_RATIO * expected)
    assert np.isfinite(pose.left.joints_world).any() or np.isfinite(pose.right.joints_world).any()
    assert result.with_suffix(".json").is_file()
    # A second call finds the prediction and runs nothing.
    written = result.stat().st_mtime_ns
    assert run.main(args) == 0
    assert result.stat().st_mtime_ns == written
