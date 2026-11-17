"""Checks against real data, skipped by default: `pytest -m integration` from the repo root.

They need the smoke clips under data/ (data_provider/README.md) and, for the MINT check, its predictions under
out/mint/ (`bash scripts/egodex/mint.sh`).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from data_provider import open_dataset, select_clips
from pose_format import load
from utils.metrics import score_clip

pytestmark = pytest.mark.integration
EXPECTED = json.loads((Path(__file__).parent / "expected/mint_p0p6_egodex_smoke.json").read_text())


@pytest.mark.parametrize("name", ["egodex", "egoverse_aria"])
def test_smoke_clips_load_with_ground_truth_and_frames(name: str) -> None:
    dataset = open_dataset(name)
    for clip_id in select_clips(dataset, "smoke"):
        clip = dataset.load_clip(clip_id)
        gt = dataset.load_ground_truth(clip_id)
        hands = [h for h in (gt.left, gt.right) if h is not None]
        assert hands and all(h.shape == (clip.n_frames, 21, 3) for h in hands)
        assert gt.camera_to_world is not None and gt.camera_to_world.shape == (clip.n_frames, 4, 4)
        frame = next(iter(dataset.iter_frames(clip)))
        assert frame.shape == (clip.height, clip.width, 3) and frame.dtype == np.uint8


@pytest.mark.parametrize("clip_id", sorted(EXPECTED["per_clip"]))
def test_mint_reproduces_our_numbers(clip_id: str) -> None:
    """Our run of MINT (presence threshold 0.6) on the EgoDex smoke clips; a fresh run should land within 5 %."""
    pose_file = Path("out/mint/egodex") / f"{clip_id}.npz"
    if not pose_file.is_file():
        pytest.skip(f"no prediction at {pose_file}; run bash scripts/egodex/mint.sh")
    metrics = score_clip(load(pose_file), open_dataset("egodex").load_ground_truth(clip_id))
    for name, expected in EXPECTED["per_clip"][clip_id].items():
        assert metrics[name] == pytest.approx(expected, rel=0.05), name
