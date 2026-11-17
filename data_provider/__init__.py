"""The datasets, by name: the `--dataset` flag of run.py and exp/evaluate.py.

`manifest.yaml` holds each dataset's default local root and its named clip sets.
"""

from pathlib import Path

import yaml

from data_provider.base import Clip, Dataset, GroundTruth
from data_provider.egodex import EgoDex
from data_provider.egoverse import EgoVerseAria

DATASETS: dict[str, type[Dataset]] = {cls.name: cls for cls in (EgoDex, EgoVerseAria)}
MANIFEST = Path(__file__).resolve().parent / "manifest.yaml"


def open_dataset(name: str, data_root: str | Path = "data") -> Dataset:
    """Input: a dataset name and the folder all datasets are downloaded under. Output: the dataset on its root."""
    if name not in DATASETS:
        raise KeyError(f"no dataset {name!r}; known: {sorted(DATASETS)}")
    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    return DATASETS[name](Path(data_root) / manifest["datasets"][name]["root"])


def select_clips(dataset: Dataset, clips: str) -> list[str]:
    """Turn the `--clips` flag into clip ids: a clip set of manifest.yaml, "all" (every clip found under the
    dataset's root), or a comma-separated list of clip ids."""
    sets = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))["datasets"][dataset.name]["clip_sets"]
    if clips == "all":
        return dataset.clip_ids()
    if clips in sets:
        if not sets[clips]:
            raise ValueError(f"clip set {clips!r} of {dataset.name} is still empty in {MANIFEST}")
        return list(sets[clips])
    return [c.strip() for c in clips.split(",") if c.strip()]


__all__ = ["DATASETS", "Clip", "Dataset", "GroundTruth", "open_dataset", "select_clips"]
