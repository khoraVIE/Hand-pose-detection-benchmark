"""Draw the leaderboard figures of the README from the stored results: results/figures/leaderboard_<dataset>.png.

    python -m exp.figures

One figure per dataset, one panel per leaderboard metric: a bar per method with its mean over the leaderboard
clips and a dot per clip behind it, so the spread is visible next to the number. Methods keep a fixed colour
(the order of backends.STUDY), whatever subset has results. Needs the per-run results of every method drawn
(`results/<tag>/<dataset>/leaderboard.csv|json`, local only), so run it after `python -m exp.evaluate`.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from backends import STUDY
from data_provider import DATASETS
from exp.leaderboard import COLUMNS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
# One colour per method of the study, in its order; a method keeps its colour whatever subset is drawn.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK_SOFT, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
PANELS = {**COLUMNS, "gpu_h_per_video_h": ("GPU-h / video-h", 2)}
UNITS = {
    "hand_pa_mpjpe_mm": "mm, lower is better",
    "hand_ra_mpjpe_mm": "mm, lower is better",
    "cam_rot_err_deg": "degrees, lower is better",
    "cam_rpe_1s_m": "metres, lower is better",
    "hand_frames_scored": "share of frames, higher is better",
    "gpu_h_per_video_h": "per method, one clip per job",
}


def load_results(results: Path, dataset: str) -> dict[str, tuple[dict, list[dict]]]:
    """tag -> (summary, per-clip rows) for every method of the study with leaderboard results on the dataset."""
    found = {}
    for tag in STUDY:
        summary_file = results / tag / dataset / "leaderboard.json"
        if not summary_file.is_file():
            continue
        with (results / tag / dataset / "leaderboard.csv").open(newline="") as stream:
            clips = list(csv.DictReader(stream))
        found[tag] = (json.loads(summary_file.read_text()), clips)
    return found


def draw(dataset: str, found: dict[str, tuple[dict, list[dict]]], target: Path) -> None:
    tags = list(found)
    colours = {tag: PALETTE[STUDY.index(tag)] for tag in tags}
    rows, cols = 2, 3
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, rows * (1.3 + 0.5 * len(tags))), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    rng = np.random.default_rng(0)
    for axis, (metric, (title, decimals)) in zip(axes.flat, PANELS.items(), strict=True):
        axis.set_facecolor(SURFACE)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.tick_params(axis="x", colors=INK_SOFT, labelsize=7, length=0)
        axis.tick_params(axis="y", colors=INK, labelsize=8, length=0)
        axis.grid(axis="x", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.set_title(title, fontsize=9, color=INK, loc="left", pad=8)
        axis.text(0, 1.0, UNITS[metric], transform=axis.transAxes, fontsize=6.5, color=INK_SOFT, va="bottom")
        ys = np.arange(len(tags))[::-1]
        for y, tag in zip(ys, tags, strict=True):
            summary, clips = found[tag]
            mean = summary["metrics"].get(metric) if metric in COLUMNS else summary.get(metric)
            if mean is None:
                axis.text(0, y, "n/a", fontsize=7, color=INK_SOFT, va="center")
                continue
            axis.barh(y, mean, height=0.5, color=colours[tag], alpha=0.85, linewidth=0)
            if metric in COLUMNS:
                values = np.array([float(row[metric]) for row in clips if row.get(metric) not in ("", None)])
                values = values[np.isfinite(values)]
                jitter = rng.uniform(-0.16, 0.16, size=len(values))
                axis.scatter(values, y + jitter, s=9, color=INK, alpha=0.35, linewidths=0, zorder=3)
            axis.text(mean, y + 0.36, f"{mean:.{decimals}f}", fontsize=7, color=INK, ha="right", va="bottom")
        axis.set_yticks(ys)
        axis.set_yticklabels(tags)
        axis.set_ylim(-0.6, len(tags) - 0.4)
        axis.set_xlim(left=0)
    fig.suptitle(
        f"{dataset}: leaderboard clips, mean per method (bar) and every clip (dots)",
        fontsize=9.5, color=INK, x=0.01, ha="left",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.0, w_pad=1.5)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default=str(REPO / "results"))
    args = parser.parse_args(argv)
    results = Path(args.results)
    for dataset in DATASETS:
        found = load_results(results, dataset)
        if not found:
            print(f"==> {dataset}: no leaderboard results, no figure")
            continue
        target = results / "figures" / f"leaderboard_{dataset}.png"
        draw(dataset, found, target)
        print(f"==> {dataset}: {', '.join(found)} -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
