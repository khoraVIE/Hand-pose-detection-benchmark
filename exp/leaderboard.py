"""Build the leaderboard from the stored summaries: results/leaderboard.csv and the tables in README.md.

    python -m exp.leaderboard            rewrite both
    python -m exp.leaderboard --check    exit 1 if either is out of date (used by the tests)

One table per dataset, one row per method of the study (backends.STUDY), from the method's
`results/<tag>/<dataset>/leaderboard.json` (written by `python -m exp.evaluate --clips leaderboard`). A method
without that summary keeps a TODO row, so the tables show what is still to run. Other run tags (the study variants
under results/<backend>/studies.md) are left out: their tables live there. Once two methods have results on a
dataset, the best value of every metric column is marked (bold, with a trophy). The tables stay narrow enough to
read on GitHub: each method's version and GPU go into one fold-out table below them. The figures come from
`python -m exp.figures`.
"""

import argparse
import csv
import io
import json
from pathlib import Path

from backends import STUDY
from data_provider import DATASETS

REPO = Path(__file__).resolve().parents[1]
START, END = "<!-- leaderboard:start -->", "<!-- leaderboard:end -->"
# Metric of a summary -> (table header, decimals).
COLUMNS = {
    "hand_pa_mpjpe_mm": ("PA-MPJPE mm", 1),
    "hand_ra_mpjpe_mm": ("RA-MPJPE mm", 1),
    "cam_rot_err_deg": ("Cam rot deg", 2),
    "cam_rpe_1s_m": ("Cam RPE 1 s m", 3),
    "hand_frames_scored": ("Hands scored", 3),
}
HIGHER_IS_BETTER = {"hand_frames_scored"}
BEST = "🏆"


def short_gpu(name: str) -> str:
    """A GPU name as the table shows it: "NVIDIA A100-SXM4-40GB" -> "A100 40GB"."""
    return name.removeprefix("NVIDIA ").replace("-SXM4-", " ").removesuffix(" HBM3")


def mark_best(rows: list[dict]) -> dict[tuple[str, str], str]:
    """(tag, metric) -> the cell text, with the best value of each metric column marked when two or more methods
    compete on the dataset (a single result is not a winner)."""
    cells = {(row["tag"], name): row[name] for row in rows for name in COLUMNS}
    if sum(1 for row in rows if row["n_clips"]) < 2:
        return cells
    for name in COLUMNS:
        scored = [(float(row[name]), row["tag"]) for row in rows if row[name]]
        if len(scored) < 2:
            continue
        best = max(scored)[0] if name in HIGHER_IS_BETTER else min(scored)[0]
        for value, tag in scored:
            if value == best:
                cells[(tag, name)] = f"**{cells[(tag, name)]}** {BEST}"
    return cells


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default=str(REPO / "results"))
    parser.add_argument("--readme", default=str(REPO / "README.md"))
    parser.add_argument("--check", action="store_true", help="change nothing; exit 1 if a file is out of date")
    args = parser.parse_args(argv)
    results, readme = Path(args.results), Path(args.readme)

    rows, tables = [], []
    for dataset in DATASETS:
        lines = [
            f"**{dataset}**",
            "",
            "| Method | Clips | " + " | ".join(h for h, _ in COLUMNS.values()) + " | GPU-h / video-h |",
            "|---|---|" + "---|" * (len(COLUMNS) + 1),
        ]
        for tag in STUDY:
            summary_file = results / tag / dataset / "leaderboard.json"
            row = {"tag": tag, "dataset": dataset, "version": "", "n_clips": "", **dict.fromkeys(COLUMNS, "")}
            row.update(gpu_h_per_video_h="", gpu="")
            if summary_file.is_file():
                summary = json.loads(summary_file.read_text())
                row.update(version=summary["version"] or "", n_clips=str(summary["n_clips"]))
                for name, (_, decimals) in COLUMNS.items():
                    value = summary["metrics"].get(name)
                    row[name] = "" if value is None else f"{value:.{decimals}f}"
                if summary["gpu_h_per_video_h"] is not None:
                    row.update(gpu_h_per_video_h=f"{summary['gpu_h_per_video_h']:.2f}", gpu=" + ".join(summary["gpu"]))
            rows.append(row)
        marked = mark_best([row for row in rows if row["dataset"] == dataset])
        for row in rows:
            if row["dataset"] != dataset:
                continue
            cells = [f"`{row['tag']}`", row["n_clips"] or "TODO"]
            cells += [marked[(row["tag"], name)] or "TODO" for name in COLUMNS]
            cells += [row["gpu_h_per_video_h"] or "TODO"]
            lines.append("| " + " | ".join(cells) + " |")
        tables.append("\n".join(lines))

    # One fold-out table for what makes the rows wide: the version string and the GPU, per method.
    details = [
        "<details>",
        "<summary>Version and GPU of each method</summary>",
        "",
        "| Method | Version | GPU |",
        "|---|---|---|",
    ]
    for tag in STUDY:
        mine = [row for row in rows if row["tag"] == tag]
        versions = sorted({row["version"] for row in mine if row["version"]})
        gpus = sorted({short_gpu(g) for row in mine if row["gpu"] for g in row["gpu"].split(" + ")})
        version = " / ".join(f"`{v}`" for v in versions) or "TODO"
        details.append(f"| `{tag}` | {version} | {' + '.join(gpus) or 'TODO'} |")
    tables.append("\n".join([*details, "", "</details>"]))

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    csv_text = buffer.getvalue()

    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{readme} has no {START} ... {END} block")
    head, tail = text.split(START)[0], text.split(END)[1]
    new_text = head + START + "\n" + "\n\n".join(tables) + "\n" + END + tail

    csv_file = results / "leaderboard.csv"
    stale = [
        str(path)
        for path, wanted in ((csv_file, csv_text), (readme, new_text))
        if not path.is_file() or path.read_text(encoding="utf-8") != wanted
    ]
    if args.check:
        if stale:
            print(f"out of date: {stale}; run python -m exp.leaderboard")
        return 1 if stale else 0
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    csv_file.write_text(csv_text, encoding="utf-8")
    readme.write_text(new_text, encoding="utf-8")
    print(f"==> {len(rows)} rows, {sum(1 for r in rows if r['n_clips'])} with results -> {csv_file}, {readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
