import json
from pathlib import Path

import pytest

import run
from backends.mint import MintBackend
from exp import evaluate, leaderboard
from pose_format import save
from tests.conftest import ToyDataset, toy_pose

REPO = Path(__file__).resolve().parents[1]


def test_dry_run_prints_the_job_commands_and_touches_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    code = run.main(["--backend", "mint", "--dataset", "egodex", "--dry-run", "--out", str(out), "--data-root", "nope"])
    printed = capsys.readouterr().out
    assert code == 0
    assert "on 2 egodex clips" in printed
    assert "backends/envs/mint/run_job.sh --video" in printed
    assert not out.exists()


def test_backend_options_reach_the_backend(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--backend", "mint", "--dataset", "egodex", "--dry-run", "--out", str(tmp_path)]
    run.main([*args, "--opt", "presence_threshold=0.2", "--tag", "mint_p02", "--job-cmd", "srun job.sh"])
    printed = capsys.readouterr().out
    assert "mint (v1-1bd21e4-w32-smooth-p0p2-r378x518)" in printed
    assert f"-> {tmp_path}/mint_p02/egodex" in printed
    assert "$ srun job.sh --video" in printed


def test_job_launcher_goes_in_front_of_the_backends_own_launcher(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--backend", "ace_vipe", "--dataset", "egodex", "--dry-run", "--out", str(tmp_path)]
    run.main([*args, "--job-launcher", "srun --gres=gpu:1"])
    printed = capsys.readouterr().out
    assert "$ srun --gres=gpu:1 " in printed and "backends/envs/ace/run_job.sh --camera vipe --video" in printed


def test_overwrite_deletes_this_backends_job_only(tmp_path: Path) -> None:
    # The clip folder is shared by every backend and the stages; --overwrite empties one backend's job in it.
    clip = tmp_path / "_jobs" / "egodex" / "egodex-test-pour-ep000"
    mine = clip / f"mint-{MintBackend().recipe}"
    for folder in (mine, clip / "hawor-v1-x", clip / "_stages" / "ace-hands-x"):
        folder.mkdir(parents=True)
        (folder / "job.log").write_text("old")
    code = run.main(["--backend", "mint", "--dataset", "egodex", "--out", str(tmp_path), "--data-root", str(tmp_path),
                     "--clips", "egodex-test-pour-ep000", "--overwrite"])  # fmt: skip
    assert code == 1  # no data here: the clip fails after the job folder was emptied
    assert not mine.exists()
    assert (clip / "hawor-v1-x" / "job.log").is_file() and (clip / "_stages" / "ace-hands-x" / "job.log").is_file()


def test_a_failing_clip_is_reported_and_fails_the_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # No data and no env here: the clip cannot load, the run says so and exits 1.
    code = run.main(["--backend", "mint", "--dataset", "egodex", "--out", str(tmp_path), "--data-root", str(tmp_path)])
    assert code == 1
    assert "FAILED: FileNotFoundError" in capsys.readouterr().out


def test_evaluate_writes_per_clip_csv_and_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluate, "open_dataset", lambda name, root: ToyDataset(root))
    monkeypatch.setattr(evaluate, "select_clips", lambda dataset, clips: ["toy-000", "toy-001"])
    pose_file = save(toy_pose(), tmp_path / "out/toy_backend/egodex/toy-000.npz")
    record = {"backend": "toy_backend", "version": "v0", "wall_s": 36.0, "video_s": 0.4, "gpu": "Toy GPU"}
    pose_file.with_suffix(".json").write_text(json.dumps(record))
    args = ["--tag", "toy_backend", "--dataset", "egodex", "--clips", "leaderboard"]
    assert evaluate.main([*args, "--out", str(tmp_path / "out"), "--results", str(tmp_path / "results")]) == 0
    summary = json.loads((tmp_path / "results/toy_backend/egodex/leaderboard.json").read_text())
    assert (summary["n_clips"], summary["missing"], summary["version"]) == (1, ["toy-001"], "v0")
    assert summary["metrics"]["hand_pa_mpjpe_mm"] < 1e-4
    assert (summary["gpu_h_per_video_h"], summary["gpu"]) == (90.0, ["Toy GPU"])
    rows = (tmp_path / "results/toy_backend/egodex/leaderboard.csv").read_text().splitlines()
    assert rows[0].startswith("clip_id,") and rows[1].startswith("toy-000,") and len(rows) == 2

    # The leaderboard shows the study's methods (the toy backend stands in for one; a tag outside the study, such
    # as a study variant, gets no row); a metric the run lacks (the toy clip is shorter than the 1 s of the RPE) and
    # every method without a summary stay TODO.
    monkeypatch.setattr(leaderboard, "STUDY", ("toy_backend", "mint", "hawor"))
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{leaderboard.START}\nold\n{leaderboard.END}\noutro\n")
    args = ["--results", str(tmp_path / "results"), "--readme", str(readme)]
    assert leaderboard.main([*args, "--check"]) == 1
    assert leaderboard.main(args) == 0
    assert leaderboard.main([*args, "--check"]) == 0
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("outro\n") and "old" not in text
    assert "| `toy_backend` | 1 | 0.0 | 0.0 | 0.00 | TODO | 1.000 | 90.00 |" in text
    assert "| `hawor` | TODO | TODO |" in text
    # The version and the GPU sit in the fold-out table under the scores, one row per method.
    assert "<details>" in text and "| `toy_backend` | `v0` | Toy GPU |" in text
    assert "| `hawor` | TODO | TODO |\n" in text.split("<details>")[1]
    assert leaderboard.short_gpu("NVIDIA A100-SXM4-40GB") == "A100 40GB"
    table = (tmp_path / "results/leaderboard.csv").read_text().splitlines()
    assert table[0].startswith("tag,dataset,version,n_clips,hand_pa_mpjpe_mm")
    assert "toy_backend,egodex,v0,1,0.0,0.0,0.00,,1.000,90.00,Toy GPU" in table
    assert "mint,egodex,,,,,,,,," in table


def test_evaluate_without_predictions_fails(tmp_path: Path) -> None:
    args = ["--tag", "mint", "--dataset", "egodex", "--out", str(tmp_path), "--results", str(tmp_path / "r")]
    assert evaluate.main([*args, "--data-root", str(tmp_path)]) == 1
    assert not (tmp_path / "r").exists()


def test_readme_leaderboard_matches_the_stored_results() -> None:
    assert leaderboard.main(["--check"]) == 0
