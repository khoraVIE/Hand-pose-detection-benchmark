"""The backend interface, and the base most backends stand on.

`Pose4DBackend` is the whole contract: one clip in, one canonical `ClipPose` out (pose_format.py). A backend may do
that any way it likes.

`JobBackend` is for a model that runs as a command in its own Python env (every published method here does: their
dependencies do not fit in one env). It

1. stages the clip as one H.264 mp4 (the job never sees a dataset's own storage format),
2. runs the job command: `<cmd> --video <input.mp4> --out <result dir> <job args>`, blocking, logged to a file,
3. converts the export the job wrote (`<result dir>/pose_export.npz`) into a `ClipPose`.

No model weights are loaded in this process. A new backend sets four things: `name`, `version`, `default_cmd` and
`read_export` (see backends/mint.py).
"""

import json
import shlex
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

import av

from data_provider.base import Clip, Dataset
from pose_format import ClipPose

REPO = Path(__file__).resolve().parents[1]
# A job may decode a few frames more or fewer than the dataset's metadata says.
FRAME_COUNT_TOLERANCE_MIN = 10
FRAME_COUNT_TOLERANCE_RATIO = 0.005


class Pose4DBackend(ABC):
    """Runs one pose model on one clip and returns the canonical pose format."""

    name: ClassVar[str]  # the --backend flag, e.g. "mint"
    version: str  # the model set and settings behind a result, e.g. "v1-1bd21e4-w32-smooth-p0p6-r378x518"

    @abstractmethod
    def run(self, clip: Clip, dataset: Dataset, work_dir: Path) -> ClipPose:
        """Input: a clip, the dataset it came from (for its frames) and a folder for this clip's job files.

        Output: the ClipPose for the whole clip, on the clip's own frame axis.
        """

    def plan(self, work_dir: Path) -> str:
        """What `run` would do for a clip with this job folder, as text for `run.py --dry-run`."""
        return f"{self.name}: runs in this process"


class JobBackend(Pose4DBackend):
    """A backend whose model runs as a job command: staged video in, export file out."""

    default_cmd: ClassVar[str]  # the job launcher, relative to the repo root
    staged_size: ClassVar[tuple[int, int] | None] = None  # (width, height) the job needs, None = the clip's size
    # The job folder's name when the version also carries read-time settings (so a result read two ways shares
    # one job); None = the version.
    recipe: str | None = None

    def __init__(self, cmd: str | None = None) -> None:
        """Input: the job command prefix. Default: this backend's launcher under backends/envs/; wrap it to run
        elsewhere, e.g. "srun --gres=gpu:1 backends/envs/mint/run_job.sh"."""
        self.cmd = cmd or str(REPO / self.default_cmd)

    @abstractmethod
    def read_export(self, export: Path, clip: Clip) -> ClipPose:
        """Convert the job's export file into a ClipPose."""

    def job_args(self, clip: Clip, work: Path) -> list[str]:
        """Extra job arguments for this clip, e.g. its focal length. None by default."""
        return []

    def paths(self, work_dir: Path) -> tuple[Path, Path, Path]:
        """The job folder for this backend's job recipe (or version), its staged video and its result folder."""
        work = work_dir / f"{self.name}-{self.recipe or self.version}"
        return work, work / "input.mp4", work / "result"

    def plan(self, work_dir: Path) -> str:
        _, video, result = self.paths(work_dir)
        size = "the clip's size" if self.staged_size is None else "{}x{}".format(*self.staged_size)
        command = [*shlex.split(self.cmd), "--video", str(video), "--out", str(result)]
        return f"stage the clip as {video} ({size})\n$ {shlex.join(command)}"

    def run(self, clip: Clip, dataset: Dataset, work_dir: Path) -> ClipPose:
        work, video, result = self.paths(work_dir)
        export = result / "pose_export.npz"
        # A finished job is reused; delete its folder to run it again.
        if not export.is_file():
            launcher = shlex.split(self.cmd)[0]
            if shutil.which(launcher) is None:
                raise FileNotFoundError(
                    f"{self.name}: job command {launcher!r} not found. Build the backend's env first "
                    f"(backends/envs/README.md), or pass --job-cmd."
                )
            stage_video(dataset, clip, video, self.staged_size)
            command = [*shlex.split(self.cmd), "--video", str(video), "--out", str(result), *self.job_args(clip, work)]
            log = work / "job.log"
            result.mkdir(parents=True, exist_ok=True)
            started = time.time()
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"$ {shlex.join(command)}\n")
                f.flush()
                code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, cwd=REPO).returncode
            if code != 0 or not export.is_file():
                tail = "".join(log.read_text(encoding="utf-8").splitlines(keepends=True)[-15:])
                raise RuntimeError(
                    f"{self.name} job failed (exit {code}, {time.time() - started:.0f}s). Log {log}:\n{tail}"
                )
        return self.read_export(export, clip)


def stage_video(dataset: Dataset, clip: Clip, dest: Path, size: tuple[int, int] | None = None) -> Path:
    """Write the clip as one H.264 mp4 at a constant frame rate, with a .json next to it describing it.

    Input: the clip and its dataset, the mp4 to write, and an optional (width, height) to resize to (both even).
    Without a size the frames keep their size (cut to even numbers, which H.264 needs). An existing staged video
    is kept. Resizing goes through the `ffmpeg` binary (bilinear), which must then be on PATH.
    """
    if size is not None and any(value <= 0 or value % 2 for value in size):
        raise ValueError("size must be two positive even integers (width, height)")
    sidecar = dest.with_suffix(".json")
    if dest.is_file() and sidecar.is_file():
        staged = json.loads(sidecar.read_text())
        if size is not None and (staged["width"], staged["height"]) != size:
            raise ValueError(f"{dest} was staged at another size; use a fresh job folder")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    rate = round(clip.fps or 30.0)
    width, height = size or (clip.width // 2 * 2, clip.height // 2 * 2)
    n = 0
    if size is None:
        with av.open(dest.as_posix(), "w") as container:
            stream = container.add_stream("libx264", rate=rate)
            stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
            stream.options = {"crf": "18", "preset": "veryfast"}
            for rgb in dataset.iter_frames(clip):
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                if (width, height) != (clip.width, clip.height):
                    frame = frame.reformat(width=width, height=height)
                for packet in stream.encode(frame):
                    container.mux(packet)
                n += 1
            for packet in stream.encode(None):
                container.mux(packet)
    else:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required on PATH to stage a resized video")
        # Older ffmpeg builds spell the constant-frame-rate switch differently.
        help_text = subprocess.run([ffmpeg, "-hide_banner", "-h", "full"], capture_output=True, text=True).stdout
        frame_sync = ["-fps_mode", "cfr"] if "-fps_mode" in help_text else ["-vsync", "cfr"]
        command = [
            ffmpeg, "-v", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{clip.width}x{clip.height}", "-r", str(rate),
            "-i", "pipe:0",
            "-vf", f"scale={width}:{height}:flags=bilinear,setpts=N/({rate}*TB)",
            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an",
            *frame_sync, "-r", str(rate),
            str(dest),
        ]  # fmt: skip
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            assert process.stdin is not None and process.stderr is not None
            try:
                for rgb in dataset.iter_frames(clip):
                    process.stdin.write(rgb.tobytes())
                    n += 1
                process.stdin.close()
            except BrokenPipeError:
                pass  # ffmpeg stopped early; its exit code and stderr say why
            errors = process.stderr.read().decode(errors="replace")
            if process.wait() != 0:
                dest.unlink(missing_ok=True)
                raise RuntimeError(f"ffmpeg staging failed:\n{errors[-2000:]}")
    if n == 0:
        dest.unlink(missing_ok=True)
        raise ValueError(f"{clip.clip_id}: the dataset yielded no frames")
    info = {"n_frames": n, "fps": clip.fps, "width": width, "height": height}
    if (width, height) != (clip.width, clip.height):
        info.update(original_width=clip.width, original_height=clip.height)
    sidecar.write_text(json.dumps(info))
    return dest
