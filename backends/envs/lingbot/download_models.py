"""Prepare the LingBot-Map model folder: the pinned public checkpoint.

    python backends/envs/lingbot/download_models.py

Fills data/models/lingbot (4.3 GB, checksum verified against the Hugging Face release):

    lingbot-map.pt      the balanced checkpoint the paper, benchmark and demo use (robbyant/lingbot-map)

manifest.json stamps the verified file so the job does not hash it on every clip. Needs the Python standard
library and `curl`.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # backends/envs: the shared helper modules
from common import download  # noqa: E402
from common import stamp as stamp_file  # noqa: E402
from common import verify_file as verify_pinned_file  # noqa: E402

SOURCE = REPO / "third_party" / "lingbot-map"
SOURCE_REVISION = "b9dd1b1de535e6d36e777fb42b8433c781bfd783"  # third_party/lingbot-map
HF = "https://huggingface.co/robbyant/lingbot-map/resolve/e8984048a940fbdfa19909f8cc0c0ad834c1ee5a"
# path in the model folder -> (url, sha256, bytes)
FILES: dict[str, tuple[str, str, int]] = {
    "lingbot-map.pt": (
        f"{HF}/lingbot-map.pt",
        "ee665103348e07e6b826d529b8e61de8f413d5432a4f2e84970d6c8fd2e1cd72",
        4632303465,
    ),
}


def verify_file(models: Path, name: str) -> bool:
    return verify_pinned_file(models, name, FILES, SOURCE_REVISION)


def stamp(models: Path, name: str) -> None:
    stamp_file(models, name, FILES, SOURCE_REVISION)


def verify_models(models: Path) -> list[str]:
    """The files of the model folder that are missing or not the pinned ones (empty = ready)."""
    return [name for name in FILES if not verify_file(models, name)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", type=Path, default=REPO / "data/models/lingbot", help="the model folder to fill")
    args = parser.parse_args()
    models = args.models.resolve()
    models.mkdir(parents=True, exist_ok=True)
    for name, (url, digest, size) in FILES.items():
        if verify_file(models, name):
            print(f"==> {name} already in place")
            continue
        print(f"==> Downloading {name} ({size / 2**20:.0f} MB)...")
        download(url, models / name, digest)
        stamp(models, name)
    print(f"==> LingBot-Map models ready at {models}")


if __name__ == "__main__":
    main()
