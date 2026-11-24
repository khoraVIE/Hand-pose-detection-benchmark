"""Prepare the LingBot-Map model folder: the pinned public checkpoint.

    python backends/envs/lingbot/download_models.py

Fills data/models/lingbot (4.3 GB, checksum verified against the Hugging Face release):

    lingbot-map.pt      the balanced checkpoint the paper, benchmark and demo use (robbyant/lingbot-map)

manifest.json stamps the verified file so the job does not hash it on every clip. Needs the Python standard
library and `curl`.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(models: Path) -> dict:
    try:
        return json.loads((models / "manifest.json").read_text())
    except (OSError, ValueError):
        return {}


def stamp(models: Path, name: str) -> None:
    manifest = read_manifest(models)
    stat = (models / name).stat()
    manifest.setdefault("files", {})[name] = dict(
        sha256=FILES[name][1], size=stat.st_size, mtime_ns=stat.st_mtime_ns, url=FILES[name][0]
    )
    manifest["source_revision"] = SOURCE_REVISION
    (models / "manifest.json").write_text(json.dumps(manifest, indent=2))


def verify_file(models: Path, name: str) -> bool:
    path = models / name
    if not path.is_file():
        return False
    stat = path.stat()
    entry = read_manifest(models).get("files", {}).get(name, {})
    if (
        entry.get("sha256") == FILES[name][1]
        and entry.get("size") == stat.st_size
        and entry.get("mtime_ns") == stat.st_mtime_ns
    ):
        return True
    if sha256(path) != FILES[name][1]:
        return False
    stamp(models, name)
    return True


def verify_models(models: Path) -> list[str]:
    """The files of the model folder that are missing or not the pinned ones (empty = ready)."""
    return [name for name in FILES if not verify_file(models, name)]


def download(url: str, target: Path, digest: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    subprocess.run(
        ["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-", "--output", str(partial), url],
        check=True,
    )
    if sha256(partial) != digest:
        partial.unlink()
        raise ValueError(f"{target.name}: checksum mismatch; the download was discarded, run this script again")
    partial.replace(target)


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
