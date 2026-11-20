"""Prepare the MINT model folder: download the pinned public checkpoint and copy in your MANO hand models.

    python backends/envs/mint/download_models.py --mano-source <folder with MANO_LEFT.pkl and MANO_RIGHT.pkl>

Writes data/models/mint/model.safetensors (4.56 GB, checksum verified), mano/MANO_LEFT.pkl, mano/MANO_RIGHT.pkl
and manifest.json, which also stamps the verified checkpoint (hash, size, mtime) so the job does not hash 4.56 GB
on every clip. Needs only the Python standard library and `curl`.

MANO is not ours to distribute: register at https://mano.is.tue.mpg.de/, accept its licence and download the
models. The MINT env has no chumpy, so the two pickles must be plain-NumPy ones; the original release's chumpy
pickles have to be converted first (any MANO-to-NumPy converter works, e.g. the one shipped with ACE-Ego-Hand).
"""

import argparse
import hashlib
import json
import pickle
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SOURCE_REVISION = "1bd21e4edd6d5d2d59789ce64ee5450de24a7c2b"  # third_party/wuji-ego-mint
MODEL_REPO = "ZZJAsher/mint_v1"
MODEL_REVISION = "6db1430798e33aa5e86bfde38ac962c1e94e44f1"
MODEL_SHA256 = "7b2f0aa5dfd00c271bb2f12c841ccfcc70e81e4052d413eacb5fb42a1bcc36c8"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(models: Path) -> None:
    """Record the pinned checkpoint and stamp the file as verified (its hash, size and mtime)."""
    stat = (models / "model.safetensors").stat()
    manifest = dict(
        repo=MODEL_REPO, revision=MODEL_REVISION, sha256=MODEL_SHA256, size=stat.st_size, mtime_ns=stat.st_mtime_ns
    )
    (models / "manifest.json").write_text(json.dumps(manifest, indent=2))


def verify_checkpoint(models: Path) -> bool:
    """Whether models/model.safetensors is the pinned checkpoint.

    Hashing 4.56 GB takes a minute on a network mount, so the stamp in manifest.json stands in for it once the
    file has been verified. A missing or stale stamp (a copied or re-downloaded file) means one full hash, after
    which the stamp is renewed.
    """
    checkpoint = models / "model.safetensors"
    if not checkpoint.is_file():
        return False
    stat = checkpoint.stat()
    try:
        stamp = json.loads((models / "manifest.json").read_text())
    except (OSError, ValueError):
        stamp = {}
    if (
        stamp.get("sha256") == MODEL_SHA256
        and stamp.get("size") == stat.st_size
        and stamp.get("mtime_ns") == stat.st_mtime_ns
    ):
        return True
    if sha256(checkpoint) != MODEL_SHA256:
        return False
    write_manifest(models)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", type=Path, default=REPO / "data/models/mint", help="the model folder to fill")
    parser.add_argument("--mano-source", type=Path, required=True, help="folder with MANO_LEFT.pkl and MANO_RIGHT.pkl")
    args = parser.parse_args()
    models = args.models.resolve()
    models.mkdir(parents=True, exist_ok=True)

    checkpoint = models / "model.safetensors"
    if verify_checkpoint(models):
        print(f"==> Checkpoint already at {checkpoint}")
    else:
        print(f"==> Downloading the MINT checkpoint to {checkpoint}...")
        partial = checkpoint.with_suffix(".part")
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/model.safetensors"
        subprocess.run(
            ["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-", "--output", str(partial), url],
            check=True,
        )
        if sha256(partial) != MODEL_SHA256:
            # Keep nothing: a resumed download of a bad file can only ever be the same bad file.
            partial.unlink()
            raise ValueError("MINT checksum mismatch; the download was discarded, run this script again")
        partial.replace(checkpoint)

    print(f"==> Copying the MANO models from {args.mano_source}...")
    for side in ("LEFT", "RIGHT"):
        source = args.mano_source / f"MANO_{side}.pkl"
        if not source.is_file():
            raise FileNotFoundError(source)
        try:
            with source.open("rb") as stream:
                pickle.load(stream, encoding="latin1")
        except ImportError as error:
            raise ValueError(f"{source} is a chumpy pickle; convert it to plain NumPy first (see --help)") from error
        target = models / "mano" / source.name
        target.parent.mkdir(exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
    write_manifest(models)
    print(f"==> MINT models ready at {models}")


if __name__ == "__main__":
    main()
