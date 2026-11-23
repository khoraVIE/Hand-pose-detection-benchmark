"""Prepare the HaWoR model folder: download the pinned public weights and copy in your MANO hand models.

    python backends/envs/hawor/download_models.py --mano-source <folder with MANO_LEFT.pkl and MANO_RIGHT.pkl>

Fills data/models/hawor with the layout the upstream code reads by relative paths (the job runs with this folder
as its working directory), 5.4 GB in all, every file checksum verified:

    weights/hawor/checkpoints/hawor.ckpt, infiller.pt, weights/hawor/model_config.yaml   HaWoR and its infiller
    weights/external/detector.pt                                                         WiLoR's hand detector
    weights/external/droid.pth                                                           DROID-SLAM
    thirdparty/Metric3D/weights/metric_depth_vit_large_800k.pth                          Metric3D v2 (scale)
    _DATA/data/mano_mean_params.npz, _DATA/data/mano/MANO_RIGHT.pkl, _DATA/data_left/mano_left/MANO_LEFT.pkl

manifest.json stamps every verified file (hash, size, mtime) so the job does not hash 5 GB on every clip. Needs
only the Python standard library and `curl`.

MANO is not ours to distribute: register at https://mano.is.tue.mpg.de/, accept its licence and download the
models. The HaWoR env has no chumpy, so the two pickles must be plain-NumPy ones, as for MINT: the same folder
serves both backends (`--mano-source data/models/mint/mano` once MINT is set up).
"""

import argparse
import hashlib
import json
import pickle
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SOURCE_REVISION = "66c7d4108d58a716deccd192cb7645170cdc7bd7"  # third_party/HaWoR
HAWOR_REPO = "ThunderVVV/HaWoR"
HAWOR_REVISION = "main"
# path in the model folder -> (url, sha256, bytes)
FILES: dict[str, tuple[str, str, int]] = {
    "weights/hawor/checkpoints/hawor.ckpt": (
        f"https://huggingface.co/{HAWOR_REPO}/resolve/{HAWOR_REVISION}/hawor/checkpoints/hawor.ckpt",
        "4d1cc43853c190d6f2c10d9b6295c73109f0faf9ef41ac817a2b31d94b4823f2",
        3267481572,
    ),
    "weights/hawor/checkpoints/infiller.pt": (
        f"https://huggingface.co/{HAWOR_REPO}/resolve/{HAWOR_REVISION}/hawor/checkpoints/infiller.pt",
        "30715e7e72e91d4e164bb762c7ea613dcff5448dbda5fabf40b4054e408cc5c2",
        418603497,
    ),
    "weights/hawor/model_config.yaml": (
        f"https://huggingface.co/{HAWOR_REPO}/resolve/{HAWOR_REVISION}/hawor/model_config.yaml",
        "edfe12dc14ce371d698da722b59acfed5b4a38a7f8f5116cbc1fce459a07dd2d",
        2743,
    ),
    "weights/external/detector.pt": (
        "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt",
        "5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033",
        53582271,
    ),
    "weights/external/droid.pth": (
        "https://drive.google.com/uc?export=download&id=1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh",
        "46476ef64cde45a97504910d6f3de2eef7b398ec1c6e4e668815c29076024526",
        16061701,
    ),
    "thirdparty/Metric3D/weights/metric_depth_vit_large_800k.pth": (
        "https://huggingface.co/JUGGHM/Metric3D/resolve/main/metric_depth_vit_large_800k.pth",
        "15328ffc42b528b95f188687418f6f03b3f123eb34ccdbd686c112abbea6d972",
        1647972663,
    ),
    "_DATA/data/mano_mean_params.npz": (
        "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/mano_data/mano_mean_params.npz",
        "efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988",
        1178,
    ),
}
MANO_FILES = {"LEFT": "_DATA/data_left/mano_left/MANO_LEFT.pkl", "RIGHT": "_DATA/data/mano/MANO_RIGHT.pkl"}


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
    """Record a verified file (its hash, size and mtime) in manifest.json."""
    manifest = read_manifest(models)
    stat = (models / name).stat()
    manifest.setdefault("files", {})[name] = dict(
        sha256=FILES[name][1], size=stat.st_size, mtime_ns=stat.st_mtime_ns, url=FILES[name][0]
    )
    manifest["source_revision"] = SOURCE_REVISION
    (models / "manifest.json").write_text(json.dumps(manifest, indent=2))


def verify_file(models: Path, name: str) -> bool:
    """Whether models/<name> is the pinned file: by its stamp when the file is unchanged, else by hashing it."""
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
    bad = [name for name in FILES if not verify_file(models, name)]
    bad += [name for name in MANO_FILES.values() if not (models / name).is_file()]
    return bad


def download(url: str, target: Path, digest: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    subprocess.run(
        ["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-", "--output", str(partial), url],
        check=True,
    )
    if sha256(partial) != digest:
        # Keep nothing: a resumed download of a bad file can only ever be the same bad file.
        partial.unlink()
        raise ValueError(f"{target.name}: checksum mismatch; the download was discarded, run this script again")
    partial.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", type=Path, default=REPO / "data/models/hawor", help="the model folder to fill")
    parser.add_argument("--mano-source", type=Path, required=True, help="folder with MANO_LEFT.pkl and MANO_RIGHT.pkl")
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

    print(f"==> Copying the MANO models from {args.mano_source}...")
    for side, name in MANO_FILES.items():
        source = args.mano_source / f"MANO_{side}.pkl"
        if not source.is_file():
            raise FileNotFoundError(source)
        try:
            with source.open("rb") as stream:
                pickle.load(stream, encoding="latin1")
        except ImportError as error:
            raise ValueError(f"{source} is a chumpy pickle; convert it to plain NumPy first (see --help)") from error
        target = models / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
    print(f"==> HaWoR models ready at {models}")


if __name__ == "__main__":
    main()
