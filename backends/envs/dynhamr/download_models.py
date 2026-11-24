"""Prepare the Dyn-HaMR model folder: HaMeR's demo weights, WiLoR's hand detector, your MANO model, the BMC files.

    python backends/envs/dynhamr/download_models.py --mano-source <folder with MANO_RIGHT.pkl>

Fills data/models/dynhamr in upstream's `_DATA` layout (6 GB in all, the archive checksum verified) and links it
into the Dyn-HaMR checkout as `_DATA`, where upstream reads it by paths relative to its own root (ignored by
upstream's .gitignore, so the submodule stays clean):

    hamer_ckpts/checkpoints/hamer.ckpt, hamer_ckpts/model_config.yaml, data/mano_mean_params.npz
                                        HaMeR (from hamer_demo_data.tar.gz; its ViTPose weights are dropped, unused)
    detector/detector.pt                WiLoR's YOLO hand detector, the one the HaMeR fork drives (shared with HaWoR)
    data/mano/MANO_RIGHT.pkl            MANO; upstream mirrors it for the left hand
    BMC/*.npy                           the biomechanical-constraint tables upstream loads at import; the loss weight
                                        is 0 in upstream's config, so these are no-op bounds (see `write_bmc_tables`)

manifest.json stamps the verified archive. Needs the Python standard library and `curl`. MANO is not ours to
distribute: register at https://mano.is.tue.mpg.de/; the pickle must be a plain-NumPy one (no chumpy):
`--mano-source data/models/mint/mano` once MINT is set up.
"""

import argparse
import hashlib
import json
import pickle
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "third_party" / "Dyn-HaMR"
SOURCE_REVISION = "fa9cd7412c205fd15ee4139c8caacf79bf6167e6"  # third_party/Dyn-HaMR
HAMER_REVISION = "2a5b8ee852d87fdb56d65df7fb0e473c0d4f7648"  # third_party/Dyn-HaMR/third-party/hamer
ARCHIVE = "hamer_demo_data.tar.gz"
ARCHIVE_URL = "https://www.cs.utexas.edu/~pavlakos/hamer/data/hamer_demo_data.tar.gz"
ARCHIVE_SHA256 = "ccfb70abd672b64c3ea90891c808d4499cc36a37dd6cf86c561a665113aef11e"
ARCHIVE_SIZE = 6037554929
# Members of the archive that are kept (the ViTPose weights are 3 GB the fork never loads).
ARCHIVE_MEMBERS = {
    "_DATA/hamer_ckpts/checkpoints/hamer.ckpt": "hamer_ckpts/checkpoints/hamer.ckpt",
    "_DATA/hamer_ckpts/model_config.yaml": "hamer_ckpts/model_config.yaml",
    "_DATA/hamer_ckpts/dataset_config.yaml": "hamer_ckpts/dataset_config.yaml",
    "_DATA/data/mano_mean_params.npz": "data/mano_mean_params.npz",
}
DETECTOR = "detector/detector.pt"
DETECTOR_URL = "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt"
DETECTOR_SHA256 = "5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033"
MANO_FILE = "data/mano/MANO_RIGHT.pkl"
BMC_FILES = ("bone_len_max", "bone_len_min", "curvatures_max", "curvatures_min", "PHI_max", "PHI_min", "CONVEX_HULLS")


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


def download(url: str, target: Path, digest: str | None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    subprocess.run(
        ["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-", "--output", str(partial), url],
        check=True,
    )
    if digest is not None and sha256(partial) != digest:
        partial.unlink()
        raise ValueError(f"{target.name}: checksum mismatch; the download was discarded, run this script again")
    partial.replace(target)


def verify_models(models: Path) -> list[str]:
    """What is missing from the model folder (empty = ready). The archive's members are checked by presence and
    size against the manifest written when they were extracted; the detector by its stamp or hash."""
    manifest = read_manifest(models)
    bad = []
    for name in ARCHIVE_MEMBERS.values():
        path = models / name
        entry = manifest.get("files", {}).get(name)
        if not path.is_file() or entry is None or entry.get("size") != path.stat().st_size:
            bad.append(name)
    detector = models / DETECTOR
    entry = manifest.get("files", {}).get(DETECTOR, {})
    if not detector.is_file() or entry.get("sha256") != DETECTOR_SHA256 or entry.get("size") != detector.stat().st_size:
        bad.append(DETECTOR)
    bad += [name for name in [MANO_FILE, *(f"BMC/{table}.npy" for table in BMC_FILES)] if not (models / name).is_file()]
    if (SOURCE / "_DATA").resolve() != models.resolve():
        bad.append(f"{SOURCE.name}/_DATA")
    return bad


def write_bmc_tables(folder: Path) -> None:
    """Upstream's BMCLoss loads these at import time and only applies them with a positive `bio` loss weight, which
    upstream's config sets to 0. These tables therefore bound nothing: every interval is open, every convex hull is the
    whole plane of joint angles. Replace them with tables from Hand-BMC-pytorch to switch the loss on."""
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "bone_len_min.npy", np.zeros(20, np.float32))
    np.save(folder / "bone_len_max.npy", np.full(20, np.inf, np.float32))
    np.save(folder / "curvatures_min.npy", np.full(4, -np.inf, np.float32))
    np.save(folder / "curvatures_max.npy", np.full(4, np.inf, np.float32))
    np.save(folder / "PHI_min.npy", np.zeros(4, np.float32))
    np.save(folder / "PHI_max.npy", np.full(4, np.pi, np.float32))
    square = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]], np.float32)  # one hull per finger joint
    hulls = np.empty(15, dtype=object)
    for i in range(15):
        hulls[i] = square
    np.save(folder / "CONVEX_HULLS.npy", hulls, allow_pickle=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", type=Path, default=REPO / "data/models/dynhamr", help="the model folder to fill")
    parser.add_argument("--mano-source", type=Path, required=True, help="folder with MANO_RIGHT.pkl (plain NumPy)")
    parser.add_argument("--archive", type=Path, default=None, help="an already downloaded hamer_demo_data.tar.gz")
    args = parser.parse_args()
    models = args.models.resolve()
    models.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(models)
    manifest["source_revision"] = SOURCE_REVISION
    files = manifest.setdefault("files", {})

    if any(name not in files or not (models / name).is_file() for name in ARCHIVE_MEMBERS.values()):
        archive = args.archive or models / ARCHIVE
        if not archive.is_file():
            print(f"==> Downloading {ARCHIVE} ({ARCHIVE_SIZE / 2**30:.1f} GB)...")
            download(ARCHIVE_URL, archive, ARCHIVE_SHA256)
        elif sha256(archive) != ARCHIVE_SHA256:
            raise ValueError(f"{archive}: not the pinned archive (checksum differs)")
        print(f"==> Extracting the HaMeR weights from {archive}...")
        with tarfile.open(archive) as tar:
            for member, name in ARCHIVE_MEMBERS.items():
                target = models / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open("wb") as sink:
                    shutil.copyfileobj(source, sink)
                files[name] = dict(size=target.stat().st_size, archive=ARCHIVE, archive_sha256=ARCHIVE_SHA256)
        (models / "manifest.json").write_text(json.dumps(manifest, indent=2))
    else:
        print("==> HaMeR weights already in place")

    detector = models / DETECTOR
    if not (detector.is_file() and files.get(DETECTOR, {}).get("sha256") == DETECTOR_SHA256):
        shared = REPO / "data/models/hawor/weights/external/detector.pt"
        if shared.is_file() and sha256(shared) == DETECTOR_SHA256:
            print(f"==> Copying the hand detector from {shared}")
            detector.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(shared, detector)
        else:
            print("==> Downloading the hand detector (51 MB)...")
            download(DETECTOR_URL, detector, DETECTOR_SHA256)
        files[DETECTOR] = dict(sha256=DETECTOR_SHA256, size=detector.stat().st_size, url=DETECTOR_URL)
        (models / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"==> Copying MANO_RIGHT.pkl from {args.mano_source}...")
    source = args.mano_source / "MANO_RIGHT.pkl"
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        with source.open("rb") as stream:
            pickle.load(stream, encoding="latin1")
    except ImportError as error:
        raise ValueError(f"{source} is a chumpy pickle; convert it to plain NumPy first (see --help)") from error
    (models / MANO_FILE).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, models / MANO_FILE)
    write_bmc_tables(models / "BMC")

    link = SOURCE / "_DATA"
    if link.is_symlink() or link.exists():
        if link.resolve() != models:
            if not link.is_symlink():
                raise FileExistsError(f"{link} exists and is not a link to {models}; move it away")
            link.unlink()
            link.symlink_to(models)
    else:
        link.symlink_to(models)
    bad = verify_models(models)
    if bad:
        raise RuntimeError(f"Dyn-HaMR model folder incomplete: {bad}")
    print(f"==> Dyn-HaMR models ready at {models}")


if __name__ == "__main__":
    main()
