"""Prepare the ACE-Ego-Hand model folder: the pinned public weights, your MANO hand models, the caption embedding.

    python backends/envs/ace/download_models.py --mano-source <folder with MANO_LEFT.pkl and MANO_RIGHT.pkl>

Fills data/models/ace (24 GB in all, every large file checksum verified against the Hugging Face release):

    Wan2.2-Fun-5B-Control/      the Wan2.2 5B backbone, its VAE, the umT5 text encoder and tokenizer (alibaba-pai)
    checkpoints/ace_ego_hand_k.pt    ACE-Ego-Hand, the calibrated (K-given) checkpoint (acerobotics2025)
    mano/mano/MANO_LEFT.pkl, MANO_RIGHT.pkl
    cache/caption_embed.pt      the fixed caption's umT5 embedding, computed once here (the 11 GB text encoder is
                                never loaded again); needs the ACE env (setup_env.sh), runs on the CPU

and links the folder into the ACE checkout where upstream reads it by paths relative to its own root (`ckpt`,
`cache`; both ignored by upstream's .gitignore, so the submodule stays clean). manifest.json stamps every verified
file so the job does not hash 24 GB per clip. Needs the Python standard library and `curl`.

MANO is not ours to distribute: register at https://mano.is.tue.mpg.de/. The pickles must be plain-NumPy ones
(no chumpy), as for MINT and HaWoR: `--mano-source data/models/mint/mano` once MINT is set up.
"""

import argparse
import hashlib
import json
import pickle
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "third_party" / "ACE-Ego-Hand"
SOURCE_REVISION = "59da83b58d58c3041b9ee0b35b5054866e33a990"  # third_party/ACE-Ego-Hand
VIDEOX_REVISION = "6f3fb60dad9b6a60ff6f962e62cffa11cafb084b"  # third_party/VideoX-Fun (the Wan backbone code)
WAN = "https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control/resolve/b8bc1a65ab71d054ba4636dc0dac104aa4df2686"
ACE = "https://huggingface.co/acerobotics2025/ACE-Ego-Hand/resolve/6fb3decade1b0331048fa9d02df605e95a0575c2"
# path in the model folder -> (url, sha256, bytes)
FILES: dict[str, tuple[str, str, int]] = {
    "Wan2.2-Fun-5B-Control/diffusion_pytorch_model.safetensors": (
        f"{WAN}/diffusion_pytorch_model.safetensors",
        "ace4718a7c87ee3e5606a68ab79142c4395e81aece76b8120bc886f0fbbe1d16",
        10003303280,
    ),
    "Wan2.2-Fun-5B-Control/Wan2.2_VAE.pth": (
        f"{WAN}/Wan2.2_VAE.pth",
        "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36",
        2818839170,
    ),
    "Wan2.2-Fun-5B-Control/models_t5_umt5-xxl-enc-bf16.pth": (
        f"{WAN}/models_t5_umt5-xxl-enc-bf16.pth",
        "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d",
        11361920418,
    ),
    "Wan2.2-Fun-5B-Control/google/umt5-xxl/spiece.model": (
        f"{WAN}/google/umt5-xxl/spiece.model",
        "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458",
        4548313,
    ),
    "Wan2.2-Fun-5B-Control/google/umt5-xxl/tokenizer.json": (
        f"{WAN}/google/umt5-xxl/tokenizer.json",
        "6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b",
        16837417,
    ),
    "checkpoints/ace_ego_hand_k.pt": (
        f"{ACE}/ace_ego_hand_k.pt",
        "33f328624ca532942b12d10c59b648bb9fc0801bcdfe59f35ba92645e51fc3ad",
        736254554,
    ),
}
# Small JSON configs of the release, not stored as LFS files (no published checksum).
PLAIN_FILES: dict[str, str] = {
    "Wan2.2-Fun-5B-Control/config.json": f"{WAN}/config.json",
    "Wan2.2-Fun-5B-Control/google/umt5-xxl/special_tokens_map.json": f"{WAN}/google/umt5-xxl/special_tokens_map.json",
    "Wan2.2-Fun-5B-Control/google/umt5-xxl/tokenizer_config.json": f"{WAN}/google/umt5-xxl/tokenizer_config.json",
}
MANO_FILES = {"LEFT": "mano/mano/MANO_LEFT.pkl", "RIGHT": "mano/mano/MANO_RIGHT.pkl"}
CAPTION_EMBED = "cache/caption_embed.pt"
# Links in the ACE checkout: upstream resolves these relative to its own root.
LINKS = {"ckpt": ".", "cache": "cache"}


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
    bad += [name for name in [*PLAIN_FILES, *MANO_FILES.values(), CAPTION_EMBED] if not (models / name).is_file()]
    bad += [
        f"{SOURCE.name}/{link}"
        for link, target in LINKS.items()
        if (SOURCE / link).resolve() != (models / target).resolve()
    ]
    return bad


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


def link_into_source(models: Path) -> None:
    """Point the ACE checkout's `ckpt` and `cache` at the model folder (upstream hard-codes both paths)."""
    for link, target in LINKS.items():
        path = SOURCE / link
        if path.is_symlink() or path.exists():
            if path.resolve() == (models / target).resolve():
                continue
            if path.is_symlink():
                path.unlink()
            else:
                raise FileExistsError(f"{path} exists and is not a link to {models / target}; move it away")
        (models / target).mkdir(parents=True, exist_ok=True)
        path.symlink_to((models / target).resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", type=Path, default=REPO / "data/models/ace", help="the model folder to fill")
    parser.add_argument("--mano-source", type=Path, required=True, help="folder with MANO_LEFT.pkl and MANO_RIGHT.pkl")
    parser.add_argument(
        "--python", type=Path, default=REPO / "data/envs/ace/bin/python", help="python of the ACE env (setup_env.sh)"
    )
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
    for name, url in PLAIN_FILES.items():
        if not (models / name).is_file():
            print(f"==> Downloading {name}...")
            download(url, models / name, None)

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

    link_into_source(models)
    if not (models / CAPTION_EMBED).is_file():
        if not args.python.is_file():
            raise FileNotFoundError(f"{args.python}: build the ACE env first (setup_env.sh) to compute {CAPTION_EMBED}")
        print("==> Computing the caption embedding on the CPU (loads the 11 GB text encoder once)...")
        env = {"PYTHONNOUSERSITE": "1", "PATH": "/usr/bin:/bin", "HOME": str(models / "cache")}
        subprocess.run(
            [str(args.python), str(SOURCE / "scripts/precompute_caption.py"), "--device", "cpu"], check=True, env=env
        )
    bad = verify_models(models)
    if bad:
        raise RuntimeError(f"ACE model folder incomplete: {bad}")
    print(f"==> ACE-Ego-Hand models ready at {models}")


if __name__ == "__main__":
    main()
