"""Helpers every job env shares: pinned-source checks, checksummed downloads, cross-env constants.

Imports nothing beyond the standard library, so a job running in any env imports it by path (the envs share no
package): `sys.path.insert(0, <backends/envs>)` then `from common import ...`.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ENVS = Path(__file__).resolve().parent


def check_source(path: Path, revision: str, name: str, allow_untracked: bool = False) -> None:
    """Refuse to run unless `path` is a git checkout at `revision` with no modified tracked files.

    Untracked files are allowed when a setup script puts links into the checkout (ACE, Dyn-HaMR).
    """
    status = ["git", "-C", str(path), "status", "--porcelain"]
    if allow_untracked:
        status.append("--untracked-files=no")
    try:
        head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(status, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"Cannot check the {name} source: {path} must be a git checkout and git on the PATH"
        ) from error
    if head != revision or changes:
        raise ValueError(f"{name} source must be the unmodified revision {revision}: git submodule update --init")


def check_installed_revision(env_dir: Path, revision: str, name: str) -> None:
    """The envs that install upstream as a package run that installed copy, not the checkout: its setup script
    records the checkout revision it installed from in `<env>/source-revision`, which must match the pin too."""
    stamp = env_dir / "source-revision"
    installed = stamp.read_text().strip() if stamp.is_file() else None
    if installed != revision:
        raise ValueError(
            f"{name} env at {env_dir} was built from revision {installed}, the pin is {revision}: rebuild it "
            "(setup_env.sh)"
        )


def constant_of(env: str, module_name: str, name: str):
    """A constant of another env's module (its stage recipe or source pin), imported by path. Every env folder
    has its own download_models.py and stage.py: this env's are kept out of the way while the other loads."""
    shadowed = {key: sys.modules.pop(key) for key in ("download_models", "stage") if key in sys.modules}
    sys.path.insert(0, str(ENVS / env))
    try:
        spec = importlib.util.spec_from_file_location(f"{env}_{module_name}", ENVS / env / f"{module_name}.py")
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return getattr(module, name)
    finally:
        sys.path.remove(str(ENVS / env))
        for key in ("download_models", "stage"):
            sys.modules.pop(key, None)
        sys.modules.update(shadowed)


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


def write_manifest(models: Path, manifest: dict) -> None:
    (models / "manifest.json").write_text(json.dumps(manifest, indent=2))


def stamp(models: Path, name: str, files: dict, source_revision: str) -> None:
    """Record a verified file (its hash, size and mtime) in manifest.json, so it is not hashed again."""
    manifest = read_manifest(models)
    stat = (models / name).stat()
    manifest.setdefault("files", {})[name] = dict(
        sha256=files[name][1], size=stat.st_size, mtime_ns=stat.st_mtime_ns, url=files[name][0]
    )
    manifest["source_revision"] = source_revision
    write_manifest(models, manifest)


def verify_file(models: Path, name: str, files: dict, source_revision: str) -> bool:
    """Whether models/<name> is the pinned file: by its stamp when the file is unchanged, else by hashing it."""
    path = models / name
    if not path.is_file():
        return False
    stat = path.stat()
    entry = read_manifest(models).get("files", {}).get(name, {})
    if (
        entry.get("sha256") == files[name][1]
        and entry.get("size") == stat.st_size
        and entry.get("mtime_ns") == stat.st_mtime_ns
    ):
        return True
    if sha256(path) != files[name][1]:
        return False
    stamp(models, name, files, source_revision)
    return True


def download(url: str, target: Path, digest: str | None) -> None:
    """Fetch `url` to `target` with curl (resumable); a file whose checksum differs is discarded."""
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
