#!/usr/bin/env python3
"""Build an isolated SamePath package from an installed SGLang 0.5.21."""

import argparse
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = "0.5.21"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_sglang():
    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        raise ValueError(f"install sglang=={VERSION} first")
    source = Path(spec.origin).resolve().parent
    try:
        dist = importlib.metadata.distribution("sglang")
    except importlib.metadata.PackageNotFoundError:
        # A source checkout has no installed distribution metadata.
        return source
    if dist.locate_file("sglang").resolve() == source and dist.version != VERSION:
        raise ValueError(f"expected sglang=={VERSION}, found {dist.version}")
    return source


def check(source, manifest):
    if manifest["upstream"] != f"SGLang v{VERSION}" or source.name != "sglang":
        raise ValueError("unexpected SGLang source or manifest version")
    overlay = HERE / "overlay"
    files = manifest["files"]
    inventory = set()
    for path in overlay.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symlink in overlay: {path}")
        if path.is_file() and "__pycache__" not in path.parts:
            inventory.add(path.relative_to(overlay).as_posix())
    if inventory != set(files):
        raise ValueError(f"overlay inventory mismatch: {sorted(inventory ^ set(files))[:5]}")
    expected = dict(manifest["base_checks"])
    for rel, entry in files.items():
        if sha256(overlay / rel) != entry["sha256"]:
            raise ValueError(f"overlay checksum mismatch: {rel}")
        expected[rel] = entry["upstream"]
    for rel, digest in expected.items():
        path = source.parent / rel
        if not rel.startswith("sglang/") or ".." in Path(rel).parts or not path.resolve().is_relative_to(source):
            raise ValueError(f"invalid package path: {rel}")
        if digest is None:
            if os.path.lexists(path):
                raise FileExistsError(f"new file already present in SGLang: {rel}")
        elif not path.is_file() or sha256(path) != digest:
            raise ValueError(f"SGLang {VERSION} source mismatch: {rel}")


def publish(staging, target):
    """Linux renameat2 with RENAME_NOREPLACE also protects concurrent installers."""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    if rename(-100, os.fsencode(staging), -100, os.fsencode(target), 1):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))


def install(source, target):
    source = source.resolve()
    if target.is_symlink():
        raise ValueError("use a new directory, not a symlink")
    target = target.resolve()
    for root in (source, HERE / "overlay"):
        if target.is_relative_to(root) or root.is_relative_to(target):
            raise ValueError(f"build target overlaps {root}")
    if target.exists():
        raise FileExistsError(f"{target} exists. Choose another --target.")
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    check(source, manifest)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".samepath-", dir=target.parent) as tmp:
        staging = Path(tmp) / "build"
        shutil.copytree(source, staging / "sglang", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
        check(staging / "sglang", manifest)
        for rel, entry in manifest["files"].items():
            dest = staging / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE / "overlay" / rel, dest)
            if sha256(dest) != entry["sha256"]:
                raise ValueError(f"build checksum mismatch: {rel}")
        publish(staging, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=HERE / "build")
    args = parser.parse_args()
    try:
        target = install(find_sglang(), args.target)
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"installation failed: {exc}")
    import shlex
    print(f"SamePath on SGLang {VERSION} is ready.\nexport PYTHONPATH={shlex.quote(str(target))}")


if __name__ == "__main__":
    main()
