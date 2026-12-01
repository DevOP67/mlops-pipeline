#!/usr/bin/env python3
"""Fetch the model release named in ``model.lock.json``, verify it, extract it.

Runs at Docker BUILD time (never at container boot -- see ADR-0001/0004), and in
the Retrain workflow. Standard library only: it runs in the ``deps`` stage before
anything else is installed.

    python scripts/fetch_model.py                       # model.lock.json -> artifacts/
    python scripts/fetch_model.py --lock model.lock.json --dest artifacts

Exit codes: 0 ok, 1 checksum mismatch or bad bundle, 2 bad lock / download error.
A mismatch always fails: building an image from bytes nobody reviewed is the
failure this script exists to prevent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

REQUIRED = ("models/model.pkl", "models/metadata.json")


class FetchError(Exception):
    def __init__(self, message: str, code: int = 2) -> None:
        super().__init__(message)
        self.code = code


def load_lock(path: Path) -> dict:
    try:
        lock = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FetchError(f"Lock file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise FetchError(f"Lock file {path} is not valid JSON: {exc}") from exc
    for key in ("url", "sha256"):
        if not lock.get(key):
            raise FetchError(f"Lock file {path} has no {key!r}")
    if lock["url"].startswith("REPLACE"):
        raise FetchError(
            f"{path} is still the placeholder. Train, run scripts/package_model.py, and publish a release first "
            "(docs/deployment.md)."
        )
    return lock


def download(url: str, dest: Path) -> None:
    """https:// (optionally with GITHUB_TOKEN), file://, or a plain local path."""
    if "://" not in url:
        shutil.copyfile(url, dest)
        return
    if not url.startswith(("https://", "file://")):
        raise FetchError(f"Refusing non-https URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "mlops-pipeline-fetch"})
    token = os.getenv("GITHUB_TOKEN")
    if token and url.startswith("https://github.com/"):
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=120) as response, open(dest, "wb") as fh:  # noqa: S310
            shutil.copyfileobj(response, fh)
    except OSError as exc:
        raise FetchError(f"Download failed for {url}: {exc}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(bundle: Path, dest: Path) -> list[str]:
    """Extract regular files only, refusing absolute paths and '..' -- a tarball is
    untrusted input until proven otherwise (Python 3.11 has no extraction filter)."""
    names: list[str] = []
    with tarfile.open(bundle, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            p = PurePosixPath(m.name)
            if p.is_absolute() or ".." in p.parts or not m.isfile():
                raise FetchError(f"Unsafe member in bundle: {m.name!r}", code=1)
        dest.mkdir(parents=True, exist_ok=True)
        for m in members:
            target = dest / Path(*PurePosixPath(m.name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(m)
            if source is None:
                raise FetchError(f"Could not read {m.name!r} from bundle", code=1)
            with source, open(target, "wb") as out:
                shutil.copyfileobj(source, out)
            names.append(m.name)
    missing = [r for r in REQUIRED if r not in names]
    if missing:
        raise FetchError(f"Bundle is missing required files: {missing}", code=1)
    return names


def fetch(lock_path: Path, dest: Path) -> dict:
    lock = load_lock(lock_path)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "bundle.tar.gz"
        download(lock["url"], bundle)
        actual = sha256_file(bundle)
        if actual != lock["sha256"].lower():
            raise FetchError(f"sha256 mismatch for {lock['url']}: expected {lock['sha256']}, got {actual}", code=1)
        files = safe_extract(bundle, dest)
    return {"tag": lock.get("tag"), "files": files, "sha256": actual}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify the pinned model release.")
    parser.add_argument("--lock", type=Path, default=Path("model.lock.json"))
    parser.add_argument("--dest", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)
    try:
        result = fetch(args.lock, args.dest)
    except FetchError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return exc.code
    print(f"OK: {result['tag']} sha256={result['sha256']} -> {args.dest} ({len(result['files'])} files)")
    for name in result["files"]:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
