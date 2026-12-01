#!/usr/bin/env python3
"""Bundle a trained model for an out-of-band release (see docs/adr/0004).

Run after training on the full dataset::

    python scripts/package_model.py --tag model-20261201

Produces ``dist/<tag>.tar.gz`` and rewrites ``model.lock.json``, which pins the
release asset's URL and sha256. Then publish the asset::

    gh release create model-20261201 dist/model-20261201.tar.gz --title ... --notes-file artifacts/metrics.json

and open a PR with the new ``model.lock.json`` -- or let the Retrain workflow do
that after its metric gate. The Docker build fetches exactly the asset the lock
names and refuses any other bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

REQUIRED = ["models/model.pkl", "models/metadata.json", "metrics.json"]
OPTIONAL = ["confusion_matrix.json", "reference.parquet", "runs.json"]
DEFAULT_URL = "https://github.com/{repo}/releases/download/{tag}/{asset}"
_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def detect_repo() -> str | None:
    """owner/name from the origin remote (https or ssh form)."""
    url = _git("remote", "get-url", "origin") or ""
    match = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$", url)
    return match.group(1) if match else None


def export_runs(experiment: str, limit: int = 50) -> list[dict] | None:
    """Snapshot of recent MLflow runs for the dashboard's Experiments page when no
    tracking server is reachable (i.e. in the deployed dashboard)."""
    try:
        from mlflow.tracking import MlflowClient
    except ImportError:
        return None
    try:
        client = MlflowClient()
        exp = client.get_experiment_by_name(experiment)
        if exp is None:
            return None
        runs = client.search_runs([exp.experiment_id], max_results=limit, order_by=["attributes.start_time DESC"])
    except Exception as exc:  # noqa: BLE001 - a snapshot is a bonus, never a blocker
        print(f"warning: could not export MLflow runs: {exc}", file=sys.stderr)
        return None
    return [
        {
            "run_id": r.info.run_id,
            "start_time": r.info.start_time,
            "status": r.info.status,
            "params": dict(r.data.params),
            "metrics": dict(r.data.metrics),
        }
        for r in runs
    ]


def build(artifacts: Path, out_dir: Path, tag: str, url: str, runs: list[dict] | None) -> tuple[Path, dict]:
    missing = [f for f in REQUIRED if not (artifacts / f).exists()]
    if missing:
        raise SystemExit(f"Missing required artifacts under {artifacts}: {missing}. Train first.")

    if runs is not None:
        (artifacts / "runs.json").write_text(json.dumps(runs, indent=2, default=str), encoding="utf-8")

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = out_dir / f"{tag}.tar.gz"
    included = [f for f in REQUIRED + OPTIONAL if (artifacts / f).exists()]
    with tarfile.open(bundle, "w:gz") as tar:
        for rel in included:
            tar.add(artifacts / rel, arcname=rel, recursive=False)

    metadata = json.loads((artifacts / "models/metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    lock = {
        "lock_version": 1,
        "tag": tag,
        "url": url,
        "sha256": sha256_file(bundle),
        "size_bytes": bundle.stat().st_size,
        "files": included,
        "model_name": metadata.get("model_name"),
        "classes": (metadata.get("target") or {}).get("classes"),
        "primary_metric": metrics.get("primary_metric"),
        "primary_value": metrics.get("primary_value"),
        "n_test": metrics.get("n_test"),
        "trained_at": metadata.get("created_at"),
        "git_sha": metadata.get("git_sha"),
        "packaged_at": datetime.now(timezone.utc).isoformat(),
    }
    return bundle, lock


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", required=True, help="Release tag, e.g. model-20261201")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("dist"))
    parser.add_argument("--lock", type=Path, default=Path("model.lock.json"))
    parser.add_argument("--repo", default=None, help="owner/name; default: parsed from the origin remote")
    parser.add_argument("--url", default=None, help="Explicit asset URL (overrides the GitHub release URL)")
    parser.add_argument("--experiment", default=None, help="MLflow experiment to snapshot into runs.json")
    parser.add_argument("--no-runs", action="store_true", help="Do not export an MLflow runs snapshot")
    args = parser.parse_args(argv)

    if not _TAG_RE.match(args.tag):
        parser.error(f"--tag {args.tag!r} must be alphanumerics, dots, dashes or underscores")

    url = args.url
    if url is None:
        repo = args.repo or detect_repo()
        if not repo:
            parser.error("Could not detect owner/name from git; pass --repo or --url")
        url = DEFAULT_URL.format(repo=repo, tag=args.tag, asset=f"{args.tag}.tar.gz")

    runs = None
    if not args.no_runs:
        experiment = args.experiment
        if experiment is None:
            try:
                sys.path.insert(0, os.getcwd())
                from src.config import load_config

                experiment = load_config().get("experiment.name")
            except Exception:  # noqa: BLE001
                experiment = None
        runs = export_runs(experiment) if experiment else None

    bundle, lock = build(args.artifacts, args.out, args.tag, url, runs)
    args.lock.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")

    print(f"Bundle : {bundle} ({lock['size_bytes']:,} bytes)")
    print(f"sha256 : {lock['sha256']}")
    print(f"Lock   : {args.lock} -> {url}")
    print(f"Metric : {lock['primary_metric']}={lock['primary_value']}")
    print()
    print("Next:")
    print(
        f"  gh release create {args.tag} {bundle.as_posix()} --title '{args.tag}' --notes-file artifacts/metrics.json"
    )
    print(f"  then run the Retrain workflow with release_tag={args.tag} (it gates and opens the promotion PR)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
