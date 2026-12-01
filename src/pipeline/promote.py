"""Model promotion CLI.

Exit codes are deliberate so CI can tell "the model was not good enough" apart
from "the job broke":

    0  promoted (or already correct)
    1  error
    2  gate rejected the candidate

First real job for this: ``IrisClassifier`` currently has ``staging`` and
``production`` aliases both pinned to version 3 while version 5 exists. They were
set by hand once and drifted.
"""

import argparse
import json
import os
import sys
from typing import Sequence

from src.components.model_registry import ModelRegistry
from src.config import load_config
from src.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


def _load_metrics(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload.get("metrics", payload)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Promote a registered model version to an alias.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--name", default=None, help="Registered model name (default: from config)")
    parser.add_argument("--version", default=None, help="Version to promote (default: latest)")
    parser.add_argument("--alias", default=None, help="Alias to move (default: registry.staging_alias)")
    parser.add_argument("--from-alias", default=None, help="Promote whatever @FROM points at")
    parser.add_argument("--metrics", default="artifacts/metrics.json")
    parser.add_argument("--min-metric", type=float, default=None)
    parser.add_argument("--metric", default=None)
    parser.add_argument("--status", action="store_true", help="Print the alias table and exit")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    configure_logging()
    config = load_config(args.config)
    registry_cfg = config.registry
    name = args.name or config.model.get("registered_name")
    tracking_uri = config.get("experiment.tracking_uri")

    try:
        registry = ModelRegistry(tracking_uri)
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not reach the model registry: %s", exc)
        return 1

    if args.status:
        for row in registry.describe(name):
            aliases = ", ".join(row["aliases"]) or "-"
            print(f"version {row['version']:>3}  aliases: {aliases}")
        return 0

    version = args.version
    if version is None and args.from_alias:
        source = registry.get_version_by_alias(name, args.from_alias)
        if source is None:
            logger.error("No version carries alias @%s", args.from_alias)
            return 1
        version = source.version
    if version is None:
        latest = registry.describe(name)
        if not latest:
            logger.error("No registered versions found for %r", name)
            return 1
        version = latest[-1]["version"]

    alias = args.alias or registry_cfg.get("staging_alias", "staging")

    gate = dict(registry_cfg.get("auto_promote", {}).get("gate", {}) or {})
    if args.min_metric is not None:
        gate["min_value"] = args.min_metric
    if args.metric:
        gate["metric"] = args.metric

    metrics = _load_metrics(args.metrics)

    if args.dry_run:
        decision = registry.evaluate_gate(name, gate, metrics)
        print(f"[dry-run] {name} v{version} -> @{alias}: {decision.reason}")
        return 0 if decision.promoted else 2

    decision = registry.promote(name, version, alias, gate=gate or None, candidate_metrics=metrics)
    print(f"{name} v{version} -> @{alias}: {decision.reason}")
    return 0 if decision.promoted else 2


if __name__ == "__main__":
    sys.exit(main())
