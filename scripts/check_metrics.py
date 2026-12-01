#!/usr/bin/env python3
"""Metric gate for the retraining pipeline.

Reads the metrics file written by ``src.pipeline.train_pipeline`` and compares
the primary metric against a floor. Exits ``0`` when the model clears the bar
and ``1`` when it does not, so a CI step that calls this script actually blocks
promotion instead of merely printing a sad face.

Expected file contract (``artifacts/metrics.json``)::

    {
      "primary_metric": "f1_macro",
      "primary_value": 0.97,
      "metrics": {"accuracy": 0.97, "f1_macro": 0.97, ...}
    }

Usage::

    python scripts/check_metrics.py --min 0.90
    python scripts/check_metrics.py --metrics artifacts/metrics.json --metric accuracy --min 0.95
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

DEFAULT_METRICS_PATH = Path("artifacts/metrics.json")
DEFAULT_MIN = 0.90

EXIT_OK = 0
EXIT_BELOW_THRESHOLD = 1
EXIT_BAD_INPUT = 2


class MetricGateError(Exception):
    """Raised when the metrics file is missing, malformed or lacks the metric."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="check_metrics.py",
        description="Fail the build when the trained model's primary metric is below a threshold.",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help=f"Path to the metrics JSON file (default: {DEFAULT_METRICS_PATH}).",
    )
    parser.add_argument(
        "--min",
        dest="minimum",
        type=float,
        default=DEFAULT_MIN,
        help=f"Minimum acceptable metric value, inclusive (default: {DEFAULT_MIN}).",
    )
    parser.add_argument(
        "--metric",
        default=None,
        help="Metric name to check. Defaults to the file's 'primary_metric'.",
    )
    parser.add_argument(
        "--must-beat",
        dest="must_beat",
        type=float,
        default=None,
        help="Also require value >= this (e.g. the production model's value from model.lock.json).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="Allowed shortfall against --must-beat, to absorb evaluation noise (default: 0).",
    )
    return parser.parse_args(argv)


def load_metrics(path: Path) -> dict[str, Any]:
    """Load and minimally validate the metrics document."""
    if not path.exists():
        raise MetricGateError(
            f"FAIL: metrics file not found at '{path}'.\n"
            "       Run the training pipeline first: python -m src.pipeline.train_pipeline"
        )

    try:
        with path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
    except json.JSONDecodeError as exc:
        raise MetricGateError(f"FAIL: '{path}' is not valid JSON: {exc}") from exc

    if not isinstance(document, dict):
        raise MetricGateError(f"FAIL: '{path}' must contain a JSON object, got {type(document).__name__}.")

    return document


def resolve_metric(document: dict[str, Any], requested: str | None) -> tuple[str, float]:
    """Return the (name, value) pair to gate on."""
    metrics = document.get("metrics")
    metrics = metrics if isinstance(metrics, dict) else {}

    name = requested or document.get("primary_metric")
    if not name:
        raise MetricGateError(
            "FAIL: no metric to check. The metrics file has no 'primary_metric' and no --metric was supplied."
        )

    if requested is None and "primary_value" in document:
        raw = document["primary_value"]
    elif name in metrics:
        raw = metrics[name]
    else:
        available = ", ".join(sorted(metrics)) or "<none>"
        raise MetricGateError(f"FAIL: metric '{name}' is not present in the metrics file. Available: {available}")

    try:
        return str(name), float(raw)
    except (TypeError, ValueError) as exc:
        raise MetricGateError(f"FAIL: metric '{name}' has non-numeric value {raw!r}.") from exc


def emit_github_outputs(**values: Any) -> None:
    """Best-effort write of step outputs when running inside GitHub Actions."""
    output_file = os.environ.get("GITHUB_OUTPUT")
    if not output_file:
        return
    try:
        with open(output_file, "a", encoding="utf-8") as handle:
            for key, value in values.items():
                handle.write(f"{key}={value}\n")
    except OSError as exc:  # pragma: no cover - environment specific
        print(f"warning: could not write GITHUB_OUTPUT: {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        document = load_metrics(args.metrics)
        name, value = resolve_metric(document, args.metric)
    except MetricGateError as exc:
        print(exc, file=sys.stderr)
        return EXIT_BAD_INPUT

    meets_floor = value >= args.minimum
    beats_current = args.must_beat is None or value >= args.must_beat - args.tolerance
    passed = meets_floor and beats_current

    print(f"Metrics file : {args.metrics}")
    print(f"Metric       : {name}")
    print(f"Value        : {value:.6f}")
    print(f"Threshold    : {args.minimum:.6f}")
    if args.must_beat is not None:
        print(f"Must beat    : {args.must_beat:.6f} (tolerance {args.tolerance:.6f})")

    other = document.get("metrics")
    if isinstance(other, dict) and other:
        rendered = ", ".join(f"{key}={other[key]}" for key in sorted(other))
        print(f"All metrics  : {rendered}")

    emit_github_outputs(
        primary_metric=name,
        primary_value=f"{value:.6f}",
        threshold=f"{args.minimum:.6f}",
        passed=str(passed).lower(),
    )

    if passed:
        print(f"PASS: {name}={value:.6f} meets the minimum of {args.minimum:.6f}.")
        return EXIT_OK

    if not meets_floor:
        print(f"FAIL: {name}={value:.6f} is below the minimum of {args.minimum:.6f}. Blocking promotion.")
    else:
        print(
            f"FAIL: {name}={value:.6f} does not beat the current model's {args.must_beat:.6f} "
            f"(tolerance {args.tolerance:.6f}). Blocking promotion."
        )
    return EXIT_BELOW_THRESHOLD


if __name__ == "__main__":
    raise SystemExit(main())
