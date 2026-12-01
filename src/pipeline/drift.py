"""Data-drift report: training reference vs. current traffic (Evidently).

    mlops-drift --current predictions.jsonl
    mlops-drift --current todays_flows.csv --reference artifacts/reference.parquet --out reports/

Writes ``drift_<UTC timestamp>.html`` (the full Evidently report) and a ``.json``
summary next to it. Exit codes: 0 no drift beyond the threshold, 1 drift share
above ``monitoring.drift.max_drift_share``, 2 bad input.

The exit code is the integration point: anything (a cron, a CI job, a person)
can run this and act on the result. Deciding to retrain stays a human decision;
see docs/adr/0003 -- nothing here promotes or deploys.

Evidently is imported lazily and only here: it is the ``monitor`` extra, never a
serving dependency.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence

import pandas as pd

from src.config import load_config
from src.monitoring.io import DriftInputError, align, read_current, read_reference
from src.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_DRIFT = 1
EXIT_BAD_INPUT = 2


@dataclass
class DriftSummary:
    drift_detected: bool
    drift_share: float
    max_drift_share: float
    n_columns: int
    n_drifted: int
    drifted_columns: list[str]
    column_scores: dict[str, float]
    n_reference: int
    n_current: int
    method: str = "evidently.DataDriftPreset"
    html_path: str | None = None
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_snapshot(snapshot_dict: dict, columns: list[str]) -> tuple[int, dict[str, float], dict[str, bool]]:
    """Pull per-column drift verdicts out of an Evidently 0.7 snapshot.

    Each metric record carries a structured ``config`` (verified against 0.7.23)::

        {"config": {"type": "evidently:metric_v2:ValueDrift", "column": "a",
                    "method": "K-S p_value", "threshold": 0.05}, "value": 5.8e-205}

    Read from ``config``, never by parsing the display name: column names can
    contain commas and '='. Whether a column drifted depends on the method --
    p-value tests drift when the score is BELOW the threshold, distance metrics
    (Wasserstein, Jensen-Shannon, PSI) when it is AT OR ABOVE it.

    The drifted count is recomputed from the per-column verdicts rather than
    taken from ``DriftedColumnsCount``, so it always agrees with
    ``drifted_columns`` and only covers the requested columns.
    """
    scores: dict[str, float] = {}
    drifted: dict[str, bool] = {}
    for metric in snapshot_dict.get("metrics", []):
        config = metric.get("config") or {}
        if not str(config.get("type", "")).endswith(":ValueDrift"):
            continue
        column, value, threshold = config.get("column"), metric.get("value"), config.get("threshold")
        if column not in columns or not isinstance(value, (int, float)) or threshold is None:
            continue
        # Evidently hands back numpy scalars; coerce at the boundary so the
        # summary is plain JSON (json.dump rejects numpy.bool_).
        score, limit = float(value), float(threshold)
        scores[column] = score
        is_p_value = "p_value" in str(config.get("method", "")).lower()
        drifted[column] = bool(score < limit if is_p_value else score >= limit)
    return int(sum(drifted.values())), scores, drifted


def run_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str] | None = None,
    max_drift_share: float = 0.3,
    out_dir: str | None = None,
) -> DriftSummary:
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise DriftInputError(
            'Evidently is not installed. Install the monitoring extra: pip install -e ".[monitor]"'
        ) from exc

    features = align(reference, current, columns)
    ref = reference[features].apply(pd.to_numeric, errors="coerce")
    cur = current[features].apply(pd.to_numeric, errors="coerce")

    logger.info("Drift check on %d columns: %d reference rows vs %d current rows", len(features), len(ref), len(cur))
    snapshot = Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref)
    n_drifted, scores, drifted = _parse_snapshot(snapshot.dict(), features)

    share = float(n_drifted / len(features)) if features else 0.0
    summary = DriftSummary(
        drift_detected=bool(share > max_drift_share),
        drift_share=round(share, 6),
        max_drift_share=max_drift_share,
        n_columns=len(features),
        n_drifted=n_drifted,
        drifted_columns=sorted(c for c, d in drifted.items() if d),
        column_scores={k: round(v, 6) for k, v in scores.items()},
        n_reference=len(ref),
        n_current=len(cur),
    )

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        html = os.path.join(out_dir, f"drift_{stamp}.html")
        snapshot.save_html(html)
        summary.html_path = html
        with open(os.path.join(out_dir, f"drift_{stamp}.json"), "w", encoding="utf-8") as fh:
            json.dump(summary.to_dict(), fh, indent=2)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare current traffic against the training reference sample.")
    parser.add_argument("--current", required=True, help="Prediction log (.jsonl), .csv or .parquet")
    parser.add_argument("--reference", default=None, help="Default: monitoring.drift.reference_path from config")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default="reports", help="Directory for the HTML report and JSON summary")
    parser.add_argument("--max-drift-share", type=float, default=None)
    parser.add_argument("--columns", nargs="*", default=None, help="Subset of feature columns to compare")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    configure_logging(config.get("logging.level"), config.get("logging.format"))
    reference_path = args.reference or config.get("monitoring.drift.reference_path", "artifacts/reference.parquet")
    threshold = (
        args.max_drift_share
        if args.max_drift_share is not None
        else float(config.get("monitoring.drift.max_drift_share", 0.3))
    )

    try:
        reference = read_reference(reference_path)
        current = read_current(args.current, normalize=config.get("data.normalize_column_names"))
        summary = run_drift(reference, current, args.columns, threshold, args.out)
    except DriftInputError as exc:
        print(f"FAIL: {exc}")
        return EXIT_BAD_INPUT

    verdict = "DRIFT" if summary.drift_detected else "OK"
    print(
        f"{verdict}: {summary.n_drifted}/{summary.n_columns} columns drifted "
        f"(share {summary.drift_share:.3f}, max {threshold:.3f})"
    )
    if summary.drifted_columns:
        print("Drifted: " + ", ".join(summary.drifted_columns))
    if summary.html_path:
        print(f"Report : {summary.html_path}")
    return EXIT_DRIFT if summary.drift_detected else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
