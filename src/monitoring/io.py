"""Loading the two sides of a drift comparison.

Kept separate from ``drift.py`` so it has no Evidently import: the dashboard and
tests can read prediction logs without the monitoring extra installed.
"""

import json
import os
from pathlib import Path

import pandas as pd

from src.utils.text import slugify

# Columns the training pipeline adds to reference.parquet (see train_pipeline).
REFERENCE_LABEL = "__label__"
REFERENCE_PREDICTION = "__prediction__"


class DriftInputError(ValueError):
    pass


def read_prediction_log(path: str | os.PathLike) -> pd.DataFrame:
    """JSONL written by the API (``PREDICTION_LOG_PATH``) -> one row per prediction.

    Feature columns come from each record's ``features``; the predicted label is
    kept in ``__prediction__`` so prediction drift can be compared too. Blank and
    non-prediction lines are skipped; a malformed line is an error, with its number.
    """
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DriftInputError(f"{path}:{lineno} is not valid JSON: {exc}") from exc
            if record.get("event", "prediction") != "prediction" or "features" not in record:
                continue
            row = dict(record["features"])
            row[REFERENCE_PREDICTION] = str(record.get("label", record.get("prediction")))
            rows.append(row)
    if not rows:
        raise DriftInputError(f"No prediction records found in {path}")
    return pd.DataFrame(rows)


def read_current(path: str | os.PathLike, normalize: str | None = None) -> pd.DataFrame:
    """Current traffic: .jsonl prediction log, .csv or .parquet.

    ``normalize="slug"`` applies the same column normalization as training, so a
    raw CIC-IDS CSV export can be compared directly.
    """
    suffix = Path(path).suffix.lower()
    if not Path(path).exists():
        raise DriftInputError(f"Current data not found: {path}")
    if suffix in (".jsonl", ".ndjson", ".log"):
        frame = read_prediction_log(path)
    elif suffix == ".parquet":
        frame = pd.read_parquet(path)
    elif suffix == ".csv":
        frame = pd.read_csv(path, encoding_errors="replace", low_memory=False)
    else:
        raise DriftInputError(f"Unsupported current-data format {suffix!r}; use .jsonl, .csv or .parquet")

    if normalize == "slug":
        frame = frame.rename(columns={c: slugify(c) for c in frame.columns if not str(c).startswith("__")})
    elif normalize == "strip":
        frame = frame.rename(columns=lambda c: str(c).strip())
    return frame


def read_reference(path: str | os.PathLike) -> pd.DataFrame:
    if not Path(path).exists():
        raise DriftInputError(
            f"Reference sample not found: {path}. It is written by the training pipeline "
            "(artifacts/reference.parquet) and shipped in the model release bundle."
        )
    return pd.read_parquet(path)


def align(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str] | None = None) -> list[str]:
    """Feature columns to compare: the reference's features present in current."""
    features = [c for c in reference.columns if not str(c).startswith("__")]
    if columns:
        unknown = [c for c in columns if c not in features]
        if unknown:
            raise DriftInputError(f"Requested columns not in the reference sample: {unknown}")
        features = list(columns)
    shared = [c for c in features if c in current.columns]
    if not shared:
        raise DriftInputError(
            "No feature columns in common between reference and current data. "
            f"Reference has e.g. {features[:5]}; current has e.g. {list(current.columns)[:5]}"
        )
    return shared
