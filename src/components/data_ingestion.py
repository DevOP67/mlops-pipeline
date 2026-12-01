"""Data ingestion -- the stage the README always advertised but which was a
0-byte file until now.

Returns pandas, not numpy: the DataFrame carries feature names, which is what
the dynamic API schema and sklearn's ``feature_names_in_`` both rely on.
"""

import glob
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.text import slugify

logger = get_logger(__name__)

SKLEARN_DATASETS = {"iris", "wine", "breast_cancer", "digits", "diabetes"}


@dataclass(frozen=True)
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    feature_names: list[str]
    target_name: str
    class_labels: list[str] | None
    source_uri: str
    n_rows: int
    metadata: dict[str, Any] = field(default_factory=dict)


class DataSourceError(ValueError):
    pass


def _read_sklearn(cfg: dict):
    name = cfg["source"].get("dataset", "iris")
    if name not in SKLEARN_DATASETS:
        raise DataSourceError(f"Unknown sklearn dataset {name!r}; expected one of {sorted(SKLEARN_DATASETS)}")

    import sklearn.datasets as skd

    bunch = getattr(skd, "load_" + name)(as_frame=True)
    # `or []` would raise here: target_names is a numpy array, and arrays have
    # no unambiguous truth value.
    raw_labels = getattr(bunch, "target_names", None)
    labels = [str(x) for x in raw_labels] if raw_labels is not None and len(raw_labels) else None
    return bunch.data.copy(), bunch.target.copy(), labels, "sklearn:" + name


def _resolve_paths(spec: str | list[str]) -> list[str]:
    """A path, a glob, or a list of either -> a sorted, de-duplicated file list.

    Sorted so concatenation order (and therefore any seeded sampling downstream)
    is deterministic across machines.
    """
    patterns = [spec] if isinstance(spec, str) else list(spec)
    resolved: list[str] = []
    for pattern in patterns:
        if glob.has_magic(pattern):
            matches = sorted(glob.glob(pattern))
            if not matches:
                raise DataSourceError(f"Data file not found: no files match {pattern!r}")
            resolved.extend(matches)
        else:
            if not os.path.exists(pattern):
                raise DataSourceError(f"Data file not found: {pattern}")
            resolved.append(pattern)
    return list(dict.fromkeys(resolved))


def _read_tabular(cfg: dict):
    source = cfg["source"]
    spec = source.get("path")
    if not spec:
        raise DataSourceError("data.source.path is required for csv/parquet sources")

    paths = _resolve_paths(spec)
    options = source.get("options") or {}
    reader = pd.read_parquet if source["type"] == "parquet" else pd.read_csv
    frames = [reader(p, **options) for p in paths]
    frame = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    uri = "file:" + (paths[0] if len(paths) == 1 else f"{spec} ({len(paths)} files)")
    return frame, None, None, uri


def _normalize_columns(frame: pd.DataFrame, mode: str | None) -> pd.DataFrame:
    if not mode:
        return frame
    if mode == "strip":
        renamed = [str(c).strip() for c in frame.columns]
    elif mode == "slug":
        renamed = [slugify(c) for c in frame.columns]
    else:
        raise DataSourceError(f"data.normalize_column_names must be 'strip' or 'slug', got {mode!r}")

    seen: dict[str, str] = {}
    for original, new in zip(frame.columns, renamed):
        if new in seen:
            raise DataSourceError(
                f"Column name normalization collides: {seen[new]!r} and {original!r} both become {new!r}. "
                "Drop one of them via data.drop_columns (applied after normalization)."
            )
        seen[new] = original
    return frame.set_axis(renamed, axis=1)


def _apply_target_map(target: pd.Series, mapping: dict) -> pd.Series:
    """Relabel classes. Keys are matched after str() + strip(), so labels with
    stray whitespace or odd encodings can be addressed from YAML."""
    cleaned = target.astype(str).str.strip()
    lookup = {str(k).strip(): v for k, v in mapping.items()}
    return cleaned.map(lambda v: lookup.get(v, v))


# Extension seam: adding S3 or a database means registering one function here.
# No changes to DataIngestion, to Preprocessor, or to the pipeline.
_READERS: dict[str, Callable[[dict], tuple]] = {
    "sklearn": _read_sklearn,
    "csv": _read_tabular,
    "parquet": _read_tabular,
}


class DataIngestion:
    def __init__(self, config: Any) -> None:
        self.cfg = config.data if hasattr(config, "data") else config["data"]

    def load(self) -> Dataset:
        source_type = self.cfg["source"]["type"]
        reader = _READERS.get(source_type)
        if reader is None:
            raise DataSourceError(f"Unsupported data source {source_type!r}; known: {sorted(_READERS)}")

        logger.info("Ingesting data from source type %r", source_type)
        frame, target, labels, uri = reader(self.cfg)
        raw_rows = len(frame)

        # Order: normalize -> rename -> drop, so rename/drop keys are written
        # against the normalized names when normalization is on.
        frame = _normalize_columns(frame, self.cfg.get("normalize_column_names"))

        rename = self.cfg.get("rename_columns") or {}
        if rename:
            frame = frame.rename(columns=rename)

        drop = [c for c in (self.cfg.get("drop_columns") or []) if c in frame.columns]
        if drop:
            frame = frame.drop(columns=drop)

        target_name = self.cfg.get("target", "target")
        if target is None:
            if target_name not in frame.columns:
                raise DataSourceError(f"Target column {target_name!r} not present. Columns: {list(frame.columns)}")
            target = frame[target_name]
            frame = frame.drop(columns=[target_name])

        selected = self.cfg.get("features")
        if selected:
            missing = [c for c in selected if c not in frame.columns]
            if missing:
                raise DataSourceError(f"Configured features not found: {missing}")
            frame = frame[selected]

        target_map = self.cfg.get("target_map") or {}
        if target_map:
            target = _apply_target_map(target, target_map)
            # A None value in the map means "drop this class entirely".
            keep = target.notna()
            frame, target = frame[keep], target[keep]

        if self.cfg.get("replace_inf"):
            numeric = frame.select_dtypes(include="number").columns
            frame = frame.copy()
            frame[numeric] = frame[numeric].replace([np.inf, -np.inf], np.nan)

        if self.cfg.get("dropna"):
            keep = frame.notna().all(axis=1)
            frame, target = frame[keep], target[keep]

        if self.cfg.get("drop_duplicates"):
            # Duplicates are judged on features AND label: identical features
            # with different labels are label noise, which is information.
            keep = ~pd.concat([frame, target.rename("__target__")], axis=1).duplicated()
            frame, target = frame[keep], target[keep]

        if self.cfg.get("class_labels"):
            labels = [str(x) for x in self.cfg["class_labels"]]

        dropped = raw_rows - len(frame)
        logger.info(
            "Ingested %d rows x %d features from %s (%d rows removed by cleaning)",
            len(frame),
            frame.shape[1],
            uri,
            dropped,
        )
        return Dataset(
            X=frame.reset_index(drop=True),
            y=pd.Series(target).reset_index(drop=True).rename(target_name),
            feature_names=list(frame.columns),
            target_name=target_name,
            class_labels=labels,
            source_uri=uri,
            n_rows=len(frame),
        )


def load_dataset(config: Any) -> Dataset:
    return DataIngestion(config).load()
