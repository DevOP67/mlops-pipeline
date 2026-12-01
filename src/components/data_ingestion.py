"""Data ingestion -- the stage the README always advertised but which was a
0-byte file until now.

Returns pandas, not numpy: the DataFrame carries feature names, which is what
the dynamic API schema and sklearn's ``feature_names_in_`` both rely on.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from src.utils.logger import get_logger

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


def _read_tabular(cfg: dict):
    source = cfg["source"]
    path = source.get("path")
    if not path:
        raise DataSourceError("data.source.path is required for csv/parquet sources")
    if not os.path.exists(path):
        raise DataSourceError(f"Data file not found: {path}")

    options = source.get("options") or {}
    reader = pd.read_parquet if source["type"] == "parquet" else pd.read_csv
    return reader(path, **options), None, None, "file:" + str(path)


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

        if self.cfg.get("dropna"):
            keep = frame.notna().all(axis=1)
            frame, target = frame[keep], target[keep]

        if self.cfg.get("class_labels"):
            labels = [str(x) for x in self.cfg["class_labels"]]

        logger.info("Ingested %d rows x %d features from %s", len(frame), frame.shape[1], uri)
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
