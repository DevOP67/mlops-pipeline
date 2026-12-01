"""Train/test splitting, plus the feature statistics that bound API validation.

Ingestion moved out to ``data_ingestion.py``; this stage now does one job.
``SplitData`` is a NamedTuple specifically so ``len(result) == 4`` and four-way
unpacking keep working for existing callers and tests.
"""

from typing import Any, NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.components.data_ingestion import Dataset, load_dataset
from src.model_metadata import FeatureSpec
from src.utils.logger import get_logger


class SplitData(NamedTuple):
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def cap_per_class(X: pd.DataFrame, y: pd.Series, cap: int, random_state: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Downsample every class to at most ``cap`` rows; smaller classes are kept whole.

    Applied to the TRAIN split only. Capping before the split would also reshape
    the test set's class mix, and precision measured on a rebalanced test set
    overstates how the model behaves on real, majority-benign traffic.
    """
    if cap <= 0:
        raise ValueError(f"train_max_per_class must be positive, got {cap}")
    keep = y.groupby(y, group_keys=False).apply(lambda s: s.sample(n=min(len(s), cap), random_state=random_state)).index
    keep = X.index.intersection(keep)
    return X.loc[keep], y.loc[keep]


class Preprocessor:
    def __init__(self, config: Any) -> None:
        self.config = config
        self.logger = get_logger(__name__)

    @property
    def _split_cfg(self) -> dict:
        data = self.config.data if hasattr(self.config, "data") else self.config["data"]
        return data.get("split", {})

    def process(self, dataset: Dataset | None = None) -> SplitData:
        if dataset is None:
            dataset = load_dataset(self.config)

        cfg = self._split_cfg
        test_size = cfg.get("test_size", 0.2)
        random_state = cfg.get("random_state", 42)
        stratify = dataset.y if cfg.get("stratify", True) else None

        self.logger.info("Splitting data with test_size=%s stratify=%s", test_size, stratify is not None)
        X_train, X_test, y_train, y_test = train_test_split(
            dataset.X,
            dataset.y,
            test_size=test_size,
            random_state=random_state,
            shuffle=cfg.get("shuffle", True),
            stratify=stratify,
        )

        cap = cfg.get("train_max_per_class")
        if cap:
            X_train, y_train = cap_per_class(X_train, y_train, int(cap), random_state)
            self.logger.info("Capped train split at %d rows/class -> %d rows (test untouched)", cap, len(X_train))
        return SplitData(X_train, X_test, y_train, y_test)

    def feature_stats(self, X_train: pd.DataFrame, slack: float = 0.5) -> list[FeatureSpec]:
        """Observed ranges, widened by ``slack``, for request validation.

        Two tiers: outside the widened bounds is rejected as absurd; inside the
        widened bounds but outside the raw observed range is served with a
        warning. That distinction is also the first drift signal.
        """
        specs: list[FeatureSpec] = []
        for column in X_train.columns:
            series = X_train[column]
            spec_kwargs: dict[str, Any] = {"name": str(column), "dtype": str(series.dtype)}
            if pd.api.types.is_numeric_dtype(series):
                observed_min = float(series.min())
                observed_max = float(series.max())
                margin = (observed_max - observed_min) * slack
                spec_kwargs.update(
                    observed_min=observed_min,
                    observed_max=observed_max,
                    allowed_min=observed_min - margin,
                    allowed_max=observed_max + margin,
                )
            specs.append(FeatureSpec(**spec_kwargs))
        return specs
