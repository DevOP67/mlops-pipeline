"""Metric registry.

Every recorded run in this project's history scored ``accuracy = 1.0`` -- Iris is
trivially separable, so a single metric carries no signal. Metrics are declared
in config and computed here; unavailable ones are skipped with a warning rather
than raising, so swapping in an estimator without ``predict_proba`` does not look
like a framework bug.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from sklearn import metrics as skm

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class MetricSpec:
    name: str
    fn: Callable[..., float]
    needs_proba: bool = False
    kwargs: dict = field(default_factory=dict)
    tasks: tuple[str, ...] = ("classification",)


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(skm.mean_squared_error(y_true, y_pred)))


METRIC_REGISTRY: dict[str, MetricSpec] = {
    "accuracy": MetricSpec("accuracy", skm.accuracy_score),
    "balanced_accuracy": MetricSpec("balanced_accuracy", skm.balanced_accuracy_score),
    "precision_macro": MetricSpec(
        "precision_macro", skm.precision_score, kwargs={"average": "macro", "zero_division": 0}
    ),
    "recall_macro": MetricSpec("recall_macro", skm.recall_score, kwargs={"average": "macro", "zero_division": 0}),
    "f1_macro": MetricSpec("f1_macro", skm.f1_score, kwargs={"average": "macro", "zero_division": 0}),
    "precision_weighted": MetricSpec(
        "precision_weighted", skm.precision_score, kwargs={"average": "weighted", "zero_division": 0}
    ),
    "recall_weighted": MetricSpec(
        "recall_weighted", skm.recall_score, kwargs={"average": "weighted", "zero_division": 0}
    ),
    "f1_weighted": MetricSpec("f1_weighted", skm.f1_score, kwargs={"average": "weighted", "zero_division": 0}),
    "precision": MetricSpec("precision", skm.precision_score, kwargs={"zero_division": 0}),
    "recall": MetricSpec("recall", skm.recall_score, kwargs={"zero_division": 0}),
    "f1": MetricSpec("f1", skm.f1_score, kwargs={"zero_division": 0}),
    "roc_auc": MetricSpec("roc_auc", skm.roc_auc_score, needs_proba=True),
    "roc_auc_ovr": MetricSpec("roc_auc_ovr", skm.roc_auc_score, needs_proba=True, kwargs={"multi_class": "ovr"}),
    "log_loss": MetricSpec("log_loss", skm.log_loss, needs_proba=True),
    "mae": MetricSpec("mae", skm.mean_absolute_error, tasks=("regression",)),
    "mse": MetricSpec("mse", skm.mean_squared_error, tasks=("regression",)),
    "rmse": MetricSpec("rmse", _rmse, tasks=("regression",)),
    "r2": MetricSpec("r2", skm.r2_score, tasks=("regression",)),
}


def compute(
    names: Sequence[str],
    y_true,
    y_pred,
    y_proba: Any = None,
    *,
    task: str = "classification",
    labels: Sequence[Any] | None = None,
) -> dict[str, float]:
    results: dict[str, float] = {}
    for name in names:
        spec = METRIC_REGISTRY.get(name)
        if spec is None:
            logger.warning("Unknown metric %r; skipping. Known: %s", name, sorted(METRIC_REGISTRY))
            continue
        if task not in spec.tasks:
            logger.warning("Metric %r does not apply to task %r; skipping.", name, task)
            continue
        if spec.needs_proba and y_proba is None:
            logger.warning("Metric %r needs predict_proba, which this estimator lacks; skipping.", name)
            continue

        try:
            if spec.needs_proba:
                scores = y_proba
                if name in {"roc_auc"} and getattr(y_proba, "ndim", 1) == 2 and y_proba.shape[1] == 2:
                    scores = y_proba[:, 1]
                results[name] = float(spec.fn(y_true, scores, **spec.kwargs))
            else:
                results[name] = float(spec.fn(y_true, y_pred, **spec.kwargs))
        except Exception as exc:  # noqa: BLE001 - one bad metric must not fail training
            logger.warning("Metric %r failed (%s); skipping.", name, exc)
    return results


def confusion(y_true, y_pred, labels: Sequence[Any] | None = None) -> dict[str, Any]:
    matrix = skm.confusion_matrix(y_true, y_pred)
    return {
        "labels": [str(x) for x in (labels or sorted(set(map(str, y_true))))],
        "matrix": matrix.tolist(),
    }


def per_class_report(y_true, y_pred, labels: Sequence[Any] | None = None) -> dict[str, Any]:
    target_names = [str(x) for x in labels] if labels else None
    return skm.classification_report(y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0)
