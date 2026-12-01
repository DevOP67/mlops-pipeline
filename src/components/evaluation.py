"""Evaluation.

Behavioural change worth noting: this no longer calls ``mlflow.sklearn.log_model``
with ``registered_model_name``. Evaluation computes numbers; the pipeline logs
artifacts; the registry module registers. That separation is why every ``pytest``
run used to write a new version into the real ``IrisClassifier`` registry -- most
of the five existing versions are almost certainly test runs.
"""

from dataclasses import dataclass
from typing import Any

from src.components import metrics as metric_lib
from src.utils.logger import get_logger


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, float]
    primary_metric: str
    primary_value: float
    confusion_matrix: dict | None = None
    per_class: dict | None = None
    n_test: int = 0


class Evaluator:
    def __init__(self, config: Any) -> None:
        self.config = config
        self.logger = get_logger(__name__)

    @property
    def _eval_cfg(self) -> dict:
        if hasattr(self.config, "evaluation"):
            return self.config.evaluation
        return self.config.get("evaluation", {}) or {}

    def evaluate(self, model, X_test, y_test) -> EvaluationResult:
        cfg = self._eval_cfg
        task = (self.config.model if hasattr(self.config, "model") else self.config["model"]).get(
            "task", "classification"
        )
        names = cfg.get("metrics") or ["accuracy"]
        primary = cfg.get("primary_metric", names[0])

        self.logger.info("Evaluating model on %d test rows", len(y_test))
        y_pred = model.predict(X_test)

        y_proba = None
        if hasattr(model, "predict_proba"):
            try:
                y_proba = model.predict_proba(X_test)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("predict_proba failed (%s); proba metrics will be skipped.", exc)

        # `or []` is unsafe here: classes_ is a numpy array with no truth value.
        raw_classes = getattr(model, "classes_", None)
        labels = list(raw_classes) if raw_classes is not None and len(raw_classes) else None
        scores = metric_lib.compute(names, y_test, y_pred, y_proba, task=task, labels=labels)

        if primary not in scores:
            self.logger.warning(
                "Primary metric %r unavailable; falling back to %s.", primary, next(iter(scores), "none")
            )
            primary = next(iter(scores), primary)

        matrix = (
            metric_lib.confusion(y_test, y_pred, labels)
            if cfg.get("confusion_matrix") and task == "classification"
            else None
        )
        report = (
            metric_lib.per_class_report(y_test, y_pred, labels)
            if cfg.get("per_class_report") and task == "classification"
            else None
        )

        self.logger.info("Metrics: %s", {k: round(v, 4) for k, v in scores.items()})

        self._log_to_mlflow(scores)

        return EvaluationResult(
            metrics=scores,
            primary_metric=primary,
            primary_value=scores.get(primary, float("nan")),
            confusion_matrix=matrix,
            per_class=report,
            n_test=len(y_test),
        )

    def _log_to_mlflow(self, scores: dict[str, float]) -> None:
        """Only logs when the caller has already opened a run."""
        try:
            import mlflow

            if mlflow.active_run() is not None:
                mlflow.log_metrics(scores)
        except ImportError:
            self.logger.debug("mlflow not installed; skipping metric logging.")
