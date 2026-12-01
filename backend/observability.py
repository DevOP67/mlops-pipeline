"""Prometheus metrics and prediction logging.

Prediction logging is the prerequisite for any future drift detection: until now
nothing was persisted, so a drift monitor would have had no data to read even if
one had been bolted on. ``model_feature_value`` gives live feature histograms that
can be compared against the training distribution recorded in ``metadata.json``.
"""

import json
import logging
import os
import threading
import time
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

REGISTRY = CollectorRegistry()

PREDICTIONS = Counter(
    "model_predictions_total",
    "Predictions served, by predicted class.",
    ["predicted_class"],
    registry=REGISTRY,
)
PREDICTION_ERRORS = Counter(
    "model_prediction_errors_total",
    "Failed predictions, by reason.",
    ["reason"],
    registry=REGISTRY,
)
LATENCY = Histogram(
    "model_prediction_latency_seconds",
    "Prediction latency.",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5, 1.0),
    registry=REGISTRY,
)
EXPLANATIONS = Counter(
    "model_explanations_total",
    "Explanations served by POST /explain.",
    registry=REGISTRY,
)
FEATURE_VALUE = Histogram(
    "model_feature_value",
    "Observed feature values at inference time (compare against training ranges).",
    ["feature"],
    registry=REGISTRY,
)

prediction_logger = logging.getLogger("inference.predictions")


def render_metrics() -> bytes:
    return generate_latest(REGISTRY)


def observe_features(values: dict[str, Any]) -> None:
    for name, value in values.items():
        if isinstance(value, (int, float)):
            FEATURE_VALUE.labels(feature=name).observe(float(value))


def log_prediction(
    *,
    request_id: str,
    features: dict[str, Any],
    prediction: Any,
    label: str,
    probabilities: dict[str, float] | None,
    latency_ms: float,
    model_version: str | None,
    warnings: list[str],
) -> None:
    """One JSON line per prediction. stdout is the source of truth so this works
    unchanged in a container; ``PREDICTION_LOG_PATH`` additionally appends the
    same record to a JSONL file that ``mlops-drift --current`` reads directly."""
    record = {
        "event": "prediction",
        "ts": time.time(),
        "request_id": request_id,
        "features": features,
        "prediction": prediction,
        "label": label,
        "proba_max": max(probabilities.values()) if probabilities else None,
        "latency_ms": round(latency_ms, 3),
        "model_version": model_version,
        "warnings": warnings,
    }
    prediction_logger.info("prediction", extra={k: v for k, v in record.items() if k != "ts"})
    _append_jsonl(record)


_FILE_LOCK = threading.Lock()


def _append_jsonl(record: dict[str, Any]) -> None:
    """Best-effort: a full disk or a read-only filesystem must never fail a prediction."""
    path = os.getenv("PREDICTION_LOG_PATH")
    if not path:
        return
    try:
        line = json.dumps(record, default=str)
        with _FILE_LOCK:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except OSError as exc:
        logging.getLogger(__name__).warning("Could not append to PREDICTION_LOG_PATH=%s: %s", path, exc)


class Timer:
    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self._start

    @property
    def ms(self) -> float:
        return getattr(self, "elapsed", 0.0) * 1000


def json_safe(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)
