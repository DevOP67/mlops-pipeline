"""Model loading for the inference API.

Resolution order (first hit wins):
  1. ``MODEL_URI``  -- an MLflow URI, e.g. ``models:/IrisClassifier@production``
  2. ``MODEL_PATH`` -- a local pickle written by the training pipeline
  3. nothing -> ``ModelNotLoadedError`` so the API can answer 503 rather than 500
"""

import json
import logging
import os
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = "artifacts/models/model.pkl"


class ModelNotLoadedError(RuntimeError):
    """Raised when no model could be resolved. Surfaces as HTTP 503, never 500."""

    def __init__(self, reason: str, hint: str = "") -> None:
        self.reason = reason
        self.hint = hint or ("Run the training pipeline first: python -m src.pipeline.train_pipeline")
        super().__init__(f"{reason} ({self.hint})")


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    metadata: dict
    source: str
    version: str | None
    loaded_at: datetime


def _model_path() -> str:
    """Read MODEL_PATH at call time.

    This used to be a module-level constant, which froze the value at import
    time and made the whole service import-order dependent -- setting the env
    var after the first import silently had no effect.
    """
    return os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)


def _metadata_path(model_path: str) -> str:
    return os.getenv("MODEL_METADATA_PATH", os.path.join(os.path.dirname(model_path), "metadata.json"))


def _load_metadata(model_path: str) -> dict:
    path = _metadata_path(model_path)
    if not os.path.exists(path):
        logger.warning("No metadata.json beside the model; serving with reduced schema information.")
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read model metadata at %s: %s", path, exc)
        return {}


def _load_from_uri(uri: str) -> LoadedModel:
    import mlflow.sklearn  # imported lazily: mlflow is a training dependency

    logger.info("Loading model from MLflow URI %s", uri)
    model = mlflow.sklearn.load_model(uri)
    return LoadedModel(
        model=model,
        metadata={},
        source=f"registry:{uri}",
        version=uri.rsplit("@", 1)[-1] if "@" in uri else None,
        loaded_at=datetime.now(timezone.utc),
    )


def _load_from_pickle(path: str) -> LoadedModel:
    if not os.path.exists(path):
        raise ModelNotLoadedError(f"Model not found at '{path}'")

    logger.info("Loading model from %s", path)
    with open(path, "rb") as fh:
        model = pickle.load(fh)

    metadata = _load_metadata(path)
    _warn_on_version_skew(metadata)
    return LoadedModel(
        model=model,
        metadata=metadata,
        source=f"pickle:{path}",
        version=metadata.get("registered_version"),
        loaded_at=datetime.now(timezone.utc),
    )


def _warn_on_version_skew(metadata: dict) -> None:
    """A pickle is only loadable by a compatible sklearn. Say so loudly if it isn't."""
    trained = (metadata.get("library_versions") or {}).get("scikit-learn")
    if not trained:
        return
    import sklearn

    if sklearn.__version__ != trained:
        logger.warning(
            "scikit-learn version skew: model trained with %s, running %s. "
            "Unpickling across versions is not guaranteed.",
            trained,
            sklearn.__version__,
        )


def load_model() -> Any:
    """Backwards-compatible entrypoint returning the bare estimator."""
    return load().model


def load() -> LoadedModel:
    """Resolve a model, preferring the registry over a local pickle."""
    uri = os.getenv("MODEL_URI")
    if uri:
        try:
            return _load_from_uri(uri)
        except Exception as exc:  # noqa: BLE001 - fall through to the pickle path
            logger.warning("Registry load from %s failed (%s); falling back to pickle.", uri, exc)

    return _load_from_pickle(_model_path())
