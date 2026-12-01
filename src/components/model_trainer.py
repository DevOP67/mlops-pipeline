"""Model training.

The pipeline is assembled from config by ``model_factory``; this class only owns
fitting. ``train(X_train, y_train)`` keeps its original signature so existing
callers and tests are unaffected.
"""

from typing import Any

from sklearn.pipeline import Pipeline

from src.components.model_factory import build_pipeline
from src.utils.logger import get_logger


class ModelTrainer:
    def __init__(self, config: Any) -> None:
        self.config = config
        self.logger = get_logger(__name__)

    @property
    def _model_cfg(self) -> dict:
        return self.config.model if hasattr(self.config, "model") else self.config["model"]

    @property
    def _allowed_prefixes(self):
        if hasattr(self.config, "allowed_prefixes"):
            return self.config.allowed_prefixes
        from src.components.model_factory import DEFAULT_ALLOWED_PREFIXES

        return DEFAULT_ALLOWED_PREFIXES

    def build(self) -> Pipeline:
        return build_pipeline(self._model_cfg, self._allowed_prefixes)

    def train(self, X_train, y_train) -> Pipeline:
        pipeline = self.build()
        self.logger.info("Training on %d rows...", len(y_train))
        pipeline.fit(X_train, y_train)
        self.logger.info("Training complete.")
        return pipeline
