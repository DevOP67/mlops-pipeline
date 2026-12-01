"""The contract between training and serving.

Training emits this document; the API reads it to build its request schema,
decode class labels, and bound input validation. Imports only the standard
library at module scope so ``backend/`` can use it without pulling in the
training stack.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    dtype: str
    required: bool = True
    observed_min: float | None = None
    observed_max: float | None = None
    allowed_min: float | None = None
    allowed_max: float | None = None
    aliases: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TargetSpec:
    name: str
    task: str
    classes: list[Any] | None = None
    labels: list[str] | None = None


@dataclass(frozen=True)
class ModelMetadata:
    schema_version: int
    model_name: str
    task: str
    created_at: str
    features: list[FeatureSpec]
    target: TargetSpec
    metrics: dict[str, float] = field(default_factory=dict)
    library_versions: dict[str, str] = field(default_factory=dict)
    git_sha: str | None = None
    mlflow_run_id: str | None = None
    registered_version: str | None = None
    # The serving policy (bounds handling, batch size) the model was trained to
    # be served under. Travels with the artifact so an API built from one config
    # can never serve another config's model under the wrong policy.
    serving: dict[str, Any] = field(default_factory=dict)
    # Mean |SHAP| on a held-out sample (empty if the model can't be explained).
    global_importance: dict[str, Any] = field(default_factory=dict)
    # Real held-out rows, one per class: {"label": ..., "features": {...}}.
    # Feed the dashboard's "load example" buttons and the CI smoke test.
    examples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    def label_for(self, index: int) -> str:
        labels = self.target.labels
        if labels and 0 <= index < len(labels):
            return labels[index]
        return str(index)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelMetadata":
        return cls(
            schema_version=d.get("schema_version", SCHEMA_VERSION),
            model_name=d["model_name"],
            task=d["task"],
            created_at=d["created_at"],
            features=[FeatureSpec(**f) for f in d.get("features", [])],
            target=TargetSpec(**d["target"]),
            metrics=d.get("metrics", {}),
            library_versions=d.get("library_versions", {}),
            git_sha=d.get("git_sha"),
            mlflow_run_id=d.get("mlflow_run_id"),
            registered_version=d.get("registered_version"),
            serving=d.get("serving") or {},
            global_importance=d.get("global_importance") or {},
            examples=d.get("examples") or [],
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> "ModelMetadata":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    @classmethod
    def from_estimator(cls, model: Any, model_name: str = "model") -> "ModelMetadata":
        """Degraded reconstruction when metadata.json is unavailable.

        Yields feature names and class labels but no bounds -- the API reports
        this as reduced ``schema_confidence`` rather than guessing.
        """
        names = list(getattr(model, "feature_names_in_", []) or [])
        if not names:
            n = int(getattr(model, "n_features_in_", 0) or 0)
            names = [f"feature_{i}" for i in range(n)]
        classes = getattr(model, "classes_", None)
        classes_list = [c.item() if hasattr(c, "item") else c for c in classes] if classes is not None else None
        return cls(
            schema_version=SCHEMA_VERSION,
            model_name=model_name,
            task="classification" if classes_list else "regression",
            created_at=datetime.now(timezone.utc).isoformat(),
            features=[FeatureSpec(name=n, dtype="float64") for n in names],
            target=TargetSpec(name="target", task="classification", classes=classes_list),
        )
