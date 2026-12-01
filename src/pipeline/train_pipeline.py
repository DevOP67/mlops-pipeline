"""Training pipeline: ingest -> split -> build -> fit -> evaluate -> persist -> register.

Emits three artifacts:
  * ``model.pkl``     -- what the API loads when no registry is reachable
  * ``metadata.json`` -- the training/serving contract (schema, labels, bounds)
  * ``metrics.json``  -- read by the CI promotion gate
"""

import argparse
import json
import numbers
import os
import pickle
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

from src.components.data_ingestion import load_dataset
from src.components.evaluation import EvaluationResult, Evaluator
from src.components.model_factory import describe_pipeline
from src.components.model_trainer import ModelTrainer
from src.components.preprocessing import Preprocessor
from src.config import Config, load_config
from src.model_metadata import ModelMetadata, TargetSpec
from src.monitoring.io import REFERENCE_LABEL, REFERENCE_PREDICTION
from src.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    model: Any
    metadata: ModelMetadata
    evaluation: EvaluationResult
    run_id: str | None = None
    registered_version: str | None = None


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def _library_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for module in ("sklearn", "numpy", "pandas"):
        try:
            versions[{"sklearn": "scikit-learn"}.get(module, module)] = __import__(module).__version__
        except Exception:  # noqa: BLE001
            pass
    return versions


def save_model_pickle(model, path: str = "artifacts/models/model.pkl") -> str:
    """Persist the model so the API can load it without an MLflow server.

    Written atomically -- a half-written pickle read by a live API is a
    genuinely confusing failure.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(model, fh)
    os.replace(tmp, path)
    logger.info("Model saved to %s", path)
    return path


def _write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


def _global_importance(config: Config, model, X_test) -> dict:
    if not config.get("explainability.enabled", True):
        return {}
    from src.components.explainability import ExplanationUnavailable, global_importance

    try:
        return global_importance(
            model,
            X_test,
            max_rows=int(config.get("explainability.global_sample_size", 2000)),
            random_state=int(config.get("data.split.random_state", 42)),
        )
    except ExplanationUnavailable as exc:
        logger.info("No global attributions for this model: %s", exc)
        return {}


def _write_reference(config: Config, model, split, out_dir: str) -> str | None:
    """A sample of the TRAINING features (+ label, + model prediction) that the
    drift monitor compares live traffic against. Written next to metrics.json and
    shipped in the release bundle, so drift is always measured against the exact
    distribution the served model was trained on."""
    n = int(config.get("monitoring.reference_sample_size", 5000))
    if n <= 0:
        return None
    X = split.X_train
    sample = X.sample(n=min(len(X), n), random_state=int(config.get("data.split.random_state", 42)))
    frame = sample.copy()
    frame[REFERENCE_LABEL] = split.y_train.loc[sample.index].astype(str).to_numpy()
    frame[REFERENCE_PREDICTION] = [str(p) for p in model.predict(sample)]
    path = os.path.join(out_dir, "reference.parquet")
    try:
        frame.reset_index(drop=True).to_parquet(path, index=False)
    except ImportError as exc:  # pyarrow is a training extra
        logger.warning("Could not write %s (%s); drift monitoring will need a reference.", path, exc)
        return None
    logger.info("Drift reference sample (%d rows) written to %s", len(frame), path)
    return path


def _examples(X_test, y_test, per_class: int, dataset) -> list[dict]:
    """First ``per_class`` held-out rows of each class -- real rows, not synthetic."""
    if per_class <= 0:
        return []
    labels = dataset.class_labels
    out: list[dict] = []
    for value in sorted(y_test.unique(), key=str):
        rows = X_test[y_test == value].head(per_class)
        # numbers.Integral also matches numpy integer scalars (Iris targets are int64).
        label = (
            labels[int(value)] if labels and isinstance(value, numbers.Integral) and 0 <= value < len(labels) else value
        )
        if hasattr(label, "item"):
            label = label.item()
        for _, row in rows.iterrows():
            out.append({"label": str(label), "features": {k: _json_number(v) for k, v in row.items()}})
    return out


def _json_number(value):
    return value.item() if hasattr(value, "item") else value


def run_pipeline(
    config_path: str | None = None,
    overrides: Sequence[str] = (),
    model_path: str | None = None,
    register: bool | None = None,
) -> PipelineResult:
    config: Config = load_config(config_path, overrides)
    configure_logging(config.get("logging.level"), config.get("logging.format"))

    artifacts = config.artifacts
    model_out = model_path or artifacts.get("model_path", "artifacts/models/model.pkl")
    metadata_out = os.path.join(os.path.dirname(model_out) or ".", "metadata.json")
    metrics_out = artifacts.get("metrics_path", "artifacts/metrics.json")

    logger.info("Starting training pipeline (config=%s)", config.path)

    dataset = load_dataset(config)
    split = Preprocessor(config).process(dataset)
    trainer = ModelTrainer(config)
    model = trainer.train(split.X_train, split.y_train)
    result = Evaluator(config).evaluate(model, split.X_test, split.y_test)

    features = Preprocessor(config).feature_stats(
        split.X_train, slack=float(config.get("serving.input.bounds_slack", 0.5))
    )
    raw_classes = getattr(model, "classes_", None)
    classes = (
        [c.item() if hasattr(c, "item") else c for c in raw_classes]
        if raw_classes is not None and len(raw_classes)
        else []
    )
    metadata = ModelMetadata(
        schema_version=1,
        model_name=config.model.get("registered_name", "model"),
        task=config.model.get("task", "classification"),
        created_at=datetime.now(timezone.utc).isoformat(),
        features=features,
        target=TargetSpec(
            name=dataset.target_name,
            task=config.model.get("task", "classification"),
            classes=classes or None,
            labels=dataset.class_labels,
        ),
        metrics=result.metrics,
        library_versions=_library_versions(),
        git_sha=_git_sha(),
        serving=config.serving,
        global_importance=_global_importance(config, model, split.X_test),
        examples=_examples(split.X_test, split.y_test, int(config.get("serving.examples_per_class", 1)), dataset),
    )

    save_model_pickle(model, model_out)
    metadata.save(metadata_out)
    _write_json(
        metrics_out,
        {
            "primary_metric": result.primary_metric,
            "primary_value": result.primary_value,
            "metrics": result.metrics,
            "n_test": result.n_test,
            # Per-class precision/recall/F1 on the held-out split. For an
            # imbalanced IDS this, not the macro average, is the real result.
            "per_class": result.per_class,
        },
    )
    if result.confusion_matrix:
        _write_json(os.path.join(os.path.dirname(metrics_out) or ".", "confusion_matrix.json"), result.confusion_matrix)
    _write_reference(config, model, split, os.path.dirname(metrics_out) or ".")

    should_register = config.registry.get("enabled", True) if register is None else register
    run_id, version = _track(config, model, split, result, metadata, should_register)

    logger.info("Pipeline complete. %s=%.4f", result.primary_metric, result.primary_value)
    return PipelineResult(model, metadata, result, run_id, version)


def _track(config, model, split, result, metadata, should_register: bool):
    """MLflow logging and optional registration, isolated so a tracking outage
    never fails a training run that already produced a good model."""
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        logger.warning("mlflow not installed; skipping tracking.")
        return None, None

    tracking_uri = config.get("experiment.tracking_uri") or os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config.get("experiment.name", "Default"))

    try:
        with mlflow.start_run() as run:
            mlflow.log_params(describe_pipeline(model))
            mlflow.log_metrics(result.metrics)
            mlflow.log_dict(metadata.to_dict(), "metadata.json")
            if result.confusion_matrix:
                mlflow.log_dict(result.confusion_matrix, "confusion_matrix.json")
            if metadata.global_importance:
                mlflow.log_dict(metadata.global_importance, "shap_global.json")
            if result.per_class:
                mlflow.log_dict(result.per_class, "per_class_report.json")

            signature = None
            try:
                from mlflow.models import infer_signature

                signature = infer_signature(split.X_train, model.predict(split.X_train))
            except Exception as exc:  # noqa: BLE001
                logger.debug("Could not infer signature: %s", exc)

            name = config.model.get("registered_name") if should_register else None
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                signature=signature,
                input_example=split.X_train.head(2),
                registered_model_name=name,
            )
            return run.info.run_id, None
    except Exception as exc:  # noqa: BLE001
        logger.warning("MLflow tracking failed (%s); the model artifact is still valid.", exc)
        return None, None


def load_config_compat(path: str = "configs/config.yaml"):
    """Kept for callers that imported ``load_config`` from this module."""
    return load_config(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the training pipeline.")
    parser.add_argument("--config", default=None, help="Path to config YAML")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set model.steps.classifier.params.n_estimators=250",
    )
    parser.add_argument("--no-register", action="store_true", help="Skip MLflow model registration")
    # Convenience flags for the retrain workflow, so CI never has to know the
    # full dotted path. Both are sugar over --set.
    parser.add_argument("--n-estimators", type=int, default=None, help="Shorthand for the classifier's n_estimators")
    parser.add_argument("--max-depth", type=int, default=None, help="Shorthand for the classifier's max_depth")
    parser.add_argument(
        "--param",
        dest="params",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Shorthand for --set model.steps.classifier.params.NAME=VALUE (any estimator, e.g. learning_rate=0.05)",
    )
    args = parser.parse_args(argv)

    overrides = list(args.overrides)
    for pair in args.params:
        overrides.append(f"model.steps.classifier.params.{pair}")
    if args.n_estimators is not None:
        overrides.append(f"model.steps.classifier.params.n_estimators={args.n_estimators}")
    if args.max_depth is not None:
        overrides.append(f"model.steps.classifier.params.max_depth={args.max_depth}")

    run_pipeline(args.config, overrides, register=not args.no_register)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
