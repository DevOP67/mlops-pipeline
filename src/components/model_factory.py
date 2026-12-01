"""Build an sklearn Pipeline from config, resolving estimators by dotted path.

Why an allowlist rather than bare ``importlib``: ``.github/workflows/retrain.yml``
sets model parameters from ``workflow_dispatch`` inputs, so a config value is
semi-untrusted input. ``importlib.import_module`` executes a module's top-level
code, so the prefix check must happen BEFORE the import -- a post-import type
check is already too late.

Why not a hand-maintained ``{"random_forest": RandomForestClassifier}`` registry:
it would make every new estimator a code change, which is exactly the friction
this refactor exists to remove.
"""

import importlib
import re
from typing import Any, Sequence

from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_ALLOWED_PREFIXES: tuple[str, ...] = (
    "sklearn.",
    "xgboost.",
    "lightgbm.",
    "catboost.",
    "imblearn.",
    "src.",
)

_DOTTED_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+$")


class UnsafeImportError(ValueError):
    """The dotted path is malformed or outside the allowlist."""


class EstimatorTypeError(TypeError):
    """The path resolved, but not to an estimator class."""


def resolve_class(dotted: str, allowed_prefixes: Sequence[str] = DEFAULT_ALLOWED_PREFIXES) -> type:
    if not isinstance(dotted, str) or not _DOTTED_RE.match(dotted):
        raise UnsafeImportError(f"Not a valid dotted path: {dotted!r}")
    if "__" in dotted:
        raise UnsafeImportError(f"Dunder segments are not permitted: {dotted!r}")

    if not any(dotted.startswith(p) for p in allowed_prefixes):
        raise UnsafeImportError(
            f"{dotted!r} is outside the allowlist {tuple(allowed_prefixes)}. "
            "Add a prefix to security.allowed_module_prefixes to permit it."
        )

    module_path, _, class_name = dotted.rpartition(".")
    module = importlib.import_module(module_path)
    try:
        obj = getattr(module, class_name)
    except AttributeError as exc:
        raise UnsafeImportError(f"{module_path!r} has no attribute {class_name!r}") from exc

    if not isinstance(obj, type):
        raise EstimatorTypeError(f"{dotted!r} resolved to {type(obj).__name__}, not a class")
    if not (issubclass(obj, BaseEstimator) or (hasattr(obj, "fit") and hasattr(obj, "get_params"))):
        raise EstimatorTypeError(f"{dotted!r} is not an sklearn-compatible estimator")
    return obj


def instantiate(step: dict, allowed_prefixes: Sequence[str] = DEFAULT_ALLOWED_PREFIXES) -> BaseEstimator:
    cls = resolve_class(step["class"], allowed_prefixes)
    return cls(**(step.get("params") or {}))


def build_pipeline(model_cfg: dict, allowed_prefixes: Sequence[str] = DEFAULT_ALLOWED_PREFIXES) -> Pipeline:
    """Always returns a Pipeline, even for a single step, so callers see one shape."""
    steps = [(s["name"], instantiate(s, allowed_prefixes)) for s in model_cfg["steps"]]
    logger.info("Built pipeline: %s", " -> ".join(n for n, _ in steps))
    return Pipeline(steps)


def describe_pipeline(pipe: Pipeline) -> dict[str, Any]:
    """Flatten params for mlflow.log_params, which rejects nested values."""
    out: dict[str, Any] = {}
    for name, step in pipe.steps:
        out[f"{name}__class"] = type(step).__module__ + "." + type(step).__name__
        for key, value in step.get_params(deep=False).items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                out[f"{name}__{key}"] = value
    return out
