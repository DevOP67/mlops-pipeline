"""Per-prediction and global feature attributions (SHAP values).

Why no ``shap`` dependency: LightGBM computes exact TreeSHAP natively
(``predict(..., pred_contrib=True)``). The ``shap`` package would add numba and
llvmlite -- hundreds of MB -- to a serving image on a 512 MB host to compute the
same numbers. Estimators without native contributions raise
``ExplanationUnavailable`` (surfaced as HTTP 501) rather than getting a silently
approximate answer.

Attributions are in the model's raw-score space (log-odds for classification):
``base_value + sum(contributions) == raw margin`` for the explained class. That
identity is what the tests check, and what makes the numbers trustworthy.

Imports only numpy/pandas at module scope so ``backend/`` can use it.
"""

from typing import Any

import numpy as np
import pandas as pd

METHOD = "tree_shap_native"
OUTPUT_SPACE = "raw_score"


class ExplanationUnavailable(RuntimeError):
    """The model cannot produce exact attributions. Surfaces as HTTP 501."""


def _split(model: Any) -> tuple[list, Any]:
    steps = getattr(model, "steps", None)
    if steps:
        return [s for _, s in steps[:-1]], steps[-1][1]
    return [], model


def _transform(pre: list, X: pd.DataFrame) -> Any:
    """Run X through every step but the last, refusing anything that remaps
    features -- attributions are only meaningful 1:1 with the request's fields."""
    Xt: Any = X
    for step in pre:
        if step == "passthrough" or step is None:
            continue
        Xt = step.transform(Xt)
    if Xt.shape[1] != X.shape[1]:
        raise ExplanationUnavailable(
            f"A preprocessing step maps {X.shape[1]} features to {Xt.shape[1]}; "
            "attributions would not correspond to request fields."
        )
    return Xt


def _is_lightgbm(est: Any) -> bool:
    return type(est).__module__.split(".")[0] == "lightgbm"


def contributions(model: Any, X: pd.DataFrame) -> tuple[list, np.ndarray, np.ndarray]:
    """Return ``(classes, base[n, k], contrib[n, k, f])``.

    For binary classification ``k == 1`` and the values explain the margin of
    ``classes[1]``; the margin of ``classes[0]`` is its negation.
    """
    pre, est = _split(model)
    if not _is_lightgbm(est):
        raise ExplanationUnavailable(
            f"{type(est).__name__} has no native exact attributions; only LightGBM is supported."
        )
    Xt = _transform(pre, X)
    if isinstance(Xt, np.ndarray):
        Xt = pd.DataFrame(Xt, columns=X.columns)

    raw = np.asarray(est.predict(Xt, pred_contrib=True), dtype=float)
    n, f = X.shape
    k = raw.shape[1] // (f + 1)
    if k * (f + 1) != raw.shape[1]:
        raise ExplanationUnavailable(f"Unexpected contribution shape {raw.shape} for {f} features")
    cube = raw.reshape(n, k, f + 1)
    classes = [c.item() if hasattr(c, "item") else c for c in getattr(est, "classes_", [])]
    return classes, cube[:, :, -1], cube[:, :, :-1]


def _class_vector(classes: list, base: np.ndarray, contrib: np.ndarray, predicted: Any) -> tuple[float, np.ndarray]:
    """Pick the (base, contribution) row explaining ``predicted`` for one sample."""
    if predicted not in classes:
        raise ExplanationUnavailable(f"Predicted class {predicted!r} not in model classes {classes}")
    idx = classes.index(predicted)
    if contrib.shape[0] == 1 and len(classes) == 2:  # binary: one margin for classes[1]
        sign = 1.0 if idx == 1 else -1.0
        return sign * float(base[0]), sign * contrib[0]
    return float(base[idx]), contrib[idx]


def explain_row(model: Any, row: pd.DataFrame, predicted: Any, top_k: int = 5) -> dict[str, Any]:
    """Explain one prediction: the features that pushed it toward ``predicted``."""
    if len(row) != 1:
        raise ValueError("explain_row expects exactly one row")
    classes, base, contrib = contributions(model, row)
    base_value, vector = _class_vector(classes, base[0], contrib[0], predicted)

    order = np.argsort(-np.abs(vector))[: max(1, int(top_k))]
    values = row.iloc[0]
    return {
        "method": METHOD,
        "output_space": OUTPUT_SPACE,
        "explained_class": predicted,
        "base_value": round(base_value, 6),
        "raw_score": round(base_value + float(vector.sum()), 6),
        "top_features": [
            {
                "feature": str(row.columns[i]),
                "value": float(values.iloc[i]),
                "contribution": round(float(vector[i]), 6),
                "direction": "toward" if vector[i] >= 0 else "away",
            }
            for i in order
        ],
    }


def global_importance(model: Any, X: pd.DataFrame, max_rows: int = 2000, random_state: int = 42) -> dict[str, Any]:
    """Mean |SHAP| per feature, overall and per class, on a sample of ``X``."""
    sample = X.sample(n=min(len(X), max_rows), random_state=random_state) if len(X) > max_rows else X
    classes, _, contrib = contributions(model, sample)
    per_class_matrix = np.abs(contrib).mean(axis=0)  # [k, f]
    names = [str(c) for c in sample.columns]

    def ranked(vec: np.ndarray) -> dict[str, float]:
        return {names[i]: round(float(vec[i]), 6) for i in np.argsort(-vec)}

    if per_class_matrix.shape[0] == 1 and len(classes) == 2:
        per_class = {str(classes[1]): ranked(per_class_matrix[0])}
    else:
        per_class = {str(c): ranked(per_class_matrix[i]) for i, c in enumerate(classes)}

    return {
        "method": METHOD,
        "output_space": OUTPUT_SPACE,
        "n_rows": int(len(sample)),
        "overall": ranked(per_class_matrix.mean(axis=0)),
        "per_class": per_class,
    }
