"""Prediction endpoints.

Validation is manual (the schema is generated at runtime), but a pydantic
``ValidationError`` is re-raised as FastAPI's own ``RequestValidationError`` so
the response is the canonical 422 body -- clients cannot tell the difference,
and the existing 422 tests keep passing.
"""

import uuid
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from backend import observability as obs
from backend.schema_builder import out_of_distribution_warnings
from backend.services.model_service import ModelNotLoadedError

router = APIRouter()


def _state(request: Request):
    loaded = getattr(request.app.state, "loaded", None)
    if loaded is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_not_loaded",
                "message": getattr(request.app.state, "load_error", "No model is loaded."),
                "hint": "Run: python -m src.pipeline.train_pipeline (or set MODEL_URI)",
            },
        )
    return loaded


def _validate(payload: dict, request: Request) -> dict:
    model_cls = request.app.state.request_model
    try:
        return model_cls.model_validate(payload).model_dump()
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


def _predict_one(loaded, meta, values: dict[str, Any]) -> dict[str, Any]:
    frame = pd.DataFrame([[values[f.name] for f in meta.features]], columns=[f.name for f in meta.features])

    with obs.Timer() as timer:
        raw = loaded.model.predict(frame)[0]

    index = int(raw) if isinstance(raw, (int, np.integer)) else raw
    label = meta.label_for(index) if isinstance(index, int) else str(index)

    probabilities = None
    if hasattr(loaded.model, "predict_proba"):
        try:
            proba = loaded.model.predict_proba(frame)[0]
            classes = getattr(loaded.model, "classes_", range(len(proba)))
            probabilities = {
                meta.label_for(int(c)) if isinstance(c, (int, np.integer)) else str(c): round(float(p), 6)
                for c, p in zip(classes, proba)
            }
        except Exception:  # noqa: BLE001 - probabilities are a bonus, not the contract
            probabilities = None

    warnings = out_of_distribution_warnings(values, meta)
    obs.observe_features(values)
    obs.LATENCY.observe(timer.elapsed)
    obs.PREDICTIONS.labels(predicted_class=str(label)).inc()

    return {
        "prediction": label,
        "prediction_index": index,
        "probabilities": probabilities,
        "out_of_distribution": bool(warnings),
        "warnings": warnings,
        "latency_ms": round(timer.ms, 3),
        "_values": values,
    }


@router.post("/predict")
def predict_endpoint(request: Request, payload: dict = Body(...)) -> dict:
    loaded = _state(request)
    meta = request.app.state.metadata
    values = _validate(payload, request)

    try:
        result = _predict_one(loaded, meta, values)
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        obs.PREDICTION_ERRORS.labels(reason=type(exc).__name__).inc()
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        # Never echo input values into the error: they may be sensitive.
        raise HTTPException(status_code=500, detail={"error": "prediction_failed", "request_id": request_id}) from exc

    values_used = result.pop("_values")
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    obs.log_prediction(
        request_id=request_id,
        features=values_used,
        prediction=result["prediction_index"],
        label=str(result["prediction"]),
        probabilities=result["probabilities"],
        latency_ms=result["latency_ms"],
        model_version=loaded.version,
        warnings=result["warnings"],
    )
    result["model"] = {
        "name": meta.model_name,
        "version": loaded.version,
        "source": loaded.source,
    }
    return result


@router.post("/predict/batch")
def predict_batch(request: Request, payload: dict = Body(...)) -> dict:
    loaded = _state(request)
    meta = request.app.state.metadata

    rows = payload.get("instances")
    if not isinstance(rows, list):
        raise RequestValidationError(
            [{"loc": ("body", "instances"), "msg": "Expected a list of objects", "type": "value_error"}]
        )

    max_batch = int(request.app.state.serving_cfg.get("input", {}).get("max_batch_size", 500))
    if len(rows) > max_batch:
        raise HTTPException(status_code=413, detail=f"Batch of {len(rows)} exceeds max_batch_size={max_batch}")

    predictions = []
    for row in rows:
        values = _validate(row, request)
        result = _predict_one(loaded, meta, values)
        result.pop("_values")
        predictions.append(result)

    return {"predictions": predictions, "count": len(predictions)}
