"""POST /explain -- a prediction plus the features that drove it.

Same request body and validation as /predict, and the response is a superset of
the /predict response, so a client can switch endpoints without other changes.
/predict itself is untouched: explanation costs extra compute, and callers that
only want the label should not pay for it.
"""

import uuid

import pandas as pd
from fastapi import APIRouter, Body, HTTPException, Query, Request

from backend import observability as obs
from backend.routes.predict import _predict_one, _state, _validate
from src.components.explainability import ExplanationUnavailable, explain_row

router = APIRouter()

DEFAULT_TOP_K = 5


@router.post("/explain")
def explain_endpoint(
    request: Request,
    payload: dict = Body(...),
    top_k: int | None = Query(default=None, ge=1, le=100, description="Number of features to return"),
) -> dict:
    loaded = _state(request)
    meta = request.app.state.metadata
    values = _validate(payload, request)

    try:
        result = _predict_one(loaded, meta, values)
    except Exception as exc:  # noqa: BLE001
        obs.PREDICTION_ERRORS.labels(reason=type(exc).__name__).inc()
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        raise HTTPException(status_code=500, detail={"error": "prediction_failed", "request_id": request_id}) from exc
    result.pop("_values")

    k = top_k or int(request.app.state.serving_cfg.get("explain", {}).get("top_k", DEFAULT_TOP_K))
    frame = pd.DataFrame([[values[f.name] for f in meta.features]], columns=[f.name for f in meta.features])
    try:
        explanation = explain_row(loaded.model, frame, predicted=result["prediction_index"], top_k=k)
    except ExplanationUnavailable as exc:
        raise HTTPException(status_code=501, detail={"error": "explanation_unavailable", "message": str(exc)}) from exc

    # The explained class is reported as the human label, like `prediction`.
    explanation["explained_class"] = result["prediction"]
    obs.EXPLANATIONS.inc()
    result["explanation"] = explanation
    result["model"] = {"name": meta.model_name, "version": loaded.version, "source": loaded.source}
    return result
