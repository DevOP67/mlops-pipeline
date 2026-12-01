"""Liveness, readiness, and model introspection.

``/health`` is liveness: it answers 200 whenever the process is up, so an
orchestrator does not kill a container that simply has no model yet.
``/ready`` is readiness: 503 until a model is actually loaded. Collapsing the two
is a common mistake -- it makes a missing model look like a crashed process.
"""

import time

from fastapi import APIRouter, Request, Response

from backend import observability as obs

router = APIRouter()
_STARTED_AT = time.time()


@router.get("/health")
def health(request: Request) -> dict:
    loaded = getattr(request.app.state, "loaded", None)
    warnings = list(getattr(request.app.state, "warnings", []) or [])
    return {
        "status": "ok",
        "model_loaded": loaded is not None,
        "model_source": loaded.source if loaded else None,
        "version": getattr(request.app.state, "service_version", None),
        "uptime_s": round(time.time() - _STARTED_AT, 1),
        "warnings": warnings,
    }


@router.get("/ready")
def ready(request: Request, response: Response) -> dict:
    loaded = getattr(request.app.state, "loaded", None)
    if loaded is None:
        response.status_code = 503
        return {
            "ready": False,
            "reason": getattr(request.app.state, "load_error", "No model loaded."),
            "hint": "Run: python -m src.pipeline.train_pipeline (or set MODEL_URI)",
        }
    return {"ready": True, "model_source": loaded.source}


@router.get("/model")
def model_info(request: Request, response: Response) -> dict:
    meta = getattr(request.app.state, "metadata", None)
    if meta is None:
        response.status_code = 503
        return {"error": "model_not_loaded"}

    loaded = getattr(request.app.state, "loaded", None)
    return {
        "name": meta.model_name,
        "task": meta.task,
        "created_at": meta.created_at,
        "schema_confidence": getattr(request.app.state, "schema_confidence", "unknown"),
        "features": [
            {
                "name": f.name,
                "dtype": f.dtype,
                "training_range": [f.observed_min, f.observed_max],
                "accepted_range": [f.allowed_min, f.allowed_max],
            }
            for f in meta.features
        ],
        "classes": meta.target.classes,
        "labels": meta.target.labels,
        "metrics": meta.metrics,
        "library_versions": meta.library_versions,
        "git_sha": meta.git_sha,
        "source": loaded.source if loaded else None,
        "global_importance": meta.global_importance,
        "examples": meta.examples,
    }


@router.get("/metrics")
def metrics() -> Response:
    return Response(content=obs.render_metrics(), media_type="text/plain; version=0.0.4; charset=utf-8")
