"""FastAPI application factory.

The model is preloaded in a ``lifespan`` handler rather than lazily on first
request: loading before the server accepts traffic removes both the first-request
latency spike and the thread-safety question around a module-level global.

Load failure is logged, not raised. Crashing on startup would make a 503 response
impossible and would break ``TestClient(app)`` on a clean checkout.
"""

import html
import json
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from backend.routes import explain as explain_routes
from backend.routes import health as health_routes
from backend.routes import predict as predict_routes
from backend.schema_builder import build_request_model, example_payload
from backend.services import model_service
from src.model_metadata import ModelMetadata
from src.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


def _load_serving_config() -> dict:
    try:
        from src.config import load_config

        return load_config().serving
    except Exception:  # noqa: BLE001 - config is optional at serve time
        return {}


def _install_model(app: FastAPI) -> None:
    """Resolve a model and derive everything that depends on it."""
    try:
        loaded = model_service.load()
    except Exception as exc:  # noqa: BLE001
        app.state.loaded = None
        app.state.metadata = None
        app.state.load_error = str(exc)
        logger.warning("Starting WITHOUT a model: %s", exc)
        return

    metadata = None
    confidence = "full"
    if loaded.metadata:
        try:
            metadata = ModelMetadata.from_dict(loaded.metadata)
        except Exception as exc:  # noqa: BLE001
            logger.warning("metadata.json present but unreadable (%s); falling back to the estimator.", exc)
    if metadata is None:
        metadata = ModelMetadata.from_estimator(loaded.model, model_name="model")
        confidence = "estimator"

    # The model's own serving policy wins over the global config: whichever
    # config happens to be configs/config.yaml must not decide how a model
    # trained from a different config is validated.
    if metadata.serving:
        app.state.serving_cfg = metadata.serving

    app.state.loaded = loaded
    app.state.metadata = metadata
    app.state.load_error = None
    app.state.schema_confidence = confidence
    app.state.request_model = build_request_model(metadata, app.state.serving_cfg.get("input", {}))
    app.state.example = example_payload(metadata)
    app.openapi_schema = None
    logger.info("Model ready from %s (schema_confidence=%s)", loaded.source, confidence)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    app.state.serving_cfg = _load_serving_config()
    app.state.service_version = os.getenv("SERVICE_VERSION", "dev")
    app.state.warnings = []
    _install_model(app)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="MLOps Inference API",
        description=(
            "Config-driven inference API. The request schema is generated at "
            "startup from the trained model's metadata, so swapping the dataset "
            "or estimator changes this contract without a code change."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )

    # Sensible defaults so the app is usable even if lifespan has not run.
    app.state.serving_cfg = {}
    app.state.loaded = None
    app.state.metadata = None
    app.state.load_error = "Application startup has not run."
    app.state.request_model = None

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request",
            extra={
                "event": "http_request",
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round(duration_ms, 2),
                "request_id": request_id,
            },
        )
        return response

    app.include_router(health_routes.router)
    app.include_router(predict_routes.router)
    app.include_router(explain_routes.router)

    @app.get("/")
    def root() -> dict:
        # Payload kept verbatim: tests and existing clients assert on it.
        return {"message": "MLOps Inference API is running"}

    @app.get("/ui", response_class=HTMLResponse)
    def ui() -> str:
        return _render_ui(app)

    @app.exception_handler(model_service.ModelNotLoadedError)
    async def _model_missing(request: Request, exc: model_service.ModelNotLoadedError):
        return JSONResponse(status_code=503, content={"error": "model_not_loaded", "detail": str(exc)})

    return app


def _render_ui(app: FastAPI) -> str:
    """A real form generated from feature metadata -- the previous /ui was a
    hardcoded HTML string with no inputs at all."""
    meta = getattr(app.state, "metadata", None)
    if meta is None:
        return (
            "<!doctype html><title>MLOps Inference</title>"
            "<h1>MLOps Inference</h1><p>No model is loaded.</p>"
            "<p>Run <code>python -m src.pipeline.train_pipeline</code>, then reload.</p>"
        )

    example = getattr(app.state, "example", {})
    inputs = "\n".join(
        f"<label><span>{html.escape(f.name)}</span>"
        f'<input name="{html.escape(f.name)}" type="number" step="any" '
        f'value="{example.get(f.name, 0)}" required></label>'
        for f in meta.features
    )
    buttons = "".join(
        f'<button type="button" class="ex" data-i="{i}">{html.escape(str(e.get("label")))}</button>'
        for i, e in enumerate(meta.examples)
    )
    # JSON inside <script>: escape "</" so a value can never close the tag.
    examples_json = json.dumps([e.get("features", {}) for e in meta.examples]).replace("</", "<\\/")
    names_json = json.dumps(meta.feature_names).replace("</", "<\\/")
    title = html.escape(meta.model_name)
    return f"""<!doctype html>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
 body{{font:15px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(14rem,1fr));gap:.4rem .8rem}}
 label{{display:flex;flex-direction:column;font-size:.8rem}} label span{{overflow-wrap:anywhere}}
 input{{padding:.3rem}} textarea{{width:100%;min-height:5rem;font:12px monospace}}
 button{{margin:.3rem .3rem 0 0;padding:.45rem .9rem;cursor:pointer}}
 pre{{background:#f4f4f5;padding:1rem;overflow-x:auto}} .muted{{color:#666;font-size:.85rem}}
</style>
<h1>{title}</h1>
<p class="muted">Task: {html.escape(meta.task)} &middot; {len(meta.features)} features &middot;
 <a href="/docs">API docs</a> &middot; <a href="/model">model info</a>.
 Minimal built-in form; the Streamlit dashboard is the full analyst view.</p>
<p>{('Load a held-out example: ' + buttons) if buttons else ''}</p>
<details><summary>Paste a JSON object of feature values</summary>
 <textarea id="paste" placeholder='{{"feature_name": 1.0, ...}}'></textarea>
 <button type="button" id="fill">Fill form</button></details>
<form id="f"><div class="grid">{inputs}</div>
 <button data-ep="/predict">Predict</button><button data-ep="/explain">Predict + explain</button></form>
<pre id="out">Submit the form to get a prediction.</pre>
<script>
const EXAMPLES = {examples_json}, NAMES = {names_json}, form = document.getElementById('f');
const fill = (obj) => NAMES.forEach(n => {{ if (n in obj) form.elements[n].value = obj[n]; }});
document.querySelectorAll('.ex').forEach(b => b.onclick = () => fill(EXAMPLES[b.dataset.i]));
document.getElementById('fill').onclick = () => {{
  try {{ fill(JSON.parse(document.getElementById('paste').value)); }}
  catch (err) {{ document.getElementById('out').textContent = 'Invalid JSON: ' + err; }}
}};
form.onsubmit = async (e) => {{
  e.preventDefault();
  const body = Object.fromEntries(NAMES.map(n => [n, Number(form.elements[n].value)]));
  const res = await fetch(e.submitter.dataset.ep, {{
    method:'POST', headers:{{'Content-Type':'application/json'}}, body: JSON.stringify(body)
  }});
  document.getElementById('out').textContent = 'HTTP ' + res.status + '\\n' + JSON.stringify(await res.json(), null, 2);
}};
</script>"""


app = create_app()
