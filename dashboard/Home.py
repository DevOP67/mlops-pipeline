"""Dashboard entry page: system status and the map of the app flow.

    streamlit run dashboard/Home.py
"""

import os
import sys
from pathlib import Path

import streamlit as st

# `streamlit run dashboard/Home.py` puts dashboard/ on sys.path, not the repo
# root; the pages import `dashboard.*` and `src.*` from the root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard.client import ApiClient, ApiError, mlflow_runs  # noqa: E402
from dashboard.ui import api_links, page_setup  # noqa: E402

page_setup("Overview")

st.title("Network Intrusion Detection")
st.caption(
    "LightGBM on CIC-IDS2017, served by a FastAPI container, explained with exact TreeSHAP, "
    "monitored for drift with Evidently, tracked in MLflow."
)

client = ApiClient()
col_api, col_model, col_mlflow = st.columns(3)

try:
    health = client.health()
    col_api.metric("Inference API", "up" if health.get("status") == "ok" else "degraded")
    col_api.caption(f"`{client.base_url}` · version `{(health.get('version') or 'dev')[:12]}`")
    model = client.model() if health.get("model_loaded") else None
except (ApiError, OSError, ValueError) as exc:
    col_api.metric("Inference API", "unreachable")
    col_api.caption(f"`{client.base_url}`: {exc}")
    st.info(
        "The API may be waking up -- free-tier instances sleep when idle and the first request can take "
        "up to a minute. Reload in a moment."
    )
    model = None

if model:
    col_model.metric("Model", model["name"])
    col_model.caption(f"{len(model['features'])} features · {len(model.get('classes') or [])} classes")
else:
    col_model.metric("Model", "not loaded")

runs, source = mlflow_runs()
col_mlflow.metric("MLflow runs", len(runs))
col_mlflow.caption({"none": "no tracking server, no snapshot"}.get(source, source))

st.divider()
st.subheader("Where to go")
st.markdown(
    """
| Page | What it does | Backed by |
|---|---|---|
| **Detect** | Score one network flow and see *why*: top SHAP contributions | `POST /explain` |
| **Model & Experiments** | Held-out metrics, per-class report, confusion matrix, run history | `GET /model`, MLflow |
| **Monitor** | Score a batch of flows; check it for drift against training data | `/predict/batch`, Evidently |
"""
)
api_links(client.base_url, os.getenv("MLFLOW_UI_URL"))

if model and model.get("metrics"):
    st.subheader("Held-out metrics")
    st.caption(
        "Measured on the stratified test split, which keeps the real class mix. "
        "Accuracy is shown but carries little signal at ~80% benign traffic -- see per-class recall."
    )
    cols = st.columns(len(model["metrics"]))
    for col, (name, value) in zip(cols, model["metrics"].items()):
        col.metric(name, f"{value:.4f}")
