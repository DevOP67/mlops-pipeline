"""Shared page chrome and small helpers for the Streamlit pages."""

from __future__ import annotations

import streamlit as st

from dashboard.client import ApiClient, ApiError


def page_setup(title: str) -> None:
    st.set_page_config(page_title=f"{title} · IDS", page_icon=":shield:", layout="wide")


def api_links(api_url: str, mlflow_ui_url: str | None) -> None:
    links = [
        f"[API docs (Swagger)]({api_url.rstrip('/')}/docs)",
        f"[Built-in /ui form]({api_url.rstrip('/')}/ui)",
        f"[Prometheus /metrics]({api_url.rstrip('/')}/metrics)",
    ]
    if mlflow_ui_url:
        links.append(f"[MLflow UI]({mlflow_ui_url})")
    st.markdown(" · ".join(links))


@st.cache_data(ttl=60, show_spinner="Loading model metadata...")
def cached_model(base_url: str) -> dict | None:
    try:
        return ApiClient(base_url).model()
    except (ApiError, OSError, ValueError):
        return None


def require_model(client: ApiClient) -> dict:
    model = cached_model(client.base_url)
    if model is None:
        st.error(
            f"Could not load model metadata from `{client.base_url}`. If the API is on a free tier it may be "
            "waking up -- reload in a minute."
        )
        st.stop()
    return model
