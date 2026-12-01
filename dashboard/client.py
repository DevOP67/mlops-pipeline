"""Data access for the dashboard: the inference API, MLflow, and the model bundle.

One module, three sources, each with an honest fallback:

* **API** (``API_URL``) -- predictions, explanations, model metadata. Required.
* **MLflow** (``MLFLOW_TRACKING_URI``) -- live experiment history when a
  tracking server is reachable (local ``docker compose``); otherwise the
  ``runs.json`` snapshot shipped in the model release bundle, labelled as such.
* **Bundle** (``ARTIFACTS_DIR``) -- reference sample for drift, confusion
  matrix, per-class report: files the API does not serve.

``python -m dashboard.client --check`` exits 0 iff the API is reachable and has
a model loaded -- the CI smoke test runs it inside the dashboard container to
prove the two containers can talk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

DEFAULT_API_URL = "http://localhost:8000"


def _timeout() -> float:
    # Read per call, not at import: Streamlit keeps modules imported across
    # reruns, so an import-time read would freeze the first value forever.
    # Default is generous because a sleeping free-tier instance takes ~a minute.
    return float(os.getenv("API_TIMEOUT_S", "60"))


class ApiError(RuntimeError):
    def __init__(self, status: int, detail: Any) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


@dataclass
class ApiClient:
    base_url: str = field(default_factory=lambda: os.getenv("API_URL", DEFAULT_API_URL))

    def _url(self, path: str) -> str:
        return self.base_url.rstrip("/") + path

    def _get(self, path: str) -> dict:
        response = requests.get(self._url(path), timeout=_timeout())
        return self._json(response)

    def _post(self, path: str, payload: dict, params: dict | None = None) -> dict:
        response = requests.post(self._url(path), json=payload, params=params, timeout=_timeout())
        return self._json(response)

    @staticmethod
    def _json(response: requests.Response) -> dict:
        try:
            body = response.json()
        except ValueError:
            body = response.text
        if not response.ok:
            detail = body.get("detail", body) if isinstance(body, dict) else body
            raise ApiError(response.status_code, detail)
        return body

    def health(self) -> dict:
        return self._get("/health")

    def model(self) -> dict:
        return self._get("/model")

    def predict(self, payload: dict) -> dict:
        return self._post("/predict", payload)

    def explain(self, payload: dict, top_k: int = 8) -> dict:
        return self._post("/explain", payload, params={"top_k": top_k})

    def predict_batch(self, rows: list[dict], chunk: int = 500) -> list[dict]:
        out: list[dict] = []
        for start in range(0, len(rows), chunk):
            out.extend(self._post("/predict/batch", {"instances": rows[start : start + chunk]})["predictions"])
        return out


# ---------------------------------------------------------------------------
# Bundle files
# ---------------------------------------------------------------------------


def artifacts_dir() -> Path:
    return Path(os.getenv("ARTIFACTS_DIR", "artifacts"))


def bundle_json(name: str) -> Any | None:
    path = artifacts_dir() / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def reference_path() -> Path:
    return artifacts_dir() / "reference.parquet"


# ---------------------------------------------------------------------------
# MLflow: live if reachable, snapshot otherwise
# ---------------------------------------------------------------------------


def experiment_name() -> str:
    try:
        from src.config import load_config

        return load_config().get("experiment.name", "Default")
    except Exception:  # noqa: BLE001
        return "Default"


def mlflow_runs(limit: int = 50) -> tuple[list[dict], str]:
    """Return ``(runs, source)`` where source is ``"live: <uri>"``, ``"snapshot"`` or ``"none"``."""
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if uri:
        try:
            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri=uri)
            exp = client.get_experiment_by_name(experiment_name())
            if exp is not None:
                runs = client.search_runs(
                    [exp.experiment_id], max_results=limit, order_by=["attributes.start_time DESC"]
                )
                return [
                    {
                        "run_id": r.info.run_id,
                        "start_time": r.info.start_time,
                        "status": r.info.status,
                        "params": dict(r.data.params),
                        "metrics": dict(r.data.metrics),
                    }
                    for r in runs
                ], f"live: {uri}"
        except Exception:  # noqa: BLE001 - fall back to the snapshot
            pass
    snapshot = bundle_json("runs.json")
    if snapshot:
        return snapshot, "snapshot"
    return [], "none"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dashboard connectivity check")
    parser.add_argument("--check", action="store_true", help="Exit 0 iff the API is reachable with a model loaded")
    args = parser.parse_args(argv)
    if not args.check:
        parser.print_help()
        return 0
    client = ApiClient()
    try:
        health = client.health()
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: cannot reach API at {client.base_url}: {exc}", file=sys.stderr)
        return 1
    if not health.get("model_loaded"):
        print(f"FAIL: API at {client.base_url} has no model loaded", file=sys.stderr)
        return 1
    print(f"OK: API at {client.base_url} is up with a model loaded ({health.get('model_source')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
