"""Tests for the endpoints and behaviours added during the revival.

These lock in the things that were previously broken or absent: a health check
distinct from ``/``, honest 503 degradation instead of an uncaught 500, decoded
class labels, and out-of-distribution flagging.
"""

import pytest
from fastapi.testclient import TestClient

SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


@pytest.fixture(scope="module")
def client():
    from backend.app import app

    with TestClient(app) as c:
        yield c


class TestHealthAndReadiness:
    def test_health_is_200_and_reports_a_loaded_model(self, client):
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

    def test_ready_is_200_when_loaded(self, client):
        assert client.get("/ready").status_code == 200

    def test_root_payload_is_unchanged(self, client):
        """Existing clients assert on this exact message."""
        assert client.get("/").json() == {"message": "Iris Intelligence API is running"}


class TestDegradation:
    def test_ready_is_503_without_a_model(self, unloaded_client):
        assert unloaded_client.get("/ready").status_code == 503

    def test_health_stays_200_without_a_model(self, unloaded_client):
        """Liveness must not fail just because no model is loaded -- otherwise an
        orchestrator kills a perfectly healthy process."""
        response = unloaded_client.get("/health")
        assert response.status_code == 200
        assert response.json()["model_loaded"] is False

    def test_predict_is_503_not_500_without_a_model(self, unloaded_client):
        assert unloaded_client.post("/predict", json=SETOSA).status_code == 503


class TestPredictionContract:
    def test_returns_a_decoded_label_not_a_bare_index(self, client):
        body = client.post("/predict", json=SETOSA).json()
        assert body["prediction"] == "setosa"
        assert body["prediction_index"] == 0

    def test_returns_probabilities_that_sum_to_one(self, client):
        probabilities = client.post("/predict", json=SETOSA).json()["probabilities"]
        assert set(probabilities) == {"setosa", "versicolor", "virginica"}
        assert abs(sum(probabilities.values()) - 1.0) < 1e-6

    def test_flags_out_of_distribution_input_without_rejecting_it(self, client):
        payload = {**SETOSA, "petal_length": 8.0}  # above the training max of 6.9
        body = client.post("/predict", json=payload).json()
        assert body["out_of_distribution"] is True
        assert any("outside the training range" in w for w in body["warnings"])

    def test_rejects_absurd_values(self, client):
        assert client.post("/predict", json={**SETOSA, "petal_length": 500}).status_code == 422

    def test_echoes_a_request_id(self, client):
        assert client.post("/predict", json=SETOSA).headers.get("X-Request-ID")


class TestBatch:
    def test_batch_returns_one_prediction_per_instance(self, client):
        body = client.post("/predict/batch", json={"instances": [SETOSA, SETOSA]}).json()
        assert body["count"] == 2
        assert [p["prediction"] for p in body["predictions"]] == ["setosa", "setosa"]

    def test_batch_requires_a_list(self, client):
        assert client.post("/predict/batch", json={"instances": "nope"}).status_code == 422

    def test_batch_over_the_limit_is_413(self, client):
        limit = client.app.state.serving_cfg.get("input", {}).get("max_batch_size", 500)
        response = client.post("/predict/batch", json={"instances": [SETOSA] * (limit + 1)})
        assert response.status_code == 413


class TestIntrospection:
    def test_model_endpoint_exposes_the_schema(self, client):
        body = client.get("/model").json()
        assert body["features"][0]["name"] == "sepal_length"
        assert body["labels"] == ["setosa", "versicolor", "virginica"]
        assert body["schema_confidence"] == "full"

    def test_metrics_endpoint_exposes_prometheus_counters(self, client):
        client.post("/predict", json=SETOSA)
        text = client.get("/metrics").text
        assert "iris_predictions_total" in text
        assert "iris_prediction_latency_seconds" in text

    def test_ui_renders_a_real_form(self, client):
        """The previous /ui was a static string with no inputs at all."""
        html = client.get("/ui").text
        assert "<form" in html
        for feature in ("sepal_length", "petal_width"):
            assert f'name="{feature}"' in html
