"""The headline CIC-IDS2017 config, trained end-to-end on the synthetic fixture.

This proves the config's wiring (glob, latin-1, slug names, label map, cleaning,
train-only cap, LightGBM, string labels through serving) -- not model quality.
Metrics on 265 synthetic rows mean nothing and are deliberately not asserted.
"""

import pytest

pytest.importorskip("lightgbm")


class TestHeadlineConfigTrains:
    def test_labels_are_cleaned_strings(self, ids_artifacts):
        result, _ = ids_artifacts
        assert set(result.metadata.target.classes) == {"BENIGN", "DDoS", "PortScan", "WebAttack"}

    def test_feature_schema_uses_slugged_names_minus_dropped(self, ids_artifacts):
        result, _ = ids_artifacts
        names = result.metadata.feature_names
        assert "flow_bytes_s" in names
        assert "label" not in names
        assert "bwd_psh_flags" not in names  # constant column, dropped by config

    def test_estimator_is_lightgbm_with_no_scaler(self, ids_artifacts):
        result, _ = ids_artifacts
        assert [name for name, _ in result.model.steps] == ["classifier"]
        assert type(result.model.steps[-1][1]).__module__.startswith("lightgbm")


class TestHeadlineModelServes:
    @pytest.fixture
    def client(self, ids_artifacts, monkeypatch):
        _, model_path = ids_artifacts
        monkeypatch.setenv("MODEL_PATH", str(model_path))
        monkeypatch.setenv("MODEL_METADATA_PATH", str(model_path.parent / "metadata.json"))
        from fastapi.testclient import TestClient

        from backend.app import create_app

        with TestClient(create_app()) as client:
            yield client

    def test_predict_returns_a_string_label_and_probabilities(self, client):
        example = client.get("/model").json()
        payload = {f["name"]: f["training_range"][0] for f in example["features"]}
        body = client.post("/predict", json=payload).json()
        assert body["prediction"] in {"BENIGN", "DDoS", "PortScan", "WebAttack"}
        assert set(body["probabilities"]) == {"BENIGN", "DDoS", "PortScan", "WebAttack"}
        assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)

    def test_model_exposes_real_examples_and_global_importance(self, client):
        info = client.get("/model").json()
        assert {e["label"] for e in info["examples"]} == {"BENIGN", "DDoS", "PortScan", "WebAttack"}
        assert info["global_importance"]["method"] == "tree_shap_native"
        assert set(info["global_importance"]["overall"]) == {f["name"] for f in info["features"]}

    def test_explain_on_an_example_row(self, client):
        example = client.get("/model").json()["examples"][0]
        body = client.post("/explain?top_k=3", json=example["features"]).json()
        explanation = body["explanation"]
        assert explanation["explained_class"] == body["prediction"]
        assert len(explanation["top_features"]) == 3
        total = explanation["base_value"] + sum(f["contribution"] for f in explanation["top_features"])
        assert isinstance(total, float)
        assert body["model"]["name"] == "IntrusionDetector"

    def test_ui_offers_held_out_examples_and_explain(self, client):
        page = client.get("/ui").text
        assert 'class="ex"' in page and "DDoS" in page
        assert 'data-ep="/explain"' in page
        assert page.count('type="number"') == len(client.get("/model").json()["features"])

    def test_extreme_traffic_is_scored_and_flagged_not_rejected(self, client):
        """Attacks are unusual traffic; the IDS model's serving policy is flag, not 422."""
        features = client.get("/model").json()["features"]
        payload = {f["name"]: f["training_range"][1] * 100 + 1 for f in features}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert response.json()["out_of_distribution"] is True
