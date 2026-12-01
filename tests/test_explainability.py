"""Explainability: exactness, shape handling, and the /explain endpoint."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.components.explainability import ExplanationUnavailable, contributions, explain_row, global_importance

lightgbm = pytest.importorskip("lightgbm")


def _lgbm(**kw):
    return lightgbm.LGBMClassifier(n_estimators=15, num_leaves=7, min_child_samples=5, verbose=-1, random_state=0, **kw)


@pytest.fixture(scope="module")
def iris_frame():
    bunch = load_iris(as_frame=True)
    X = bunch.data.rename(columns=lambda c: c.replace(" (cm)", "").replace(" ", "_"))
    y = bunch.target.map(dict(enumerate(bunch.target_names)))  # string labels, like the IDS model
    return X, y


@pytest.fixture(scope="module")
def multiclass_model(iris_frame):
    X, y = iris_frame
    return Pipeline([("classifier", _lgbm())]).fit(X, y)


class TestExactness:
    def test_base_plus_contributions_equals_raw_margin(self, multiclass_model, iris_frame):
        X, _ = iris_frame
        classes, base, contrib = contributions(multiclass_model, X)
        raw = multiclass_model.steps[-1][1].predict(X, raw_score=True)
        np.testing.assert_allclose(base + contrib.sum(axis=2), raw, rtol=1e-6, atol=1e-6)
        assert classes == ["setosa", "versicolor", "virginica"]

    def test_feature_wise_scaler_keeps_attributions_one_to_one(self, iris_frame):
        X, y = iris_frame
        model = Pipeline([("scaler", StandardScaler()), ("classifier", _lgbm())]).fit(X, y)
        _, base, contrib = contributions(model, X)
        raw = model.steps[-1][1].predict(model.steps[0][1].transform(X), raw_score=True)
        assert contrib.shape == (len(X), 3, X.shape[1])
        np.testing.assert_allclose(base + contrib.sum(axis=2), raw, rtol=1e-6, atol=1e-6)

    def test_binary_margin_sign_follows_the_explained_class(self, iris_frame):
        X, y = iris_frame
        yb = (y == "setosa").map({True: "attack", False: "benign"})
        model = Pipeline([("classifier", _lgbm())]).fit(X, yb)
        row = X.iloc[[0]]
        pos = explain_row(model, row, predicted="benign", top_k=4)
        neg = explain_row(model, row, predicted="attack", top_k=4)
        assert pos["raw_score"] == pytest.approx(-neg["raw_score"], abs=1e-6)


class TestExplainRow:
    def test_top_k_sorted_by_absolute_contribution(self, multiclass_model, iris_frame):
        X, _ = iris_frame
        out = explain_row(multiclass_model, X.iloc[[100]], predicted="virginica", top_k=3)
        mags = [abs(f["contribution"]) for f in out["top_features"]]
        assert len(mags) == 3 and mags == sorted(mags, reverse=True)
        assert out["output_space"] == "raw_score"

    def test_unknown_class_is_refused(self, multiclass_model, iris_frame):
        X, _ = iris_frame
        with pytest.raises(ExplanationUnavailable):
            explain_row(multiclass_model, X.iloc[[0]], predicted="not-a-class")

    def test_non_lightgbm_models_are_refused_not_approximated(self, iris_frame):
        from sklearn.ensemble import RandomForestClassifier

        X, y = iris_frame
        model = Pipeline([("classifier", RandomForestClassifier(n_estimators=5, random_state=0))]).fit(X, y)
        with pytest.raises(ExplanationUnavailable, match="only LightGBM"):
            contributions(model, X)

    def test_feature_remapping_steps_are_refused(self, iris_frame):
        from sklearn.decomposition import PCA

        X, y = iris_frame
        model = Pipeline([("pca", PCA(n_components=2)), ("classifier", _lgbm())]).fit(X, y)
        with pytest.raises(ExplanationUnavailable, match="maps 4 features to 2"):
            contributions(model, X)


class TestGlobalImportance:
    def test_shape_and_ranking(self, multiclass_model, iris_frame):
        X, _ = iris_frame
        imp = global_importance(multiclass_model, X, max_rows=50)
        assert imp["n_rows"] == 50
        assert set(imp["per_class"]) == {"setosa", "versicolor", "virginica"}
        overall = list(imp["overall"].values())
        assert overall == sorted(overall, reverse=True)


class TestExplainEndpoint:
    def test_iris_fixture_model_is_random_forest_so_501(self, client):
        """The session fixture serves the Iris RandomForest: /explain must say so, not guess."""
        payload = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
        response = client.post("/explain", json=payload)
        assert response.status_code == 501
        assert response.json()["detail"]["error"] == "explanation_unavailable"

    def test_validation_still_applies(self, client):
        assert client.post("/explain", json={"sepal_length": 5.1}).status_code == 422


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from backend.app import create_app

    with TestClient(create_app()) as c:
        yield c


def test_frame_helper_shape(iris_frame):
    X, _ = iris_frame
    assert isinstance(X, pd.DataFrame) and X.shape[1] == 4
