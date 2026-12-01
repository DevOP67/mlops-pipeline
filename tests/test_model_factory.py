"""Tests for config-driven estimator resolution.

The negative cases matter most: retrain.yml builds config values from
workflow_dispatch inputs, so a dotted path is semi-untrusted input.
"""

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.components.model_factory import (
    EstimatorTypeError,
    UnsafeImportError,
    build_pipeline,
    describe_pipeline,
    resolve_class,
)


class TestAllowlist:
    def test_resolves_an_allowed_estimator(self):
        assert resolve_class("sklearn.ensemble.RandomForestClassifier") is RandomForestClassifier

    def test_rejects_a_module_outside_the_allowlist(self):
        with pytest.raises(UnsafeImportError):
            resolve_class("os.system")

    def test_rejects_dunder_traversal(self):
        with pytest.raises(UnsafeImportError):
            resolve_class("sklearn.ensemble.__loader__")

    def test_rejects_non_dotted_input(self):
        for bad in ("sklearn", "sklearn.ensemble; import os", "", "  "):
            with pytest.raises(UnsafeImportError):
                resolve_class(bad)

    def test_rejects_a_function_that_is_not_an_estimator(self):
        with pytest.raises(EstimatorTypeError):
            resolve_class("sklearn.metrics.accuracy_score")

    def test_allowlist_is_checked_before_import(self):
        """A denied path must never reach import_module, because importing a
        module executes its top-level code."""
        import src.components.model_factory as factory

        called = []
        original = factory.importlib.import_module
        factory.importlib.import_module = lambda *a, **k: called.append(a) or original(*a, **k)
        try:
            with pytest.raises(UnsafeImportError):
                resolve_class("os.path.join")
        finally:
            factory.importlib.import_module = original
        assert called == []

    def test_custom_prefix_widens_the_allowlist(self):
        with pytest.raises(UnsafeImportError):
            resolve_class("sklearn.svm.SVC", allowed_prefixes=("xgboost.",))
        assert resolve_class("sklearn.svm.SVC", allowed_prefixes=("sklearn.svm.",)).__name__ == "SVC"


class TestPipelineBuilding:
    def test_builds_from_config(self):
        cfg = {
            "steps": [
                {"name": "scaler", "class": "sklearn.preprocessing.StandardScaler", "params": {}},
                {
                    "name": "classifier",
                    "class": "sklearn.linear_model.LogisticRegression",
                    "params": {"max_iter": 500},
                },
            ]
        }
        pipe = build_pipeline(cfg)
        assert isinstance(pipe, Pipeline)
        assert [n for n, _ in pipe.steps] == ["scaler", "classifier"]
        assert pipe.named_steps["classifier"].max_iter == 500

    def test_single_step_is_still_wrapped_in_a_pipeline(self):
        cfg = {"steps": [{"name": "clf", "class": "sklearn.tree.DecisionTreeClassifier", "params": {}}]}
        assert isinstance(build_pipeline(cfg), Pipeline)

    def test_describe_flattens_params_for_mlflow(self):
        cfg = {"steps": [{"name": "clf", "class": "sklearn.tree.DecisionTreeClassifier", "params": {"max_depth": 3}}]}
        described = build_pipeline(cfg)
        flat = describe_pipeline(described)
        assert flat["clf__max_depth"] == 3
        assert flat["clf__class"].endswith("DecisionTreeClassifier")
        assert all(isinstance(v, (str, int, float, bool)) or v is None for v in flat.values())
