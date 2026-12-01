"""Config loading: env interpolation, dotted overrides, and the v1 migration shim."""

import pytest
import yaml

from src.config import ConfigError, apply_overrides, load_config, migrate_legacy


class TestShippedConfig:
    def test_loads(self):
        config = load_config()
        assert config.model["registered_name"] == "IntrusionDetector"
        assert config.get("data.source.type") == "csv"
        assert config.model["steps"][-1]["class"] == "lightgbm.LGBMClassifier"

    @pytest.mark.parametrize("name", ["iris.yaml", "custom_csv.yaml"])
    def test_example_configs_still_validate(self, project_root, name):
        """custom_csv.yaml is the evidence for the zero-Python-edits claim."""
        load_config(project_root / "configs" / "examples" / name)

    def test_cicids_data_dir_env_drives_the_source_path(self, monkeypatch):
        monkeypatch.setenv("CICIDS_DATA_DIR", "/mnt/drive/cic")
        assert load_config().get("data.source.path") == "/mnt/drive/cic/*.csv"

    def test_dotted_get_with_default(self):
        config = load_config()
        assert config.get("nope.not.here", "fallback") == "fallback"

    def test_getitem_kept_for_backwards_compatibility(self):
        config = load_config()
        assert "steps" in config["model"]


class TestOverrides:
    def test_sets_a_nested_value(self):
        cfg = {"data": {"split": {"test_size": 0.2}}}
        apply_overrides(cfg, ["data.split.test_size=0.4"])
        assert cfg["data"]["split"]["test_size"] == 0.4

    def test_addresses_a_pipeline_step_by_name_not_index(self):
        """CI should never have to know a list position."""
        cfg = {"model": {"steps": [{"name": "classifier", "params": {"n_estimators": 100}}]}}
        apply_overrides(cfg, ["model.steps.classifier.params.n_estimators=250"])
        assert cfg["model"]["steps"][0]["params"]["n_estimators"] == 250

    def test_coerces_types(self):
        cfg = {"a": {"b": None}}
        apply_overrides(cfg, ["a.b=true"])
        assert cfg["a"]["b"] is True

    def test_rejects_malformed_override(self):
        with pytest.raises(ConfigError):
            apply_overrides({}, ["no_equals_sign"])

    def test_rejects_unknown_key(self):
        with pytest.raises(ConfigError):
            apply_overrides({"a": {}}, ["a.missing.deeper=1"])


class TestEnvInterpolation:
    def test_default_is_used_when_unset(self, monkeypatch, tmp_path):
        monkeypatch.delenv("SOME_URI", raising=False)
        path = tmp_path / "c.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "version": 2,
                    "experiment": {"name": "x", "tracking_uri": "${SOME_URI:-file:./fallback}"},
                    "data": {"source": {"type": "sklearn"}},
                    "model": {"steps": [{"name": "c", "class": "sklearn.svm.SVC"}]},
                }
            )
        )
        assert load_config(path).get("experiment.tracking_uri") == "file:./fallback"

    def test_env_wins_when_set(self, monkeypatch, tmp_path):
        monkeypatch.setenv("SOME_URI", "http://tracking:5000")
        path = tmp_path / "c.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "version": 2,
                    "experiment": {"name": "x", "tracking_uri": "${SOME_URI:-file:./fallback}"},
                    "data": {"source": {"type": "sklearn"}},
                    "model": {"steps": [{"name": "c", "class": "sklearn.svm.SVC"}]},
                }
            )
        )
        assert load_config(path).get("experiment.tracking_uri") == "http://tracking:5000"


class TestLegacyMigration:
    def test_v1_schema_still_loads(self):
        legacy = {
            "experiment": {"name": "Iris_Classification"},
            "model": {"n_estimators": 100, "max_depth": 5, "random_state": 42},
            "training": {"test_size": 0.2},
        }
        with pytest.warns(DeprecationWarning):
            migrated = migrate_legacy(legacy)
        assert migrated["version"] == 2
        assert migrated["data"]["split"]["test_size"] == 0.2
        classifier = next(s for s in migrated["model"]["steps"] if s["name"] == "classifier")
        assert classifier["params"]["n_estimators"] == 100

    def test_v2_passes_through_untouched(self):
        v2 = {"version": 2, "model": {}}
        assert migrate_legacy(v2) is v2


class TestValidation:
    def test_missing_section_is_rejected(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text(yaml.safe_dump({"version": 2, "data": {}, "experiment": {}}))
        with pytest.raises(ConfigError, match="model"):
            load_config(path)

    def test_step_without_class_is_rejected(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text(
            yaml.safe_dump({"version": 2, "experiment": {}, "data": {}, "model": {"steps": [{"name": "oops"}]}})
        )
        with pytest.raises(ConfigError, match="class"):
            load_config(path)
