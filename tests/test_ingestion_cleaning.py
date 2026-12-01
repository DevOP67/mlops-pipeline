"""Config-driven cleaning: the features the CIC-IDS2017 config needs, exercised on
a synthetic fixture with the same shape and the same dirt (see
tests/fixtures/make_cicids_tiny.py). Nothing here is CIC-specific code."""

import numpy as np
import pandas as pd
import pytest

from src.components.data_ingestion import DataSourceError, load_dataset
from src.components.preprocessing import Preprocessor, cap_per_class
from src.config import ConfigError, validate
from src.utils.text import slugify
from tests.conftest import FIXTURES_DIR

TINY_GLOB = str(FIXTURES_DIR / "cicids_tiny" / "*.csv")
WEB_ATTACK = "Web Attack \x96 Brute Force"


def _cfg(**data):
    base = {
        "source": {"type": "csv", "path": TINY_GLOB, "options": {"encoding": "latin-1"}},
        "target": "label",
        "normalize_column_names": "slug",
        "split": {"test_size": 0.25, "random_state": 0, "stratify": True},
    }
    base.update(data)
    return {"data": base}


class TestSlugify:
    @pytest.mark.parametrize(
        "raw, expected",
        [(" Flow Bytes/s", "flow_bytes_s"), ("sepal length (cm)", "sepal_length_cm"), (" Label", "label")],
    )
    def test_cases(self, raw, expected):
        assert slugify(raw) == expected

    def test_backend_reexport_is_the_same_function(self):
        from backend.schema_builder import slugify as backend_slugify

        assert backend_slugify is slugify


class TestMultiFileSource:
    def test_glob_concatenates_files_in_sorted_order(self):
        ds = load_dataset(_cfg())
        assert ds.n_rows == 120 + 145
        assert "2 files" in ds.source_uri

    def test_list_of_paths(self):
        files = sorted((FIXTURES_DIR / "cicids_tiny").glob("*.csv"))
        ds = load_dataset(
            _cfg(source={"type": "csv", "path": [str(f) for f in files], "options": {"encoding": "latin-1"}})
        )
        assert ds.n_rows == 265

    def test_glob_with_no_matches_is_a_clear_error(self, tmp_path):
        with pytest.raises(DataSourceError, match="no files match"):
            load_dataset(_cfg(source={"type": "csv", "path": str(tmp_path / "*.csv")}))


class TestColumnNormalization:
    def test_slug_mode_produces_api_friendly_names(self):
        ds = load_dataset(_cfg())
        assert "flow_bytes_s" in ds.feature_names
        assert "destination_port" in ds.feature_names
        assert all(name == slugify(name) for name in ds.feature_names)

    def test_drop_columns_are_written_against_normalized_names(self):
        ds = load_dataset(_cfg(drop_columns=["bwd_psh_flags"]))
        assert "bwd_psh_flags" not in ds.feature_names

    def test_strip_mode(self):
        ds = load_dataset(_cfg(normalize_column_names="strip", target="Label"))
        assert "Flow Bytes/s" in ds.feature_names
        assert "Destination Port" in ds.feature_names

    def test_collision_is_refused_not_silently_merged(self, tmp_path):
        path = tmp_path / "c.csv"
        pd.DataFrame({"a b": [1], "a-b": [2], "y": [0]}).to_csv(path, index=False)
        with pytest.raises(DataSourceError, match="collides"):
            load_dataset(_cfg(source={"type": "csv", "path": str(path)}, target="y"))


class TestCleaning:
    def test_raw_fixture_really_contains_the_dirt(self):
        """Guard: if the fixture lost its inf/dup rows, the tests below would pass vacuously."""
        ds = load_dataset(_cfg())
        assert np.isinf(ds.X.select_dtypes("number").to_numpy()).any()
        assert ds.X.assign(_y=ds.y).duplicated().sum() == 5

    def test_replace_inf_then_dropna_removes_every_non_finite_row(self):
        ds = load_dataset(_cfg(replace_inf=True, dropna=True))
        assert np.isfinite(ds.X.to_numpy(dtype=float)).all()
        assert ds.n_rows == 265 - 5  # rows 0-4 of the Friday file

    def test_drop_duplicates(self):
        ds = load_dataset(_cfg(drop_duplicates=True))
        assert ds.n_rows == 265 - 5
        assert not ds.X.assign(_y=ds.y).duplicated().any()

    def test_target_map_renames_and_merges_labels(self):
        ds = load_dataset(_cfg(target_map={WEB_ATTACK: "WebAttack", "PortScan": "Recon", "DDoS": "Recon"}))
        assert set(ds.y.unique()) == {"BENIGN", "WebAttack", "Recon"}

    def test_target_map_null_drops_the_class(self):
        ds = load_dataset(_cfg(target_map={WEB_ATTACK: None}))
        assert WEB_ATTACK not in set(ds.y)
        assert ds.n_rows == 265 - 30
        assert len(ds.X) == len(ds.y)


class TestTrainOnlyCap:
    def _cleaned(self, **split):
        cfg = _cfg(
            replace_inf=True,
            dropna=True,
            drop_duplicates=True,
            split={"test_size": 0.25, "random_state": 0, "stratify": True, **split},
        )
        return cfg, load_dataset(cfg)

    def test_cap_limits_train_classes_and_leaves_test_alone(self):
        cfg, ds = self._cleaned(train_max_per_class=20)
        uncapped = Preprocessor(_cfg(**{**cfg["data"], "split": {**cfg["data"]["split"], "train_max_per_class": None}}))
        base = uncapped.process(ds)
        capped = Preprocessor(cfg).process(ds)

        assert capped.y_train.value_counts().max() <= 20
        # Classes already under the cap are kept whole.
        small = base.y_train.value_counts()
        for label, n in small.items():
            assert capped.y_train.value_counts()[label] == min(n, 20)
        # The test split is byte-for-byte what it would have been without the cap.
        pd.testing.assert_series_equal(capped.y_test, base.y_test)
        pd.testing.assert_frame_equal(capped.X_test, base.X_test)

    def test_cap_is_deterministic(self):
        cfg, ds = self._cleaned(train_max_per_class=15)
        a = Preprocessor(cfg).process(ds)
        b = Preprocessor(cfg).process(ds)
        assert list(a.X_train.index) == list(b.X_train.index)

    def test_cap_rejects_non_positive(self):
        X = pd.DataFrame({"a": [1, 2]})
        with pytest.raises(ValueError):
            cap_per_class(X, pd.Series([0, 1]), 0)


class TestValidation:
    def _cfg(self, **data):
        return {
            "experiment": {"name": "x"},
            "model": {"steps": [{"name": "c", "class": "sklearn.dummy.DummyClassifier"}]},
            **_cfg(**data),
        }

    def test_accepts_the_new_keys(self):
        validate(self._cfg(target_map={"a": "b"}, split={"train_max_per_class": 10}))

    @pytest.mark.parametrize(
        "data",
        [
            {"normalize_column_names": "kebab"},
            {"target_map": ["not", "a", "mapping"]},
            {"split": {"train_max_per_class": 0}},
            {"split": {"train_max_per_class": True}},
            {"source": {"type": "csv", "path": 42}},
        ],
    )
    def test_rejects_bad_values(self, data):
        with pytest.raises(ConfigError):
            validate(self._cfg(**data))
