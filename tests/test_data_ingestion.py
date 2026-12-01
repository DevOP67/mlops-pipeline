"""Tests for the ingestion layer -- the file that was 0 bytes until this refactor."""

import pandas as pd
import pytest

from src.components.data_ingestion import DataIngestion, DataSourceError, load_dataset


def _cfg(**data):
    base = {
        "source": {"type": "sklearn", "dataset": "iris"},
        "target": "target",
        "split": {"test_size": 0.2, "random_state": 42},
    }
    base.update(data)
    return {"data": base}


class TestSklearnSource:
    def test_loads_iris(self):
        ds = load_dataset(_cfg())
        assert ds.n_rows == 150
        assert ds.X.shape == (150, 4)
        assert isinstance(ds.X, pd.DataFrame)
        assert ds.class_labels == ["setosa", "versicolor", "virginica"]

    def test_rename_map_drives_the_public_field_names(self):
        ds = load_dataset(_cfg(rename_columns={"sepal length (cm)": "sepal_length"}))
        assert "sepal_length" in ds.feature_names
        assert "sepal length (cm)" not in ds.feature_names

    def test_rejects_unknown_dataset(self):
        with pytest.raises(DataSourceError):
            load_dataset(_cfg(source={"type": "sklearn", "dataset": "not_a_dataset"}))

    def test_rejects_unknown_source_type(self):
        with pytest.raises(DataSourceError):
            load_dataset(_cfg(source={"type": "carrier_pigeon"}))


class TestTabularSource:
    @pytest.fixture
    def csv_path(self, tmp_path):
        frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [4.0, 3.0, 2.0, 1.0], "label": [0, 1, 0, 1]})
        path = tmp_path / "data.csv"
        frame.to_csv(path, index=False)
        return path

    def test_round_trips_a_csv(self, csv_path):
        ds = load_dataset(_cfg(source={"type": "csv", "path": str(csv_path)}, target="label"))
        assert ds.n_rows == 4
        assert ds.feature_names == ["a", "b"]
        assert ds.target_name == "label"

    def test_drop_columns(self, csv_path):
        ds = load_dataset(_cfg(source={"type": "csv", "path": str(csv_path)}, target="label", drop_columns=["b"]))
        assert ds.feature_names == ["a"]

    def test_feature_selection(self, csv_path):
        ds = load_dataset(_cfg(source={"type": "csv", "path": str(csv_path)}, target="label", features=["b"]))
        assert ds.feature_names == ["b"]

    def test_missing_file_is_a_clear_error(self, tmp_path):
        with pytest.raises(DataSourceError, match="not found"):
            load_dataset(_cfg(source={"type": "csv", "path": str(tmp_path / "nope.csv")}, target="label"))

    def test_missing_target_names_the_available_columns(self, csv_path):
        with pytest.raises(DataSourceError, match="not present"):
            load_dataset(_cfg(source={"type": "csv", "path": str(csv_path)}, target="churned"))

    def test_parquet_round_trip(self, tmp_path):
        pytest.importorskip("pyarrow")
        frame = pd.DataFrame({"x": [1.0, 2.0], "y": [0, 1]})
        path = tmp_path / "d.parquet"
        frame.to_parquet(path)
        ds = load_dataset(_cfg(source={"type": "parquet", "path": str(path)}, target="y"))
        assert ds.feature_names == ["x"]


class TestSwappingDatasets:
    def test_a_different_sklearn_dataset_needs_no_code_change(self):
        """The headline claim: only config changes."""
        ds = DataIngestion(_cfg(source={"type": "sklearn", "dataset": "wine"})).load()
        assert ds.n_rows == 178
        assert len(ds.feature_names) == 13
