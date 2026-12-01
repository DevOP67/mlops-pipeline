"""Drift monitoring: input readers (no Evidently needed) and the drift check itself."""

import json

import numpy as np
import pandas as pd
import pytest

from src.monitoring.io import REFERENCE_PREDICTION, DriftInputError, align, read_current, read_prediction_log


def _evidently_available() -> bool:
    # Not importorskip: on Python 3.11.0 the import raises KeyError (a typing
    # bug fixed in 3.11.1), not ImportError.
    try:
        import evidently  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


needs_evidently = pytest.mark.skipif(not _evidently_available(), reason="evidently not importable here")


@pytest.fixture
def reference():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "flow_duration": rng.gamma(2.0, 1000.0, 800),
            "flow_bytes_s": rng.lognormal(5, 1, 800),
            "destination_port": rng.choice([80, 443, 22], 800),
            "__label__": "BENIGN",
            REFERENCE_PREDICTION: "BENIGN",
        }
    )


class TestReaders:
    def test_prediction_log_round_trip(self, tmp_path):
        path = tmp_path / "p.jsonl"
        lines = [
            {"event": "prediction", "features": {"a": 1.0, "b": 2.0}, "label": "DDoS"},
            {"event": "http_request", "path": "/health"},
            {"event": "prediction", "features": {"a": 3.0, "b": 4.0}, "label": "BENIGN"},
        ]
        path.write_text("\n".join(json.dumps(x) for x in lines) + "\n\n")
        frame = read_prediction_log(path)
        assert list(frame["a"]) == [1.0, 3.0]
        assert list(frame[REFERENCE_PREDICTION]) == ["DDoS", "BENIGN"]

    def test_malformed_line_names_its_number(self, tmp_path):
        path = tmp_path / "p.jsonl"
        path.write_text('{"event": "prediction", "features": {"a": 1}}\n{not json\n')
        with pytest.raises(DriftInputError, match=":2 "):
            read_prediction_log(path)

    def test_csv_with_raw_cic_headers_is_slugged(self, tmp_path):
        path = tmp_path / "c.csv"
        pd.DataFrame({" Flow Duration": [1.0], "Flow Bytes/s": [2.0]}).to_csv(path, index=False)
        assert list(read_current(path, normalize="slug").columns) == ["flow_duration", "flow_bytes_s"]

    def test_unknown_format(self, tmp_path):
        path = tmp_path / "x.xlsx"
        path.write_bytes(b"")
        with pytest.raises(DriftInputError, match="Unsupported"):
            read_current(path)

    def test_align_ignores_bookkeeping_columns_and_reports_no_overlap(self, reference):
        assert align(reference, reference) == ["flow_duration", "flow_bytes_s", "destination_port"]
        with pytest.raises(DriftInputError, match="No feature columns in common"):
            align(reference, pd.DataFrame({"other": [1]}))


class TestApiWritesALogTheMonitorCanRead:
    def test_prediction_log_path(self, tmp_path, monkeypatch):
        log = tmp_path / "logs" / "predictions.jsonl"
        monkeypatch.setenv("PREDICTION_LOG_PATH", str(log))
        from fastapi.testclient import TestClient

        from backend.app import create_app

        payload = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
        with TestClient(create_app()) as client:
            for _ in range(3):
                assert client.post("/predict", json=payload).status_code == 200
        frame = read_current(log)
        assert len(frame) == 3
        assert frame["sepal_length"].tolist() == [5.1, 5.1, 5.1]


@needs_evidently
class TestDriftCheck:
    def test_same_distribution_is_not_drift(self, reference, tmp_path):
        from src.pipeline.drift import run_drift

        rng = np.random.default_rng(1)
        current = reference.sample(400, random_state=1).copy()
        current["flow_duration"] = rng.gamma(2.0, 1000.0, 400)
        summary = run_drift(reference, current, max_drift_share=0.3, out_dir=str(tmp_path))
        assert summary.drift_detected is False
        assert summary.n_columns == 3
        assert summary.html_path and (tmp_path / summary.html_path.split("\\")[-1].split("/")[-1]).exists()

    def test_shifted_traffic_is_drift(self, reference):
        from src.pipeline.drift import run_drift

        rng = np.random.default_rng(2)
        current = pd.DataFrame(
            {
                "flow_duration": rng.gamma(2.0, 50.0, 400),  # flood: tiny flows
                "flow_bytes_s": rng.lognormal(11, 1, 400),  # very high rate
                "destination_port": np.full(400, 80),
            }
        )
        summary = run_drift(reference, current, max_drift_share=0.3)
        assert summary.drift_detected is True
        assert {"flow_duration", "flow_bytes_s"} <= set(summary.drifted_columns)
        assert summary.n_drifted >= 2

    def test_cli_exit_codes(self, reference, tmp_path):
        from src.pipeline.drift import main

        ref_path = tmp_path / "reference.parquet"
        reference.to_parquet(ref_path)
        same = tmp_path / "same.parquet"
        reference.drop(columns=["__label__"]).to_parquet(same)

        assert main(["--current", str(same), "--reference", str(ref_path), "--out", str(tmp_path / "r")]) == 0
        assert main(["--current", str(tmp_path / "missing.csv"), "--reference", str(ref_path)]) == 2
