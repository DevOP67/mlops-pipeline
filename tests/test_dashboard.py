"""Dashboard pages, run headlessly with Streamlit's AppTest against a real API.

The API is a real uvicorn server on a free port, serving the IDS model trained
on the synthetic fixture, so the pages exercise their actual HTTP client code.
Skipped when the dashboard extra is not installed.
"""

import socket
import threading
import time

import pytest

from tests.conftest import PROJECT_ROOT

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = PROJECT_ROOT / "dashboard"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live_api(ids_artifacts):
    import uvicorn

    _, model_path = ids_artifacts
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_PATH", str(model_path))
    mp.setenv("MODEL_METADATA_PATH", str(model_path.parent / "metadata.json"))
    from backend.app import create_app

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started:
        if time.time() > deadline:
            pytest.fail("uvicorn did not start")
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)
    mp.undo()


@pytest.fixture
def dashboard_env(live_api, ids_artifacts, monkeypatch):
    _, model_path = ids_artifacts
    monkeypatch.setenv("API_URL", live_api)
    monkeypatch.setenv("ARTIFACTS_DIR", str(model_path.parent.parent))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    return live_api


def _run(page: str) -> AppTest:
    at = AppTest.from_file(str(PAGES / page), default_timeout=60)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [m.value for m in at.caption] + [m.value for m in at.subheader]
    parts += [str(m.value) for m in at.metric] + [str(m.label) for m in at.metric]
    parts += [str(e.value) for e in at.success] + [str(e.value) for e in at.error]
    return "\n".join(parts)


class TestHome:
    def test_shows_status_and_model(self, dashboard_env):
        at = _run("Home.py")
        text = _text(at)
        assert "IntrusionDetector" in text
        assert "up" in text

    def test_api_down_is_a_message_not_a_crash(self, monkeypatch):
        monkeypatch.setenv("API_URL", f"http://127.0.0.1:{_free_port()}")
        monkeypatch.setenv("API_TIMEOUT_S", "2")
        at = _run("Home.py")
        assert "unreachable" in _text(at)


class TestDetect:
    def test_example_flow_is_scored_and_explained(self, dashboard_env):
        at = _run("pages/1_Detect.py")
        analyze = next(b for b in at.button if b.label == "Analyze flow")
        analyze.click().run()
        assert not at.exception, [e.message for e in at.exception]
        text = _text(at)
        assert "Confidence" in text
        assert "strongest factor" in text
        assert any(label in text for label in ("BENIGN", "DDoS", "PortScan", "WebAttack"))

    def test_csv_row_with_raw_headers(self, dashboard_env, ids_artifacts):
        result, _ = ids_artifacts
        example = result.metadata.examples[0]["features"]
        # Raw CIC-style headers (leading space, slash) must map onto API field names.
        header = ",".join(" " + name.replace("_s", "/s").replace("_", " ").title() for name in example)
        row = ",".join(str(v) for v in example.values())
        at = _run("pages/1_Detect.py")
        at.radio[0].set_value("Paste CSV row").run()
        at.text_area[0].input(f"{header}\n{row}").run()
        next(b for b in at.button if b.label == "Analyze flow").click().run()
        assert not at.exception, [e.message for e in at.exception]
        assert "Confidence" in _text(at)


class TestModelPage:
    def test_renders_report_matrix_and_importance(self, dashboard_env):
        at = _run("pages/2_Model_and_Experiments.py")
        text = _text(at)
        assert "Per-class report" in text
        assert "Confusion matrix" in text
        assert "Mean |SHAP|" in text
        # No tracking server and no runs.json in the fixture bundle: says so.
        assert any("No experiment runs" in str(w.value) for w in at.warning)


class TestMonitor:
    def test_renders_upload_prompt(self, dashboard_env):
        at = _run("pages/3_Monitor.py")
        assert "prediction log" in _text(at)


class TestClientCheck:
    def test_check_succeeds_against_live_api(self, dashboard_env):
        from dashboard.client import main

        assert main(["--check"]) == 0

    def test_check_fails_cleanly_when_api_is_down(self, monkeypatch):
        from dashboard.client import main

        monkeypatch.setenv("API_TIMEOUT_S", "2")
        monkeypatch.setenv("API_URL", f"http://127.0.0.1:{_free_port()}")
        assert main(["--check"]) == 1
