"""Out-of-band model release: package -> lock -> fetch, and the promotion gate."""

import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

from tests.conftest import PROJECT_ROOT


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package_model = _load("package_model")
fetch_model = _load("fetch_model")
check_metrics = _load("check_metrics")


@pytest.fixture
def artifacts(tmp_path) -> Path:
    root = tmp_path / "artifacts"
    (root / "models").mkdir(parents=True)
    (root / "models" / "model.pkl").write_bytes(b"\x80\x04not-really-a-pickle")
    (root / "models" / "metadata.json").write_text(
        json.dumps({"model_name": "IntrusionDetector", "target": {"classes": ["BENIGN", "DDoS"]}, "created_at": "t"})
    )
    (root / "metrics.json").write_text(json.dumps({"primary_metric": "f1_macro", "primary_value": 0.91, "n_test": 9}))
    (root / "reference.parquet").write_bytes(b"PAR1")
    return root


def _package(artifacts: Path, tmp_path: Path) -> tuple[Path, Path]:
    lock_path = tmp_path / "model.lock.json"
    out = tmp_path / "dist"
    bundle_path = out / "model-test.tar.gz"
    rc = package_model.main(
        [
            "--tag",
            "model-test",
            "--artifacts",
            str(artifacts),
            "--out",
            str(out),
            "--lock",
            str(lock_path),
            "--url",
            str(bundle_path),  # a local path: fetch_model accepts it, like a file:// URL
            "--no-runs",
        ]
    )
    assert rc == 0
    return bundle_path, lock_path


class TestRoundTrip:
    def test_package_then_fetch_reproduces_the_artifacts(self, artifacts, tmp_path):
        _, lock_path = _package(artifacts, tmp_path)
        lock = json.loads(lock_path.read_text())
        assert lock["model_name"] == "IntrusionDetector"
        assert lock["primary_value"] == 0.91
        assert "reference.parquet" in lock["files"]

        dest = tmp_path / "fetched"
        assert fetch_model.main(["--lock", str(lock_path), "--dest", str(dest)]) == 0
        assert (dest / "models" / "model.pkl").read_bytes() == (artifacts / "models" / "model.pkl").read_bytes()
        assert (dest / "metrics.json").exists()

    def test_tampered_bundle_fails_the_build(self, artifacts, tmp_path):
        bundle, lock_path = _package(artifacts, tmp_path)
        bundle.write_bytes(bundle.read_bytes() + b"tampered")
        assert fetch_model.main(["--lock", str(lock_path), "--dest", str(tmp_path / "x")]) == 1
        assert not (tmp_path / "x" / "models").exists()

    def test_missing_required_artifact_refuses_to_package(self, artifacts, tmp_path):
        (artifacts / "metrics.json").unlink()
        with pytest.raises(SystemExit, match="Missing required"):
            _package(artifacts, tmp_path)

    def test_placeholder_lock_gives_an_actionable_error(self, tmp_path, capsys):
        lock = tmp_path / "model.lock.json"
        lock.write_text(json.dumps({"url": "REPLACE_ME", "sha256": "0" * 64}))
        assert fetch_model.main(["--lock", str(lock), "--dest", str(tmp_path / "d")]) == 2
        assert "placeholder" in capsys.readouterr().err

    def test_plain_http_is_refused(self, tmp_path):
        with pytest.raises(fetch_model.FetchError, match="non-https"):
            fetch_model.download("http://example.invalid/x.tar.gz", tmp_path / "x")


class TestSafeExtract:
    def _bundle(self, tmp_path: Path, name: str) -> Path:
        path = tmp_path / "evil.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            data = b"x"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        return path

    @pytest.mark.parametrize("name", ["../escape.txt", "/etc/passwd", "models/../../escape"])
    def test_path_traversal_is_refused(self, tmp_path, name):
        with pytest.raises(fetch_model.FetchError, match="Unsafe"):
            fetch_model.safe_extract(self._bundle(tmp_path, name), tmp_path / "out")

    def test_bundle_without_model_is_refused(self, tmp_path):
        with pytest.raises(fetch_model.FetchError, match="missing required"):
            fetch_model.safe_extract(self._bundle(tmp_path, "metrics.json"), tmp_path / "out")


class TestCommittedFiles:
    def test_repo_lock_file_is_well_formed(self):
        lock = json.loads((PROJECT_ROOT / "model.lock.json").read_text())
        assert {"url", "sha256", "tag"} <= set(lock)

    def test_evidently_pin_is_identical_in_monitor_and_dashboard(self):
        """dashboard.txt cannot `-r monitor.txt` (setuptools dynamic deps), so the pin is duplicated."""

        def pin(name: str) -> str:
            lines = (PROJECT_ROOT / "requirements" / name).read_text().splitlines()
            return next(ln.strip() for ln in lines if ln.strip().startswith("evidently"))

        assert pin("monitor.txt") == pin("dashboard.txt")

    def test_serving_requirements_have_no_training_or_dashboard_stack(self):
        base = (PROJECT_ROOT / "requirements" / "base.txt").read_text().lower()
        for forbidden in ("mlflow", "evidently", "streamlit", "shap"):
            assert forbidden not in base


class TestGate:
    @pytest.fixture
    def metrics(self, tmp_path):
        path = tmp_path / "metrics.json"
        path.write_text(json.dumps({"primary_metric": "f1_macro", "primary_value": 0.90, "metrics": {}}))
        return path

    def test_passes_floor_and_beats_current(self, metrics):
        assert check_metrics.main(["--metrics", str(metrics), "--min", "0.85", "--must-beat", "0.89"]) == 0

    def test_fails_when_it_does_not_beat_production(self, metrics, capsys):
        assert check_metrics.main(["--metrics", str(metrics), "--min", "0.85", "--must-beat", "0.95"]) == 1
        assert "does not beat" in capsys.readouterr().out

    def test_tolerance_absorbs_noise(self, metrics):
        args = ["--metrics", str(metrics), "--min", "0.85", "--must-beat", "0.905", "--tolerance", "0.01"]
        assert check_metrics.main(args) == 0
