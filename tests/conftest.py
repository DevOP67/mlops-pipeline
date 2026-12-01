"""Shared test fixtures.

The problem this file exists to solve: ``tests/test_api.py`` sorts before
``tests/test_pipeline.py``, and ``POST /predict`` needs a model on disk. Because
``artifacts/`` is gitignored, a clean ``git clone && pytest`` used to fail --
CI only passed because it ran the training pipeline as a separate step first.

Training once per session into a temp directory makes the suite self-bootstrapping
and hermetic: no ``./mlruns`` litter, and no writes to the real model registry.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The API tests need *a* model, fast and offline. The headline config needs the
# CIC-IDS2017 CSVs, which are never present in CI, so the fixture trains Iris.
FIXTURE_CONFIG = PROJECT_ROOT / "configs" / "examples" / "iris.yaml"
FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures"


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


# Shrinks the headline LightGBM config so it trains on the 260-row synthetic
# fixture in about a second. Wiring is under test here, not model quality.
IDS_SMALL_OVERRIDES = [
    "model.steps.classifier.params.n_estimators=10",
    "model.steps.classifier.params.num_leaves=7",
    "model.steps.classifier.params.min_child_samples=2",
    "model.steps.classifier.params.n_jobs=1",
    "data.split.train_max_per_class=40",
]


@pytest.fixture(scope="session")
def ids_artifacts(tmp_path_factory):
    """The headline CIC-IDS2017 config trained on tests/fixtures/cicids_tiny.

    Returns ``(PipelineResult, model_path)``; the artifact directory
    (``model_path.parent.parent``) also holds metrics.json, confusion_matrix.json
    and reference.parquet, laid out like an extracted release bundle.
    """
    pytest.importorskip("lightgbm")
    mp = pytest.MonkeyPatch()
    mp.setenv("CICIDS_DATA_DIR", str(FIXTURES_DIR / "cicids_tiny"))
    workdir = tmp_path_factory.mktemp("ids")
    previous_uri = os.environ.get("MLFLOW_TRACKING_URI")
    mp.setenv("MLFLOW_TRACKING_URI", (workdir / "mlruns").as_uri())

    from src.pipeline.train_pipeline import run_pipeline

    model_path = workdir / "models" / "model.pkl"
    result = run_pipeline(
        config_path=str(PROJECT_ROOT / "configs" / "config.yaml"),
        overrides=IDS_SMALL_OVERRIDES + [f"artifacts.metrics_path={(workdir / 'metrics.json').as_posix()}"],
        model_path=str(model_path),
        register=False,
    )
    mp.delenv("CICIDS_DATA_DIR")
    if previous_uri is not None:
        mp.setenv("MLFLOW_TRACKING_URI", previous_uri)
    yield result, model_path
    mp.undo()


@dataclass(frozen=True)
class TrainedArtifacts:
    model_path: Path
    metadata_path: Path
    tracking_uri: str


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory, project_root) -> TrainedArtifacts:
    """Train exactly one model for the whole session, into a temp directory."""
    workdir = tmp_path_factory.mktemp("training")
    model_path = workdir / "models" / "model.pkl"
    tracking_uri = (workdir / "mlruns").as_uri()

    # Set before importing the pipeline so MLflow picks up the temp store.
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri

    from src.pipeline.train_pipeline import run_pipeline

    run_pipeline(config_path=str(FIXTURE_CONFIG), model_path=str(model_path), register=False)

    if not model_path.exists():
        pytest.fail(f"Training pipeline did not produce a model at {model_path}")

    return TrainedArtifacts(
        model_path=model_path,
        metadata_path=model_path.parent / "metadata.json",
        tracking_uri=tracking_uri,
    )


@pytest.fixture(scope="session", autouse=True)
def serving_env(trained_artifacts):
    """Point the API at the session-trained artifact before any app import.

    Session-scoped + autouse so it runs before ``test_api.py``'s module-scoped
    client fixture. ``pytest.MonkeyPatch()`` is instantiated directly because the
    ``monkeypatch`` fixture is function-scoped and cannot be used at session scope.
    """
    mp = pytest.MonkeyPatch()
    mp.delenv("MODEL_URI", raising=False)
    mp.setenv("MODEL_PATH", str(trained_artifacts.model_path))
    mp.setenv("MODEL_METADATA_PATH", str(trained_artifacts.metadata_path))
    mp.setenv("MLFLOW_TRACKING_URI", trained_artifacts.tracking_uri)
    yield
    mp.undo()


@pytest.fixture
def unloaded_client(tmp_path):
    """A client whose MODEL_PATH points at nothing -- for asserting 503, not 500."""
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_PATH", str(tmp_path / "does-not-exist.pkl"))
    mp.delenv("MODEL_URI", raising=False)

    from fastapi.testclient import TestClient

    from backend.app import create_app

    with TestClient(create_app(), raise_server_exceptions=False) as client:
        yield client
    mp.undo()
