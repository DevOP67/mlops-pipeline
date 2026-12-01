# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

An MLOps reference pipeline: config-driven training, MLflow tracking, a FastAPI
inference service, a Docker image published to GHCR, and CI-gated deployment.
The model is deliberately trivial (Iris) — **the infrastructure is the subject**.
When choosing between "make the model better" and "make the pipeline more
honest/reproducible", always choose the latter. Iris scoring 1.00 is a property
of the dataset, not an achievement, and must never be presented as one.

## Layout

```
backend/
  app.py                    FastAPI app; router registration, lifespan
  routes/predict.py         /predict and related endpoints
  services/model_service.py Loads the trained artifact from disk
src/
  config.py                 Config load + validation + allowlisted dotted imports
  model_metadata.py         Metadata written alongside the artifact
  components/
    data_ingestion.py       Dataset loading (sklearn / csv / parquet)
    preprocessing.py        Split + scaling
    model_trainer.py        Builds and fits the sklearn Pipeline
    evaluation.py           Metrics + MLflow logging
  pipeline/
    train_pipeline.py       Orchestrates the components; the training entrypoint
    promote.py              Moves the MLflow production alias
  utils/logger.py           configure_logging() + get_logger()
configs/
  config.yaml               Single source of truth; commented, authoritative
  examples/custom_csv.yaml  Proof the abstraction holds: other data + estimator
scripts/check_metrics.py    The promotion metric gate used by retrain.yml
tests/                      pytest: conftest.py, test_api.py, test_pipeline.py
requirements/               base.txt / train.txt / dev.txt, exposed as extras
docs/adr/                   Architecture decision records
.github/workflows/          ci.yml, retrain.yml — only these two
```

Import style is absolute from the repo root (`from src.components... import`),
which requires `PYTHONPATH=.`. This is set in `pyproject.toml` under
`[tool.pytest.ini_options] env` for tests and must be set manually elsewhere.

Console entrypoints declared in `pyproject.toml`: `iris-train` and `iris-promote`.

## Running things

Install (editable, with the extras you need):

```bash
pip install -e ".[train,dev]"   # dev-only work can use just ".[dev]"
```

`base.txt` is serving-only and deliberately excludes MLflow — the runtime image
must not gain a training dependency. If you add an import to `backend/`, check
which requirements file it belongs in.

Training (file-based MLflow, no server needed):

```bash
PYTHONPATH=. MLFLOW_TRACKING_URI=file:./mlruns python -m src.pipeline.train_pipeline
```

It accepts `--n-estimators` / `--max-depth` overrides as CLI flags. Do **not**
reintroduce the old pattern of rewriting `configs/config.yaml` on a CI runner —
the runner is thrown away, so the override never reaches the repository.

Training writes `artifacts/models/model.pkl` plus `metadata.json` and
`metrics.json`. **Training must run before the API can serve predictions
locally** — there is no fallback model.

MLflow UI against the SQLite store:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

API:

```bash
PYTHONPATH=. uvicorn backend.app:app --reload
```

Tests:

```bash
PYTHONPATH=. pytest --cov=src --cov=backend --cov-report=term-missing
```

`tests/conftest.py` is responsible for producing whatever model artifacts the
API tests need. CI has no pre-train step on purpose: if a fresh clone cannot
train on demand, that is a real bug and the test job is the regression test for
it. Do not "fix" a failing test job by adding a training step to the workflow.

Docker (`Dockerfile` is multi-stage: `deps` → `trainer` → `runtime`):

```bash
docker compose up                              # API on :8000, MLflow UI on :5000
docker compose --profile train up trainer      # training run against the tracking server
docker run -p 8000:8000 ghcr.io/devop67/mlops-pipeline:latest
```

`api` has no `depends_on` for the tracking server, deliberately — the model is
baked in, so there is no runtime coupling. Do not add one.

`Makefile` wraps most of these, but its `PYTHON` variable points at
`venv/Scripts/python` (Windows). On Linux/macOS override it:
`make test PYTHON=venv/bin/python`.

## The config-driven model system

`configs/config.yaml` (schema `version: 2`) declares the dataset source, the
pipeline steps, hyperparameters, evaluation metrics, registry aliases, serving
validation, and the import allowlist. Swapping the model or the dataset must not
require editing Python. When you add a feature, ask first whether it belongs in
the config rather than in code.

Key blocks: `data.source.type` (`sklearn` | `csv` | `parquet`), `data.target`,
`data.rename_columns`, `data.split`, `model.steps` (an ordered list of
`{name, class, params}` forming an sklearn `Pipeline`), `evaluation.metrics` +
`primary_metric`, `registry` aliases, `serving.input` bounds, and
`security.allowed_module_prefixes`.

Rules to preserve:

- **Step classes are dotted import paths checked against
  `security.allowed_module_prefixes` BEFORE the import happens.** Order matters:
  importing a module executes its top-level code, so validating after importing
  validates nothing. `retrain.yml` can set model params from workflow inputs,
  which makes config values semi-untrusted. Never relax this to a bare
  `importlib.import_module` on config input. Adding a new estimator family means
  adding its prefix, deliberately.
- **Params are passed through to the constructor unmodified.** Do not add
  per-estimator special-casing; if an estimator needs different params, that
  belongs in the config file, not in a branch.
- **Preprocessing lives inside the sklearn `Pipeline`**, so the scaler is
  serialized with the estimator and inference cannot drift from training. Never
  fit a transformer outside the pipeline and apply it separately at serve time.
- **Read config values through `src/config.py`**, not by re-parsing the YAML in
  a new place. A second parse point is how the two copies diverge.
- **Keep `configs/examples/custom_csv.yaml` working.** It is the evidence for
  the repo's headline claim — a different dataset and a different estimator with
  zero Python edited. A schema change that breaks it breaks the claim.
- **Don't reduce evaluation to one metric.** Iris scores accuracy 1.0, which
  carries no signal; the multi-metric list and confusion matrix exist precisely
  because of that.

## Serving

`backend/services/model_service.py` **pickle-loads a file** from `MODEL_PATH`
(default `artifacts/models/model.pkl`). It does **not** talk to an MLflow
registry at runtime, does not fetch `models:/...@production`, and has no retry
logic — there is nothing to retry, because there is no network call. If you find
documentation elsewhere claiming otherwise, that documentation is stale; the
file on disk is the truth. See `docs/adr/0001-bake-model-into-image.md` for why.

The model is baked into the image at build time, so a new model means a new
image. Do not add a boot-time download path without changing that ADR first.

Endpoint contract:

- `/health` — liveness, 200 as soon as the process is up, and it **must include
  a `model_loaded` boolean**. Both the CI smoke test and Render's
  `healthCheckPath` parse that field; renaming or removing it breaks deploys.
  Returning 200 must not require the model to be loaded.
- `/ready` — readiness, 503 until the model is loaded, then 200. Keep these two
  distinct; collapsing them breaks orchestrator behaviour in both directions.
- `/predict` — returns the class **label** plus per-class probabilities under a
  `prediction` key. Do not regress this to a bare integer. Field names come from
  `data.rename_columns`; inputs outside the training bounds return 422.
- `/model` — metadata about the loaded artifact.
- `/metrics` — Prometheus exposition format.

## MLflow

Promotion uses **aliases** (`@production`, `@staging`) via
`set_registered_model_alias`, not the deprecated stage API
(`Staging`/`Production`/`transition_model_version_stage`), which is removed in
MLflow 3.

Tracking defaults to `file:./mlruns`; `MLFLOW_TRACKING_URI` overrides it. The
SQLite backend (`mlflow.db`) is dev-mode and single-user — do not build features
that assume concurrent writers.

`registry.auto_promote` may move the **staging** alias unattended. The
**production** alias moves only through a merged pull request — `retrain.yml`
gates on `scripts/check_metrics.py` and then opens a PR; it must never deploy or
promote to production directly. See `docs/adr/0003-promotion-via-pull-request.md`.

## Conventions

- **Formatting: `black`, line length 120.** Configured in `pyproject.toml`.
- **Imports: `isort`, profile `black`, line length 120.**
- **Linting: `flake8`**, configured in `.flake8` (max line 120, ignoring
  E203/W503 for black compatibility). CI's `quality` job runs `flake8`,
  `black --check` and `isort --check-only` over `src backend tests scripts`, and
  a failure blocks the PR — run `make format` before pushing.
- **Coverage floor lives in `pyproject.toml`** (`[tool.coverage.report]
  fail_under`), not in the workflow. Change it in one place; do not hardcode a
  threshold into CI.
- Logging: call `configure_logging()` **from entrypoints only**, and
  `get_logger(__name__)` everywhere else. Never call `logging.basicConfig()` in
  library code and never return the root logger — the previous implementation
  did both, which hijacked root logging for pytest and uvicorn and caused
  double-printed output. `LOG_FORMAT=json` switches to one-line JSON on stdout;
  extra fields on a record are merged into the object.
- Prefer the logger over bare `print` in library code.
- Type hints on new public functions. There is no mypy gate yet; do not add one
  silently in a PR that is about something else.

## Working here

- **Do not put a live URL in the README** until `curl -f $URL/health` returns
  200. The repo previously advertised a dead Render URL and 404ing badges for
  months; the placeholder comment in `README.md` exists to prevent a repeat.
- **Do not add unverified numbers** — latency figures, coverage badges,
  throughput claims. If it isn't measured in CI, it doesn't go in the docs.
- Architecturally significant changes get an ADR in `docs/adr/`, numbered
  sequentially, in Context / Decision / Consequences format. Superseded ADRs are
  marked superseded, not deleted.
- Do not commit `mlflow.db`, `artifacts/`, `mlruns/`, or anything under
  `venv/` — all are gitignored.
