# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

An MLOps pipeline around a **network intrusion detector**: LightGBM on
CIC-IDS2017 (`configs/config.yaml`), config-driven training, MLflow tracking,
exact SHAP explanations (`POST /explain`), Evidently drift checks
(`mlops-drift`), a FastAPI inference service, a Streamlit dashboard
(`dashboard/`), images on GHCR, and CI-gated deployment to Render.

**The system is still the subject.** When choosing between "make the model
better" and "make the pipeline more honest/reproducible", choose the latter.
CIC-IDS2017 scores are known to be optimistic (lab data, random split,
`destination_port` as a feature) — never present them as real-world detection
performance, and never put a number in the docs that wasn't measured.

Iris lives on as `configs/examples/iris.yaml`: the fast, offline config that
`tests/conftest.py` trains for the API tests. Iris scoring 1.00 is a property of
the dataset and must never be presented as an achievement.

### Training is out-of-band (ADR-0004)

The CIC data (~1 GB) is never in the repo, CI, or an image build. The production
model is trained locally/Colab, bundled by `scripts/package_model.py`, published
as a GitHub Release asset, and pinned by url + sha256 in `model.lock.json`.
`scripts/fetch_model.py` verifies it at image **build** time (never at boot).
`model.lock.json` changes only via the PR that `retrain.yml` opens after its gate.
While the lock is the placeholder, CI builds with `MODEL_SOURCE=train` (Iris) for
the smoke test and **must not** publish or deploy — keep it that way.
`tests/fixtures/cicids_tiny/` is SYNTHETIC (regenerate with
`make_cicids_tiny.py`); it tests wiring, never model quality.

## Layout

```
backend/
  app.py                    FastAPI app; router registration, lifespan, /ui
  routes/predict.py         /predict, /predict/batch
  routes/explain.py         /explain (prediction + exact SHAP contributions)
  routes/health.py          /health, /ready, /model, /metrics
  services/model_service.py Loads the trained artifact from disk
src/
  config.py                 Config load + validation + allowlisted dotted imports
  model_metadata.py         Training->serving contract (schema, serving policy, importance, examples)
  components/
    data_ingestion.py       sklearn / csv / parquet; globs, slug names, inf/dup cleaning, target_map
    preprocessing.py        Split (+ train-only per-class cap) and feature bounds
    model_trainer.py        Builds and fits the sklearn Pipeline
    evaluation.py           Metrics + per-class report + confusion matrix
    explainability.py       Native LightGBM TreeSHAP; numpy only, imported by backend
  monitoring/io.py          Drift inputs (prediction log / csv / parquet); no Evidently import
  pipeline/
    train_pipeline.py       Training entrypoint (mlops-train)
    drift.py                Evidently drift report (mlops-drift); exit 1 on drift
    promote.py              Moves the MLflow staging/production alias
  utils/                    logger.py, text.py (slugify, shared by train + serve)
configs/
  config.yaml               CIC-IDS2017 LightGBM; commented, authoritative
  examples/iris.yaml        Fast offline config trained by the test fixtures
  examples/custom_csv.yaml  Proof the abstraction holds: other data + estimator
dashboard/                  Streamlit app (Home + pages/) and its own Dockerfile
scripts/                    check_metrics.py (gate), package_model.py, fetch_model.py
tests/                      pytest; fixtures/cicids_tiny is synthetic
requirements/               base / train / dev / monitor / dashboard, exposed as extras
model.lock.json             The pinned production model release (url + sha256)
docs/                       deployment.md (runbook), adr/
.github/workflows/          ci.yml, retrain.yml — only these two
```

Import style is absolute from the repo root (`from src.components... import`),
which requires `PYTHONPATH=.`. This is set in `pyproject.toml` under
`[tool.pytest.ini_options] env` for tests and must be set manually elsewhere.

Console entrypoints in `pyproject.toml`: `mlops-train`, `mlops-promote`,
`mlops-drift` (`iris-train` / `iris-promote` remain as aliases for one release).

## Running things

Install (editable, with the extras you need):

```bash
pip install -e ".[train,monitor,dashboard,dev]"   # dev-only work can use just ".[dev]"
```

`base.txt` is serving-only and deliberately excludes MLflow, Evidently,
Streamlit and `shap` (a test enforces this). LightGBM and pandas ARE serving
deps (the pickle needs them). If you add an import to `backend/`, check which
requirements file it belongs in. Evidently needs Python >= 3.11.1 — 3.11.0 has a
typing bug it trips over at import, and its tests skip there.

Training (file-based MLflow, no server needed):

```bash
# headline config: needs the CIC CSVs
CICIDS_DATA_DIR=/path/to/MachineLearningCVE PYTHONPATH=. MLFLOW_TRACKING_URI=file:./mlruns python -m src.pipeline.train_pipeline
# fast offline example
PYTHONPATH=. python -m src.pipeline.train_pipeline --config configs/examples/iris.yaml
```

It accepts `--set key=value`, `--param NAME=VALUE` (classifier params),
`--n-estimators` and `--max-depth`. Do **not** reintroduce the old pattern of
rewriting `configs/config.yaml` on a CI runner — the runner is thrown away, so
the override never reaches the repository.

The serving policy (`serving:` block) is written into `metadata.json` and the
API uses the **model's** policy over the global config's. Don't regress that:
otherwise whichever config is the default decides how another config's model is
validated (the IDS config flags out-of-range input, Iris rejects it with 422).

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

Docker (`Dockerfile`: `deps` → `model-release` | `model-train` → `runtime`,
selected by build arg `MODEL_SOURCE`, default `release`; `trainer` aliases
`model-train`). The dashboard has its own `dashboard/Dockerfile` because Render
blueprints cannot pick a build target. Full runbook: `docs/deployment.md`.

```bash
docker compose up --build                       # api :8000, dashboard :8501, MLflow :5000
MODEL_SOURCE=train docker compose up --build    # before the first release is pinned
docker compose --profile train up trainer       # training run against the tracking server
```

`api` has no `depends_on` for the tracking server, deliberately — the model is
baked in, so there is no runtime coupling. Do not add one. Render services are
image-backed (`runtime: image`): CI deploys the exact `:sha-<commit>` image it
smoke-tested via the deploy hook's `imgURL`. Don't switch them back to building
from source.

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
- **Don't reduce evaluation to one metric.** At ~80% benign traffic, accuracy
  carries almost no signal (Iris scores 1.0 for a different reason). The
  multi-metric list, the per-class report in `metrics.json`, and the confusion
  matrix exist precisely because of that.
- **Never rebalance the test split.** `data.split.train_max_per_class` caps the
  train split only; capping before the split would inflate precision.
- **Dataset quirks go in config, not code.** Column cleanup, label merges, inf
  handling and duplicate removal are generic ingestion options; don't add a
  CIC-specific branch.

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
  the (normalized / renamed) training columns; out-of-bounds handling follows
  the model's own `serving.input` policy (422 for Iris, flag-and-serve for IDS).
- `/explain` — a superset of the `/predict` response plus `explanation`. Exact
  native TreeSHAP (LightGBM only); anything else returns **501**, never an
  approximation. Do not add the `shap` package to `base.txt`.
- `/model` — metadata about the loaded artifact, including `examples` (real
  held-out rows) that the CI smoke test and the dashboard depend on.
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
**production** model moves only through a merged pull request — `retrain.yml`
(manual, input `release_tag`) verifies the release asset's sha256, gates on
`scripts/check_metrics.py --must-beat <current lock value>`, then opens a PR that
changes `model.lock.json`; it must never deploy or promote directly. There is no
cron on purpose (static dataset). See ADR-0003 and ADR-0004.

## Conventions

- **Formatting: `black`, line length 120.** Configured in `pyproject.toml`.
- **Imports: `isort`, profile `black`, line length 120.**
- **Linting: `flake8`**, configured in `.flake8` (max line 120, ignoring
  E203/W503 for black compatibility). CI's `quality` job runs `flake8`,
  `black --check` and `isort --check-only` over `src backend tests scripts dashboard`, and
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
