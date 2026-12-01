# mlops-pipeline

[![CI](https://github.com/DevOP67/mlops-pipeline/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DevOP67/mlops-pipeline/actions/workflows/ci.yml)
[![GHCR](https://img.shields.io/badge/ghcr.io-mlops--pipeline-2496ED?logo=docker&logoColor=white)](https://github.com/DevOP67/mlops-pipeline/pkgs/container/mlops-pipeline)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3110/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A complete MLOps loop — config-driven training, MLflow tracking, a FastAPI inference service, container build, and CI-gated deployment — built around a deliberately trivial model so that the **infrastructure is the subject**.

<!-- LIVE_URL_PLACEHOLDER: fill only after `curl -f $URL/health` returns 200 -->

> ### What this is / what this isn't
>
> **This is** a reference implementation of the plumbing around a model: reproducible training from a config file, experiment tracking, a versioned container image, health/readiness probes, Prometheus metrics, structured logs, and a promotion path that goes through code review.
>
> **This isn't** a production ML system, and Iris is not a result. Iris is a stand-in — a 150-row dataset that is linearly separable, trains in under a second, and scores 1.00 accuracy on the holdout for any reasonable estimator. That number is a property of the dataset, not of this code, and it is reported here only so the pipeline has something to report. **Swap in your own data and estimator from `configs/config.yaml`** — that path is the point of the repo.

---

## Quickstart

### 1. Docker Compose (recommended)

```bash
git clone https://github.com/DevOP67/mlops-pipeline.git
cd mlops-pipeline
docker compose up
```

This starts the API on `:8000` and the MLflow tracking UI on `:5000`. The first run builds the image, which trains the shipped example in a build stage; expect roughly 90 seconds. Then:

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

Training is behind a profile, so a plain `up` never retrains. To run a training job that logs to the MLflow tracking server:

```bash
docker compose --profile train up trainer
```

The run appears at <http://localhost:5000> and the model lands in `./artifacts` on the host.

### 2. Pre-built image from GHCR

No clone, no build, no free-tier URL that can rot:

```bash
docker run -p 8000:8000 ghcr.io/devop67/mlops-pipeline:latest
```

The image ships with the example model already baked in (see [ADR-0001](docs/adr/0001-bake-model-into-image.md)), so it serves predictions immediately with no training step and no network calls at boot.

### 3. Local Python (development)

Dependencies are split into `requirements/base.txt` (serving), `train.txt` (MLflow, training) and `dev.txt` (lint, test), exposed as extras:

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -e ".[train,dev]"
python -m src.pipeline.train_pipeline             # writes artifacts/models/model.pkl
uvicorn backend.app:app --reload
```

The serving image installs `base` only — MLflow is a training-time dependency and is deliberately absent at runtime.

---

## API

| Method | Path       | Purpose                                                                 |
| ------ | ---------- | ----------------------------------------------------------------------- |
| `GET`  | `/health`  | Liveness. 200 as soon as the process is up, with a `model_loaded` flag. |
| `GET`  | `/ready`   | Readiness. **503 until the model is loaded**; 200 afterwards.           |
| `GET`  | `/model`   | Model metadata — estimator, params, training run, metric values.        |
| `POST` | `/predict` | Prediction. Returns the class **label** and per-class probabilities.    |
| `GET`  | `/metrics` | Prometheus exposition format.                                           |
| `GET`  | `/docs`    | Swagger UI (FastAPI built-in).                                          |

`/health` and `/ready` are split on purpose: an orchestrator that conflates them will either restart a container that is merely still loading, or route traffic to one that cannot answer yet. Render's health check and the CI smoke test both point at `/health` and assert `model_loaded` is true — a container that starts but cannot serve is a failed deploy, not a green one.

`/predict` field names come from `data.rename_columns` in the config, and inputs are validated against bounds derived from the training data: values far outside the observed range are rejected with 422 rather than answered confidently.

---

## Plug in your own data and model

The differentiator. Dataset source, pipeline steps, hyperparameters, and metrics are all declared in `configs/config.yaml`. Switching from the shipped Iris + RandomForest example to your own CSV and a LogisticRegression edits **zero lines of Python** — only the `data` and `model` blocks change:

```diff
 data:
   source:
-    type: sklearn
-    dataset: iris
+    type: csv
+    path: data/raw/churn.csv
+    options: {sep: ","}
-  target: target
+  target: churned
+  drop_columns: [customer_id, signup_date]
   split:
-    test_size: 0.2
-    random_state: 42
+    test_size: 0.25
+    random_state: 7
     stratify: true

 model:
-  registered_name: IrisClassifier
+  registered_name: ChurnClassifier
   steps:
     - {name: scaler, class: sklearn.preprocessing.StandardScaler, params: {}}
     - name: classifier
-      class: sklearn.ensemble.RandomForestClassifier
+      class: sklearn.linear_model.LogisticRegression
       params:
-        n_estimators: 100
-        max_depth: 5
-        random_state: 42
+        C: 1.0
+        max_iter: 1000
+        random_state: 7
```

That exact config is checked in at [`configs/examples/custom_csv.yaml`](configs/examples/custom_csv.yaml) — the claim is verifiable, not asserted. Point the pipeline at it, run the trainer, and the new run appears in MLflow alongside the old ones.

**How it works.**

- `data.source.type` selects a loader — `sklearn`, `csv`, or `parquet`.
- `model.steps` is an ordered sklearn `Pipeline`. Each step names a **dotted import path** and its `params`, passed to the constructor unmodified. Anything the estimator accepts, the config accepts.
- Import paths are checked against `security.allowed_module_prefixes` (`sklearn.`, `xgboost.`, `lightgbm.`, `catboost.`, `imblearn.`, `src.`) **before** the import happens — importing a module executes its top-level code, so the check has to come first. `retrain.yml` can set model params from workflow inputs, which makes config values semi-untrusted; a config that can import anything is a config that can execute anything.
- `evaluation.metrics` are resolved against `sklearn.metrics`, with `primary_metric` naming the one the promotion gate reads. Metrics an estimator cannot support (e.g. `roc_auc_ovr` without `predict_proba`) are skipped rather than crashing the run.
- `data.rename_columns` maps raw column names to the JSON field names on `POST /predict`, so the public API contract is chosen deliberately instead of inherited from whatever the loader happened to call things.

`configs/config.yaml` is the authoritative, commented schema.

---

## Architecture

```mermaid
flowchart TD
    dev["Developer<br/>push / PR to main"] --> ci

    subgraph ci["ci.yml — GitHub Actions"]
        quality["quality<br/>flake8 · black · isort"]
        test["test<br/>pytest + coverage floor"]
        quality --> docker
        test --> docker

        subgraph docker["docker job"]
            trainer["Dockerfile stage: trainer<br/>fit → evaluate → model.pkl"]
            runtime["Dockerfile stage: runtime<br/>artifact copied in"]
            smoke{{"smoke test on a live container<br/>/health · /predict · /metrics"}}
            trainer --> runtime --> smoke
        end
    end

    smoke -->|"pass, and only from main"| ghcr[("GHCR<br/>:latest · :sha")]
    smoke -.->|"fail"| stop["nothing published<br/>previous :latest keeps serving"]

    ghcr --> render["Render<br/>Docker runtime"]
    ghcr --> local["docker run<br/>anywhere"]

    render --> verify{{"poll PUBLIC_URL/health<br/>until model_loaded"}}

    cron["retrain.yml<br/>monthly + manual"] --> gate{{"metric gate<br/>check_metrics.py"}}
    gate -->|"pass"| pr["promotion PR<br/>human review"] --> dev
    gate -.->|"fail"| nopr["no PR opened"]
    cron -.->|"params · metrics · run"| mlflow[("MLflow<br/>SQLite + artifacts")]
```

Two things this diagram is making a point of. First, the trainer runs **inside the image build**, so the image that ships contains the exact artifact produced by that build — there is no boot-time model fetch and therefore no boot-time failure mode. Second, the only arrow into production runs through a human: retraining ends at a pull request, not at a deploy.

---

## What is actually automated

Two workflow files (`ci.yml`, `retrain.yml`), down from five. Every row below is something you can verify by reading the file.

| Job | Trigger | What it gates | On failure |
| --- | --- | --- | --- |
| `ci.yml` · **quality** | Push + PR to `main` | `flake8` (120 cols), `black --check`, `isort --check-only` | PR blocked; nothing is built or published |
| `ci.yml` · **test** | Push + PR to `main` | `pytest` with coverage; the floor comes from `fail_under` in `pyproject.toml`, not from a hardcoded number in the workflow. There is deliberately no pre-train step — `conftest.py` must be able to train on demand, and this job is the regression test for that | PR blocked |
| `ci.yml` · **docker** | After quality + test pass | Builds the image, **starts the container**, and asserts `/health` reports `model_loaded: true`, `/predict` returns a non-null prediction, and `/metrics` serves. Only then does it push to GHCR — and only from `main` | Nothing is published; the previous `:latest` keeps serving. A green `docker build` alone would prove almost nothing, which is why the smoke test gates the push |
| `ci.yml` · **deploy** | Push to `main`, after a published image | Calls the Render hook with `curl -fsS`, then **polls `$PUBLIC_URL/health` for up to 10 minutes** until it reports a loaded model. Triggering a deploy is not the same as deploying | Job fails loudly. A missing `RENDER_DEPLOY_HOOK` annotates and skips rather than silently passing |
| `retrain.yml` | Monthly cron (`0 3 1 * *`) + manual dispatch | Trains, then `scripts/check_metrics.py` enforces a minimum primary metric. On pass it opens a **promotion pull request** with the run's metrics in the body | No PR is opened. The gate exits non-zero — the previous version echoed a message on both branches of its `if` and promoted regardless |

The cadence is monthly, not weekly, on purpose: the shipped training set is a static 150-row built-in dataset, so retraining every Sunday produces an identical model and a green checkmark that means nothing.

**Nothing auto-deploys a model.** Retraining opens a PR; merging that PR is the promotion, and merging is what runs CI → image → deploy. See [ADR-0003](docs/adr/0003-promotion-via-pull-request.md).

---

## Observability

**Structured logs.** The default format is human-readable text; set `LOG_FORMAT=json` (or `logging.format: json` in the config) and you get one JSON object per line on stdout, which is where a container's logs belong. Any extra fields attached to a log record are merged into the object, so context travels with the line:

```json
{"ts":"2026-09-06T11:42:07.318Z","level":"INFO","logger":"backend.routes.predict","msg":"prediction served","request_id":"7c1f0a9e-2b44-4d13-9f0c-6a5e1d2b8c31","path":"/predict","status":200,"latency_ms":4.2,"model_version":"3","predicted_label":"setosa","confidence":0.99}
```

**Prometheus metrics** at `GET /metrics`:

```text
# HELP predictions_total Total predictions served, by predicted label.
# TYPE predictions_total counter
predictions_total{label="setosa"} 41.0
predictions_total{label="versicolor"} 27.0
predictions_total{label="virginica"} 33.0
# HELP prediction_latency_seconds Prediction handler latency.
# TYPE prediction_latency_seconds histogram
prediction_latency_seconds_bucket{le="0.005"} 96.0
prediction_latency_seconds_bucket{le="0.05"} 101.0
prediction_latency_seconds_bucket{le="+Inf"} 101.0
prediction_latency_seconds_count 101.0
prediction_latency_seconds_sum 0.4127
# HELP model_loaded Whether the model is loaded and the service is ready.
# TYPE model_loaded gauge
model_loaded 1.0
```

These are shapes, not benchmarks. Latency depends entirely on your hardware and your estimator, so scrape your own numbers rather than trusting a figure in a README — including this one's.

---

## Model card — the shipped example

| Field | Value |
| --- | --- |
| **Task** | Multi-class classification (3 classes) |
| **Dataset** | `sklearn.datasets.load_iris` — 150 samples, 4 numeric features, balanced 50/50/50 |
| **Split** | 80 / 20 stratified holdout, shuffled, `random_state: 42`. No validation set and no cross-validation, so the reported metric is a single draw from 30 rows with no variance estimate behind it |
| **Preprocessing** | `StandardScaler`, fitted on train only, inside the sklearn `Pipeline` so it travels with the model |
| **Estimator** | `RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)` |
| **Metrics recorded** | `accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, `roc_auc_ovr`, plus a confusion matrix and per-class report. `f1_macro` is the primary metric the promotion gate reads |
| **Result** | Every historical run recorded accuracy `1.00` on the 30-sample holdout |
| **Interpretation** | **Not an achievement.** Iris is linearly separable and the holdout is 30 rows, so one misclassification moves accuracy by 3.3 points. A perfect score here means the dataset is trivial, not that the model is good. Accuracy alone carrying no signal is exactly why the config records five metrics and a confusion matrix instead of one number |
| **Intended use** | Demonstrating the pipeline. Nothing else |
| **Limitations** | Trained on 1936 botanical measurements of three iris species. It has no meaning outside that domain, no probability calibration, and no fairness analysis. Inputs are bounds-checked against the training range (`serving.input`) — far-out values are rejected with 422 and mildly out-of-range ones are flagged — but that is a range check, not distribution-shift detection |

---

## Limitations & trade-offs

Stated plainly, because every one of these is a real property of the system.

- **No authentication on `/predict`.** Any caller who can reach the port can spend your CPU. Fine for a demo behind localhost; put an API gateway or reverse proxy in front of it before exposing it anywhere real.
- **MLflow runs in single-user dev mode** against a local SQLite backend store. It is not concurrent-safe, has no auth, and the tracking database is a file. A real deployment needs a tracking server with Postgres and object-store artifacts.
- **Render's free tier cold-starts.** An idle instance is spun down and the first request after that pays the full container start. Expect tens of seconds, not milliseconds. This is why the primary distribution channel is the GHCR image, not a hosted URL.
- **The filesystem is ephemeral.** Anything written to disk at runtime — including file-based prediction logs — is lost on restart or redeploy. Logs must be scraped from stdout; persistence needs a volume or an external sink.
- **Drift detection is scaffolded, not implemented.** There are hooks for it and no statistics behind them. Do not read the presence of the word as the presence of the feature.
- **The model is baked into the image**, so retraining requires a rebuild and redeploy. This is a deliberate trade: the running container has no boot-time dependency on a model registry, and an image tag identifies exactly one model. The cost is that you cannot hot-swap a model, and that is the intended cost — reasoning in [ADR-0001](docs/adr/0001-bake-model-into-image.md).
- **Test coverage is not measured as a badge.** `pytest --cov` reports a number locally; a hardcoded percentage in a README is a claim that decays silently, so there isn't one here.

---

## Repository layout

```text
mlops-pipeline/
├── backend/            # FastAPI service: routes, model loading, metrics
├── src/
│   ├── components/     # Ingestion, preprocessing, training, evaluation
│   ├── pipeline/       # Orchestration entrypoint + promotion
│   ├── config.py       # Config loading, validation, allowlisted imports
│   ├── model_metadata.py
│   └── utils/          # Logging
├── configs/
│   ├── config.yaml     # The authoritative, commented schema
│   └── examples/       # A different dataset + estimator, zero Python edited
├── scripts/            # check_metrics.py — the promotion gate
├── tests/              # pytest suite (API + pipeline)
├── docs/adr/           # Architecture decision records
├── requirements/       # base / train / dev, exposed as extras
├── .github/workflows/  # ci.yml, retrain.yml
├── Dockerfile          # multi-stage: trainer -> runtime
├── docker-compose.yml
└── render.yaml
```

---

## Design decisions

Short records of the choices that shaped the repo, and what each one cost:

- [ADR-0001 — Bake the model into the image](docs/adr/0001-bake-model-into-image.md)
- [ADR-0002 — Docker over VM + systemd + nginx](docs/adr/0002-docker-over-vm-systemd.md)
- [ADR-0003 — Model promotion via pull request](docs/adr/0003-promotion-via-pull-request.md)

---

## Roadmap

Ordered by how much each would actually improve the system, not by how impressive it sounds.

1. **API-key auth on `/predict`** and rate limiting — the largest gap between this and something deployable.
2. **Real drift detection** — population stability index on incoming features against the training distribution, exported as a Prometheus gauge, replacing the current scaffolding.
3. **A proper MLflow deployment** — tracking server with Postgres and S3-compatible artifact storage, so runs survive the laptop.
4. **An offline batch scoring entrypoint** — score a file and write a file. HTTP is the wrong shape for most real inference workloads, however large you let a request body get.
5. **Verified live deployment** — the URL goes into this README only after `curl -f $URL/health` returns 200, and comes straight back out if it stops.

---

## License

[MIT](LICENSE) © 2026 DevOP67

*Portions of this project were developed with AI coding assistants.*
