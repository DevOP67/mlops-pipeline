# mlops-pipeline — network intrusion detection on CIC-IDS2017

[![CI](https://github.com/DevOP67/mlops-pipeline/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DevOP67/mlops-pipeline/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An end-to-end MLOps pipeline around a network intrusion detector: config-driven training on the
[CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) flow dataset, a LightGBM classifier, exact
per-prediction explanations, drift monitoring, MLflow tracking, a FastAPI inference service, an analyst
dashboard, and a CI-gated, review-gated path to a cloud deployment.

<!-- LIVE_URL_PLACEHOLDER: fill only after `curl -f $URL/health` returns 200 -->

> **What this is.** A reference implementation of the system *around* a model: reproducible training from one
> config file, honest evaluation on imbalanced data, explanations an analyst can act on, drift checks against the
> training distribution, a versioned container image, and a promotion path that goes through code review.
>
> **What this isn't.** A production IDS. CIC-IDS2017 is a lab dataset recorded over five days in 2017; a model
> trained on it learns *that network's* traffic. Its headline numbers are well known to be optimistic for
> real-world use. See [Model card](#model-card).

---

## The app flow

```mermaid
flowchart LR
    analyst(["Security analyst"]) --> dash
    subgraph render["Render (two image-backed services)"]
        dash["Dashboard<br/>Streamlit :8501"]
        api["Inference API<br/>FastAPI :8000"]
    end
    dash -- "POST /explain · /predict/batch · GET /model" --> api
    dash -. "live run history (local)" .-> mlflow[("MLflow")]
    dash -. "snapshot (deployed)" .-> bundle[("release bundle<br/>reference sample · per-class report · runs.json")]
    api --- model[("model.pkl baked in<br/>at build time")]
    analyst -. "minimal fallback" .-> ui["/ui on the API"]
```

| Surface | What it gives you |
|---|---|
| **Dashboard → Detect** | Paste a flow (JSON, or a CSV row with raw CIC headers) or pick a held-out example. You get the label, a confidence bar, class probabilities, and the **top SHAP contributions**: *"flagged as DDoS mainly because `flow_packets_s` = …"* |
| **Dashboard → Model & Experiments** | Held-out metrics, **per-class precision/recall/F1**, a confusion matrix, global feature importance, and MLflow run history (live when a tracking server is reachable, otherwise the snapshot shipped with the model) |
| **Dashboard → Monitor** | Upload traffic (CSV / parquet / the API's prediction log), score it in batches, and run an **Evidently drift report** against the training reference sample |
| **API** (`/docs`) | The same capabilities over REST, for other software |
| **API `/ui`** | A dependency-free fallback form with example buttons, built into the API |

---

## Quickstart

### Docker Compose: the full stack

```bash
git clone https://github.com/DevOP67/mlops-pipeline.git && cd mlops-pipeline
docker compose up --build      # api :8000 · dashboard :8501 · mlflow :5000
```

The images fetch the model release pinned in `model.lock.json` at build time and verify its sha256. Before the
first release exists, build with an in-image demo model instead (the Iris example):

```bash
MODEL_SOURCE=train docker compose up --build
```

### Train the intrusion detector yourself

Download the 8 `MachineLearningCVE` CSVs from the CIC, then:

```bash
pip install -e ".[train]"
CICIDS_DATA_DIR=/path/to/MachineLearningCVE mlops-train          # or: python -m src.pipeline.train_pipeline
```

In Google Colab, `CICIDS_DATA_DIR` can point at a mounted Drive folder. Then publish the model with
[docs/deployment.md](docs/deployment.md).

### Local development

```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -e ".[train,monitor,dashboard,dev]"
pytest                                                  # trains its own models; no data download needed
uvicorn backend.app:app --reload                        # serves artifacts/models/model.pkl
API_URL=http://localhost:8000 streamlit run dashboard/Home.py
```

Dependencies are split into extras so that each image installs only what it runs: `base` (serving),
`train` (MLflow, pyarrow), `monitor` (Evidently), `dashboard` (Streamlit) and `dev`. The API image installs
**`base` only**. It contains no MLflow, Evidently, Streamlit or `shap`.

---

## The model and the data, as config

Everything dataset-specific lives in [`configs/config.yaml`](configs/config.yaml); the Python is generic.
These are the CIC-IDS2017-specific decisions, each with its reason in the file:

| Concern | Config | Why |
|---|---|---|
| 8 daily CSVs | `source.path: ${CICIDS_DATA_DIR}/*.csv` | Sorted glob → deterministic row order and sampling |
| Headers like `" Flow Bytes/s"` | `normalize_column_names: slug` → `flow_bytes_s` | These become the API's JSON field names |
| `inf` in rate columns | `replace_inf` + `dropna` | Zero-duration flows divide by zero |
| Duplicate flows | `drop_duplicates: true` | Duplicates leak across the train/test split and inflate every metric |
| Constant / copied columns | `drop_columns` | No signal, bigger API schema |
| `"Web Attack \x96 XSS"` labels | `target_map` → `WebAttack`; tiny classes dropped explicitly | Clean string labels, so no `LabelEncoder` is needed |
| ~80% benign traffic | `split.train_max_per_class` (**train split only**) + `class_weight: balanced` | The test set keeps the real class mix, so precision isn't flattered |
| Estimator | one `lightgbm.LGBMClassifier` step, no scaler | Trees don't need scaling; preprocessing would live inside the `Pipeline` if they did |
| Extreme inputs | `serving.input.reject_out_of_bounds: false` | Attacks *are* unusual traffic: score them and flag them, don't 422 them |

The other configs in `configs/examples/` (Iris, and a churn CSV with LogisticRegression) train with **zero Python
edits**, and the tests run both.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness. 200 as soon as the process is up, with a `model_loaded` flag |
| `GET` | `/ready` | Readiness. **503 until the model is loaded** |
| `GET` | `/model` | Feature schema with training ranges, classes, held-out metrics, global SHAP importance, example rows |
| `POST` | `/predict` | Class **label** + per-class probabilities + out-of-distribution flags |
| `POST` | `/predict/batch` | Up to `max_batch_size` flows per call |
| `POST` | `/explain?top_k=5` | `/predict`'s response plus the top-k SHAP contributions toward the predicted class |
| `GET` | `/metrics` | Prometheus exposition format |
| `GET` | `/ui` · `/docs` | Built-in form · Swagger |

**Explanations are exact, not approximate.** LightGBM computes TreeSHAP natively (`pred_contrib=True`), so
`base_value + Σ contributions = raw score` holds to floating-point precision. The tests check that identity. The
values are in raw-score (log-odds) space. This keeps the `shap` package, along with numba and llvmlite, out of a
serving image that runs in 512 MB. A model without native contributions gets **HTTP 501** rather than a silently
approximate answer.

---

## Monitoring and drift

- **In the API:** each prediction is checked against the training range for every feature. Out-of-range values are
  flagged in the response and counted in Prometheus (`model_feature_value`). Set `PREDICTION_LOG_PATH` to also
  append every prediction to a JSONL file.
- **Offline:** training writes `reference.parquet`, a sample of the training features, which ships in the release
  bundle. Run `mlops-drift --current <prediction log | csv | parquet>` to get an Evidently HTML report and a JSON
  summary. The command **exits 1** when the share of drifted features exceeds `monitoring.drift.max_drift_share`.
  Anything can act on that exit code. Deciding to retrain stays a human decision.

---

## How a model gets to production

```mermaid
flowchart TD
    train["Train on full CIC-IDS2017<br/>Colab / local · MLflow"] --> pkg["scripts/package_model.py<br/>bundle + sha256"]
    pkg --> rel[("GitHub Release asset")]
    rel --> wf["Retrain workflow (manual)<br/>verify sha256 · gate: ≥ floor and ≥ production"]
    wf -->|pass| pr["PR: update model.lock.json<br/>human review"]
    wf -.->|fail| nopr["no PR"]
    pr -->|merge| ci["CI: lint · tests · build both images<br/>(fetch + verify bundle) · smoke test /health /predict /explain"]
    ci -->|pass| ghcr[("GHCR :sha-…")]
    ghcr --> render["Render deploy hooks with imgURL=:sha-…<br/>then poll /health until model_loaded and version == sha"]
```

- **Training happens outside CI.** The dataset is about 1 GB. See [ADR-0004](docs/adr/0004-out-of-band-training-release-assets.md).
- **The image is still the unit of deployment and rollback.** It never downloads a model at boot
  ([ADR-0001](docs/adr/0001-bake-model-into-image.md)).
- **Only a merged PR moves production** ([ADR-0003](docs/adr/0003-promotion-via-pull-request.md)).
- **What goes live is the image that passed the smoke test.** Render pulls that image; it doesn't rebuild.

Step-by-step runbook, secrets and free-tier limits: **[docs/deployment.md](docs/deployment.md)**.

---

## Model card

| Field | Value |
|---|---|
| **Task** | Multi-class flow classification: `BENIGN` plus attack families (DoS variants, DDoS, PortScan, Bot, FTP/SSH-Patator, WebAttack) |
| **Data** | CIC-IDS2017 `MachineLearningCVE` CSVs (CICFlowMeter features), after the cleaning above. Infiltration and Heartbleed are **excluded** (36 and 11 rows) |
| **Split** | 80/20 stratified; majority classes capped in the **train** split only |
| **Estimator** | LightGBM, `class_weight: balanced` (favours recall on rare attacks over precision) |
| **Metrics** | accuracy, macro precision/recall/F1, ROC-AUC OvR, **per-class report**, confusion matrix. Primary: `f1_macro` |
| **Results** | Not stated here until measured. They are recorded per run in MLflow, in each release's `metrics.json`, and on the dashboard |
| **Known limitations** | The dataset is a 2017 lab capture with known labelling and feature-extraction artifacts. `destination_port` is a feature, so a model can partly learn "which port an attack used in this lab". There is no temporal hold-out (the split is random, not by day), so the scores measure in-distribution performance, not generalisation to new networks or attacks |
| **Intended use** | Demonstrating an ML system end to end. Not for protecting a real network |

---

## Limitations and trade-offs

- **No authentication on the API or dashboard.** Put a gateway in front of either before exposing it anywhere real.
- **MLflow is local-only.** The deployed dashboard shows a snapshot of runs taken at packaging time, and labels it
  as a snapshot.
- **Render's free tier sleeps.** The first request after an idle period waits for a cold start, and the dashboard
  says so instead of hanging silently.
- **Ephemeral disk on the free tier.** `PREDICTION_LOG_PATH` is lost on restart. Download it before a redeploy if
  you want to run drift on it.
- **No temporal or cross-network validation** (see the model card).

---

## Repository layout

```text
backend/            FastAPI service: routes (predict, explain, health), model loading, metrics
src/
  components/       ingestion, preprocessing, training, evaluation, explainability
  monitoring/       drift input readers (no Evidently import)
  pipeline/         train_pipeline (mlops-train), drift (mlops-drift), promote
configs/            config.yaml (CIC-IDS2017) + examples/ (iris, custom_csv)
dashboard/          Streamlit app: Home + Detect / Model & Experiments / Monitor, own Dockerfile
scripts/            package_model.py, fetch_model.py, check_metrics.py
tests/              pytest; fixtures/cicids_tiny is SYNTHETIC data shaped like CIC-IDS2017
docs/               deployment.md, adr/
model.lock.json     the pinned model release (url + sha256)
Dockerfile          deps → model-release | model-train → runtime
```

## Design decisions

- [ADR-0001: Bake the model into the image](docs/adr/0001-bake-model-into-image.md) (partially superseded by 0004)
- [ADR-0002: Docker over VM + systemd + nginx](docs/adr/0002-docker-over-vm-systemd.md)
- [ADR-0003: Model promotion via pull request](docs/adr/0003-promotion-via-pull-request.md)
- [ADR-0004: Out-of-band training, models as release assets](docs/adr/0004-out-of-band-training-release-assets.md)

## License

[MIT](LICENSE) © 2026 DevOP67

*Portions of this project were developed with AI coding assistants.*
