# Deployment

How the intrusion detector gets from a training run to two live URLs, and how to operate it once it's there.
Design rationale is in [ADR-0001](adr/0001-bake-model-into-image.md), [ADR-0003](adr/0003-promotion-via-pull-request.md)
and [ADR-0004](adr/0004-out-of-band-training-release-assets.md).

## Topology

```
GitHub Release asset  model-YYYYMMDD.tar.gz   (sha256 pinned in model.lock.json)
        │  fetched + verified at IMAGE BUILD time, never at boot
        ▼
ghcr.io/devop67/mlops-pipeline:sha-<commit>            ──▶ Render web service  ids-api        /health
ghcr.io/devop67/mlops-pipeline-dashboard:sha-<commit>  ──▶ Render web service  ids-dashboard  /_stcore/health
                                                             API_URL ──▶ ids-api public URL
MLflow tracking server: local only (docker compose). The deployed dashboard shows the runs.json snapshot.
```

| | API (`ids-api`) | Dashboard (`ids-dashboard`) |
|---|---|---|
| Image | `./Dockerfile` → stage `runtime` | `./dashboard/Dockerfile` |
| Contains | serving venv (`requirements/base.txt`), `backend/`, `src/`, `configs/`, the model bundle | Streamlit + Evidently + mlflow-skinny, `dashboard/`, the bundle **without** `model.pkl` |
| Does not contain | MLflow, Evidently, Streamlit, `shap`, training data | scikit-learn, LightGBM, the model |
| User | uid 10001, non-root | uid 10001, non-root |
| Port | `$PORT` (default 8000) | `$PORT` (default 8501) |
| Health | `GET /health`: 200 + `model_loaded` | `GET /_stcore/health` |
| Workers | 1 uvicorn worker (512 MB plan) | 1 Streamlit server |

### Environment variables

**API**

| Variable | Default (baked in) | Purpose |
|---|---|---|
| `PORT` | `8000` | Injected by Render; honoured by the image CMD |
| `MODEL_PATH` | `/app/artifacts/models/model.pkl` | The baked-in model |
| `LOG_FORMAT` | `json` | One JSON object per log line on stdout |
| `SERVICE_VERSION` | git SHA (build arg from CI) | Reported by `/health`; the deploy check waits for it |
| `PREDICTION_LOG_PATH` | unset (`/tmp/predictions.jsonl` in `render.yaml`) | Also append each prediction to a JSONL file for `mlops-drift` |

**Dashboard**

| Variable | Default | Purpose |
|---|---|---|
| `API_URL` | `http://localhost:8000` | **Required in production.** Public URL of `ids-api` |
| `API_TIMEOUT_S` | `60` | Long on purpose: the free tier cold-starts |
| `ARTIFACTS_DIR` | `/app/artifacts` | Reference sample, per-class report, confusion matrix, runs snapshot |
| `MLFLOW_TRACKING_URI` | unset | If reachable, shows live run history instead of the snapshot |
| `MLFLOW_UI_URL` | unset | Adds an "MLflow UI" link |

## One-time setup

1. **Make the repository's releases and packages public.** Render pulls `ghcr.io/devop67/mlops-pipeline` and
   `…-dashboard` without credentials. In GitHub, open Packages → each package → Package settings → Change
   visibility → Public. A private alternative is a registry credential in Render referenced with `creds` in
   `render.yaml`.
2. **Publish the first model release** (next section), then merge the promotion PR. Until `model.lock.json` is real,
   CI builds and smoke-tests the images but deliberately **does not publish or deploy** them.
3. **Create the services from the blueprint.** In Render, go to New → Blueprint → this repository. `render.yaml`
   defines `ids-api` and `ids-dashboard`, both `runtime: image`, `plan: free`, `autoDeploy: false`.
4. **Wire the dashboard to the API.** Set `API_URL` on `ids-dashboard` to the `ids-api` URL, e.g.
   `https://ids-api-xxxx.onrender.com`.
5. **Give CI the deploy hooks and URLs** (Settings → Secrets and variables → Actions):

   | Kind | Name | Value |
   |---|---|---|
   | Secret | `RENDER_DEPLOY_HOOK` | `ids-api` → Settings → Deploy Hook |
   | Secret | `RENDER_DASHBOARD_DEPLOY_HOOK` | `ids-dashboard` → Settings → Deploy Hook |
   | Variable | `PUBLIC_URL` | `ids-api` public URL |
   | Variable | `DASHBOARD_URL` | `ids-dashboard` public URL |

   If a hook is missing, that deploy is skipped with a warning annotation, not silently "passed". If a URL is
   missing, the deploy is triggered but reported as **not verified**.
6. **Only after** `curl -f $PUBLIC_URL/health` returns 200 with `"model_loaded": true`, put the URLs in the README in
   place of the `LIVE_URL_PLACEHOLDER` comment.

## Release runbook: train → publish → promote → deploy

```bash
# 1. Train on the full dataset (local or Colab). Use a tracking server if you want the runs in your MLflow.
pip install -e ".[train]"
CICIDS_DATA_DIR=/path/to/MachineLearningCVE MLFLOW_TRACKING_URI=file:./mlruns mlops-train
#    -> artifacts/models/{model.pkl,metadata.json}, artifacts/{metrics.json,confusion_matrix.json,reference.parquet}
#    Read the per-class report in artifacts/metrics.json before going further.

# 2. Package: tarball + sha256 + a new model.lock.json
python scripts/package_model.py --tag model-20261201

# 3. Publish the asset (the URL in model.lock.json points here)
gh release create model-20261201 dist/model-20261201.tar.gz \
  --title "model-20261201" --notes-file artifacts/metrics.json

# 4. Promote: discard the local lock change and let the workflow gate it and open the PR
git checkout model.lock.json
gh workflow run retrain.yml -f release_tag=model-20261201 -f min_metric=0.85
```

5. **Review the promotion PR.** It only exists if the sha256 verified and the metric cleared both the floor and the
   currently pinned model. Check the per-class numbers, not just the macro average. Merge it.
6. **CI on `main`:**
   1. lint and tests;
   2. build both images, fetching and verifying the bundle;
   3. smoke-test the containers together: `/health` reports `model_loaded`, `/predict` and `/explain` work on the
      model's own held-out example, `/metrics` is served, and the dashboard's `--check` reaches the API;
   4. push `:sha-<commit>` and `:latest` to GHCR;
   5. call both Render deploy hooks with `imgURL=…:sha-<commit>`;
   6. poll `$PUBLIC_URL/health` until `model_loaded` is true **and** `version` equals the commit, then poll the
      dashboard health.

### Training in Colab

```python
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/DevOP67/mlops-pipeline.git && cd mlops-pipeline && pip install -q -e ".[train]"
%cd mlops-pipeline
!CICIDS_DATA_DIR=/content/drive/MyDrive/CIC-IDS2017/MachineLearningCVE mlops-train
!python scripts/package_model.py --tag model-20261201 --repo DevOP67/mlops-pipeline
```

Then download `dist/*.tar.gz` and `model.lock.json`, or run `gh` from Colab, and continue from step 3.

## Rollback

| Situation | Action |
|---|---|
| A bad **model** was promoted | Revert the promotion PR (it touches only `model.lock.json`). CI rebuilds with the previous bundle and redeploys |
| A bad **image** is live and needs immediate rollback | Render → service → Manual Deploy → *Deploy an existing image* → an earlier `ghcr.io/…:sha-<commit>`. Then fix forward on `main` |
| A deploy hook leaked | Regenerate it in Render and update the Actions secret |

Every `:sha-<commit>` image is immutable and contains exactly one model, so a rollback is always the same operation.

## Operating it

- **Cold starts.** Free-tier services sleep after idle time, so the first request waits for the container to start.
  The dashboard's 60-second timeout and its "API may be waking up" message exist for this.
- **Memory.** The plan has 512 MB. Before claiming the full-data model fits, check it locally:
  `docker run --memory=512m -p 8000:8000 ghcr.io/devop67/mlops-pipeline:latest`, then `docker stats`. If it doesn't
  fit, reduce `n_estimators` / `num_leaves` in the config.
- **Logs.** JSON on stdout, in the Render logs tab. Every request carries an `X-Request-ID`.
- **Metrics.** `GET /metrics` exposes `model_predictions_total{predicted_class}`, `model_prediction_latency_seconds`,
  `model_feature_value{feature}`, `model_explanations_total` and `model_prediction_errors_total`.
- **Drift.** The disk is ephemeral, so download `/tmp/predictions.jsonl` (Render shell) before a redeploy, or upload a
  traffic export on the dashboard's Monitor page. Locally: `mlops-drift --current predictions.jsonl`, which exits 1
  on drift.

## Local equivalent of production

```bash
docker compose up --build                   # api :8000 · dashboard :8501 · mlflow :5000 (live run history)
MODEL_SOURCE=train docker compose up --build   # before the first release: in-image demo model
CICIDS_DATA_DIR=/data/cic docker compose --profile train up trainer   # full training run, logged to MLflow
```
