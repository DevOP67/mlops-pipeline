# syntax=docker/dockerfile:1
# ===========================================================================
# Inference API -- multi-stage image
#
#   deps           : serving dependencies only, installed into /opt/venv
#   model-release  : fetches the model bundle pinned in model.lock.json and
#                    verifies its sha256 (default; see ADR-0004)
#   model-train    : deps + training deps; trains TRAIN_CONFIG in-build
#                    (Iris for CI before the first release, or local experiments)
#   trainer        : alias of model-train, kept for `docker compose --profile train`
#   runtime        : /opt/venv from `deps` (no mlflow) + artifacts from the
#                    selected model stage. Final stage, so `docker build .` and
#                    Render both land here by default.
#
# The model is fixed at BUILD time either way: the running API makes no network
# calls at startup and has no dependency on an MLflow server (ADR-0001).
#
#   docker build .                                              # pinned release
#   docker build --build-arg MODEL_SOURCE=train \
#                --build-arg TRAIN_CONFIG=configs/examples/iris.yaml .
# ===========================================================================

ARG PYTHON_VERSION=3.11-slim
ARG MODEL_SOURCE=release

# ---------------------------------------------------------------------------
# Stage: deps -- serving dependencies only
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION} AS deps

# PYTHONDONTWRITEBYTECODE is deliberately NOT set here: letting pip compile
# .pyc files into the venv costs image size but saves several seconds of cold
# start, which is what Render's health check is racing against.
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONUNBUFFERED=1

# libgomp1: LightGBM's manylinux wheels link against OpenMP, which the slim
# base image does not ship. Without it `import lightgbm` fails at unpickle time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Isolated venv so the runtime stage can take the whole tree in one COPY.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" \
    VIRTUAL_ENV=/opt/venv

COPY requirements/base.txt /tmp/requirements/base.txt
RUN python -m pip install --upgrade pip setuptools wheel \
    && pip install -r /tmp/requirements/base.txt

# ---------------------------------------------------------------------------
# Stage: model-release -- fetch + verify the pinned bundle (stdlib only)
# ---------------------------------------------------------------------------
FROM deps AS model-release
WORKDIR /app
COPY model.lock.json ./model.lock.json
COPY scripts/fetch_model.py ./scripts/fetch_model.py
# For a private repo, pass a token without baking it into a layer:
#   docker build --secret id=github_token,env=GITHUB_TOKEN .
RUN --mount=type=secret,id=github_token,required=false \
    GITHUB_TOKEN="$(cat /run/secrets/github_token 2>/dev/null || true)" \
    python scripts/fetch_model.py --lock model.lock.json --dest artifacts \
    && test -s artifacts/models/model.pkl

# ---------------------------------------------------------------------------
# Stage: model-train -- deps + training-only dependencies, train in-build
# ---------------------------------------------------------------------------
FROM deps AS model-train
WORKDIR /app
ARG TRAIN_CONFIG=configs/examples/iris.yaml

COPY requirements/train.txt /tmp/requirements/train.txt
# Constrain the training install to the exact serving versions. The runtime
# image gets its venv from `deps`, so if pip silently bumped numpy/scikit-learn
# here the pickle would be written by one version and unpickled by another.
# Extras are stripped because pip rejects them in a constraints file.
RUN sed -E 's/\[[^]]*\]//' /tmp/requirements/base.txt > /tmp/requirements/constraints.txt \
    && pip install -r /tmp/requirements/train.txt -c /tmp/requirements/constraints.txt

COPY src/ ./src/
COPY configs/ ./configs/

ENV PYTHONPATH=/app \
    MLFLOW_TRACKING_URI=file:./mlruns \
    TRAIN_CONFIG=${TRAIN_CONFIG}

RUN python -m src.pipeline.train_pipeline --config "${TRAIN_CONFIG}" \
    && test -s artifacts/models/model.pkl \
    && echo "model.pkl OK: $(wc -c < artifacts/models/model.pkl) bytes"

# Lets `docker compose --profile train run trainer` retrain against a live
# tracking server (and mounted data) without rebuilding.
CMD ["sh", "-c", "exec python -m src.pipeline.train_pipeline --config \"${TRAIN_CONFIG}\""]

FROM model-train AS trainer

# Resolves to model-release or model-train; BuildKit skips the unused one.
FROM model-${MODEL_SOURCE} AS model

# ---------------------------------------------------------------------------
# Stage: runtime -- serving image
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION} AS runtime

ARG SERVICE_VERSION=dev

LABEL org.opencontainers.image.title="mlops-pipeline" \
      org.opencontainers.image.description="FastAPI inference service: CIC-IDS2017 network intrusion detection (LightGBM) with SHAP explanations." \
      org.opencontainers.image.source="https://github.com/DevOP67/mlops-pipeline" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.base.name="docker.io/library/python:3.11-slim"

# HOME=/tmp because the app user has no home directory: anything that expands
# "~" (joblib temp dirs, etc.) needs a writable path.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    VIRTUAL_ENV=/opt/venv \
    PYTHONPATH=/app \
    MODEL_PATH=/app/artifacts/models/model.pkl \
    PORT=8000 \
    HOME=/tmp \
    LOG_FORMAT=json \
    SERVICE_VERSION=${SERVICE_VERSION}

# libgomp1 for LightGBM (see deps). The only apt package in the runtime image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app

# Serving venv ONLY -- mlflow and the training stack never reach this image.
COPY --from=deps --chown=10001:10001 /opt/venv /opt/venv

COPY --chown=10001:10001 backend/ ./backend/
COPY --chown=10001:10001 src/ ./src/
COPY --chown=10001:10001 configs/ ./configs/

# Everything the selected model stage produced -- never from the host build
# context (.dockerignore excludes artifacts/, so a locally trained model.pkl
# cannot shadow this).
COPY --from=model --chown=10001:10001 /app/artifacts/ /app/artifacts/

USER 10001:10001

EXPOSE 8000

# urllib, not curl: no extra apt packages for a health check.
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD ["python", "-c", "import os,sys,urllib.request;u='http://127.0.0.1:'+os.environ.get('PORT','8000')+'/health';sys.exit(0 if urllib.request.urlopen(u,timeout=4).status==200 else 1)"]

# sh -c so Render's injected $PORT is expanded; exec so uvicorn becomes PID 1
# and receives SIGTERM directly for a graceful shutdown.
CMD ["sh", "-c", "exec uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*' --log-level info"]
