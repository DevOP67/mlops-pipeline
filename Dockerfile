# syntax=docker/dockerfile:1
# ===========================================================================
# Iris Intelligence — multi-stage image
#
#   deps    : serving dependencies only, installed into /opt/venv
#   trainer : deps + training dependencies, runs the training pipeline and
#             bakes artifacts/models/model.pkl into the image
#   runtime : /opt/venv from `deps` (NO mlflow, NO pandas) + the model
#             artifact from `trainer`. Final stage, so `docker build .` and
#             Render's Docker runtime both land here by default.
#
# The model is baked in at build time: the running API has zero dependency on
# an MLflow tracking server.
# ===========================================================================

ARG PYTHON_VERSION=3.11-slim

# ---------------------------------------------------------------------------
# Stage 1: deps — serving dependencies only
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION} AS deps

# PYTHONDONTWRITEBYTECODE is deliberately NOT set here: letting pip compile
# .pyc files into the venv costs image size but saves several seconds of cold
# start, which is what Render's health check is racing against.
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONUNBUFFERED=1

# Isolated venv so the runtime stage can take the whole tree in one COPY.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" \
    VIRTUAL_ENV=/opt/venv

COPY requirements/base.txt /tmp/requirements/base.txt
RUN python -m pip install --upgrade pip setuptools wheel \
    && pip install -r /tmp/requirements/base.txt

# ---------------------------------------------------------------------------
# Stage 2: trainer — deps + training-only dependencies (mlflow, pandas)
# ---------------------------------------------------------------------------
FROM deps AS trainer

WORKDIR /app

COPY requirements/train.txt /tmp/requirements/train.txt

# Constrain the training install to the exact serving versions. The runtime
# image gets its venv from `deps`, so if pip silently bumped numpy/scikit-learn
# here the pickle would be written by one version and unpickled by another.
# Extras are stripped because pip rejects them in a constraints file.
RUN sed -E 's/\[[^]]*\]//' /tmp/requirements/base.txt > /tmp/requirements/constraints.txt \
    && pip install -r /tmp/requirements/train.txt -c /tmp/requirements/constraints.txt

COPY src/ ./src/
COPY configs/ ./configs/

# File-backed tracking store, identical to what CI uses. Nothing here is
# copied into the runtime image; it exists only so the run is recorded.
ENV PYTHONPATH=/app \
    MLFLOW_TRACKING_URI=file:./mlruns

# Train, then fail the build loudly if the artifact is missing or empty.
RUN python -m src.pipeline.train_pipeline \
    && test -s artifacts/models/model.pkl \
    && echo "model.pkl OK: $(wc -c < artifacts/models/model.pkl) bytes"

# Lets `docker compose --profile train run trainer` retrain against a live
# tracking server without rebuilding.
CMD ["python", "-m", "src.pipeline.train_pipeline"]

# ---------------------------------------------------------------------------
# Stage 3: runtime — serving image
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION} AS runtime

LABEL org.opencontainers.image.title="iris-intelligence" \
      org.opencontainers.image.description="FastAPI inference service for Iris species classification (scikit-learn RandomForest)." \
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
    HOME=/tmp

# uid/gid 10001: high, fixed, and outside the host's normal user range.
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app

# Serving venv ONLY — this comes from `deps`, so mlflow and pandas (installed
# in the `trainer` stage) never reach the runtime image.
COPY --from=deps --chown=10001:10001 /opt/venv /opt/venv

# Application code.
COPY --chown=10001:10001 backend/ ./backend/
COPY --chown=10001:10001 src/ ./src/
COPY --chown=10001:10001 configs/ ./configs/

# Everything the trainer stage produced — never from the host build context
# (.dockerignore excludes artifacts/, so a locally trained Windows model.pkl
# cannot shadow this). The whole tree is copied, not just model.pkl, because
# configs/config.yaml also declares artifacts/models/metadata.json and
# artifacts/metrics.json, which the serving layer reads.
COPY --from=trainer --chown=10001:10001 /app/artifacts/ /app/artifacts/

USER 10001:10001

EXPOSE 8000

# urllib, not curl: the image stays apt-free (no curl/wget installed).
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD ["python", "-c", "import os,sys,urllib.request;u='http://127.0.0.1:'+os.environ.get('PORT','8000')+'/health';sys.exit(0 if urllib.request.urlopen(u,timeout=4).status==200 else 1)"]

# sh -c so Render's injected $PORT is expanded; exec so uvicorn becomes PID 1
# and receives SIGTERM directly for a graceful shutdown.
CMD ["sh", "-c", "exec uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*' --log-level info"]
