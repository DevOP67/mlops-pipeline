# syntax=docker/dockerfile:1
# ===========================================================================
# Streamlit dashboard image (built from the repo root as context):
#
#   docker build -f dashboard/Dockerfile .
#
# A separate file rather than a stage of ./Dockerfile because Render blueprints
# cannot select a build target. It carries the model release bundle's
# non-model files (reference sample, per-class report, confusion matrix, MLflow
# runs snapshot) fetched + verified exactly like the API image, so the Monitor
# and Model pages describe the same model the API serves.
# ===========================================================================

ARG PYTHON_VERSION=3.11-slim
ARG MODEL_SOURCE=release

FROM python:${PYTHON_VERSION} AS base
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONUNBUFFERED=1
WORKDIR /app

# --- bundle from the pinned release (default) ------------------------------
FROM base AS bundle-release
COPY model.lock.json ./model.lock.json
COPY scripts/fetch_model.py ./scripts/fetch_model.py
RUN --mount=type=secret,id=github_token,required=false \
    GITHUB_TOKEN="$(cat /run/secrets/github_token 2>/dev/null || true)" \
    python scripts/fetch_model.py --lock model.lock.json --dest artifacts \
    && rm -f artifacts/models/model.pkl

# --- no release pinned yet: an empty bundle, the pages degrade gracefully ---
FROM base AS bundle-train
RUN mkdir -p artifacts

FROM bundle-${MODEL_SOURCE} AS bundle

# --- runtime ----------------------------------------------------------------
FROM base AS runtime

COPY requirements/dashboard.txt /tmp/requirements/dashboard.txt
RUN pip install -r /tmp/requirements/dashboard.txt \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin app

ENV PYTHONPATH=/app \
    HOME=/tmp \
    ARTIFACTS_DIR=/app/artifacts \
    API_URL=http://localhost:8000 \
    PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

# Only what the dashboard imports: its own package, the config + monitoring +
# text helpers from src/ (no sklearn, no training stack), and the configs.
COPY --chown=10001:10001 dashboard/ ./dashboard/
COPY --chown=10001:10001 src/__init__.py ./src/__init__.py
COPY --chown=10001:10001 src/config.py ./src/config.py
COPY --chown=10001:10001 src/monitoring/ ./src/monitoring/
COPY --chown=10001:10001 src/utils/ ./src/utils/
COPY --chown=10001:10001 src/pipeline/__init__.py src/pipeline/drift.py ./src/pipeline/
COPY --chown=10001:10001 configs/ ./configs/
COPY --from=bundle --chown=10001:10001 /app/artifacts/ /app/artifacts/

USER 10001:10001
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os,sys,urllib.request;u='http://127.0.0.1:'+os.environ.get('PORT','8501')+'/_stcore/health';sys.exit(0 if urllib.request.urlopen(u,timeout=4).status==200 else 1)"]

CMD ["sh", "-c", "exec streamlit run dashboard/Home.py --server.port ${PORT:-8501} --server.address 0.0.0.0"]
