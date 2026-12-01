# ==============================================================================
#  MLOps Pipeline — Developer Makefile
#  Usage:  make <target>
#  On Windows with Git Bash or WSL, use:  bash -c "make <target>"
# ==============================================================================

.PHONY: help setup train serve test lint format clean logs status

# Cross-platform venv layout: Windows puts binaries in Scripts/, POSIX in bin/.
ifeq ($(OS),Windows_NT)
  VENV_BIN := venv/Scripts
else
  VENV_BIN := venv/bin
endif
PYTHON   := $(VENV_BIN)/python
PIP      := $(VENV_BIN)/pip
UVICORN  := $(VENV_BIN)/uvicorn
MLFLOW   := $(VENV_BIN)/mlflow
PYTEST   := $(VENV_BIN)/pytest
PYTHONPATH := .

help:  ## 📋 Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ── Environment ───────────────────────────────────────────────────────────────

setup: ## 🐍 Create virtualenv and install all dependencies
	python -m venv venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[train,dev]"
	@echo "✅ Environment ready. Run 'make serve' to start the API."

# ── Pipeline ──────────────────────────────────────────────────────────────────

mlflow-server: ## 📊 Start MLflow tracking UI on http://localhost:5000
	$(MLFLOW) server \
	  --backend-store-uri sqlite:///mlflow.db \
	  --default-artifact-root ./mlruns \
	  --host 127.0.0.1 \
	  --port 5000

train: ## 🤖 Run the ML training pipeline
	PYTHONPATH=$(PYTHONPATH) MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
	  $(PYTHON) -m src.pipeline.train_pipeline

train-local: ## 🤖 Run training with file-based MLflow (no server needed)
	PYTHONPATH=$(PYTHONPATH) MLFLOW_TRACKING_URI=file:./mlruns \
	  $(PYTHON) -m src.pipeline.train_pipeline

# ── API ───────────────────────────────────────────────────────────────────────

serve: ## 🌐 Start FastAPI dev server on http://localhost:8000
	PYTHONPATH=$(PYTHONPATH) \
	  $(UVICORN) backend.app:app \
	  --host 127.0.0.1 --port 8000 --reload

# ── Testing ───────────────────────────────────────────────────────────────────

test: ## ✅ Run all tests with coverage
	PYTHONPATH=$(PYTHONPATH) MLFLOW_TRACKING_URI=file:./mlruns \
	  $(PYTEST) tests/ --cov=src --cov=backend \
	  --cov-report=term-missing -v

test-unit: ## ✅ Run only unit tests (fast)
	PYTHONPATH=$(PYTHONPATH) MLFLOW_TRACKING_URI=file:./mlruns \
	  $(PYTEST) tests/test_pipeline.py -v -m "not integration"

test-api: ## ✅ Run only API tests
	PYTHONPATH=$(PYTHONPATH) MLFLOW_TRACKING_URI=file:./mlruns \
	  $(PYTEST) tests/test_api.py -v

# ── Code Quality ──────────────────────────────────────────────────────────────

lint: ## 🔍 Run flake8 linter
	$(PYTHON) -m flake8 src/ backend/ tests/ \
	  --max-line-length=120 --exclude=venv,__pycache__

format: ## 🎨 Auto-format code with black + isort
	$(PYTHON) -m black . --exclude "venv/"
	$(PYTHON) -m isort . --skip venv

format-check: ## 🎨 Check formatting without modifying files
	$(PYTHON) -m black --check . --exclude "venv/"
	$(PYTHON) -m isort --check-only . --skip venv

# ── Utilities ─────────────────────────────────────────────────────────────────

logs: ## 📜 Tail the latest deployment log
	@tail -f logs/deploy.log 2>/dev/null || echo "No log file found yet."

clean: ## 🧹 Remove pycache, coverage files, and temp artifacts
	find . -type d -name "__pycache__" -not -path "./venv/*" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -not -path "./venv/*" -delete 2>/dev/null || true
	rm -f coverage.xml .coverage
	@echo "✅ Cleaned."

status: ## 📡 Check if API and MLflow are running (Linux/Mac only)
	@curl -sf http://127.0.0.1:8000/ && echo "✅ API is UP" || echo "❌ API is DOWN"
	@curl -sf http://127.0.0.1:5000/ && echo "✅ MLflow is UP" || echo "❌ MLflow is DOWN"

# ── Docker ────────────────────────────────────────────────────────────────────

docker-build: ## 🐳 Build the container image
	docker build -t mlops-pipeline:local .

docker-run: ## 🐳 Run the image locally on :8000
	docker run --rm -p 8000:8000 mlops-pipeline:local

up: ## 🐳 Start the API (+ MLflow UI on :5000) via compose
	docker compose up --build

down: ## 🐳 Stop the compose stack
	docker compose down

train-docker: ## 🐳 Run a training job against the compose MLflow server
	docker compose --profile train up trainer

smoke: ## 🔬 Hit every endpoint against a running API on :8000
	@curl -fsS localhost:8000/health && echo "" && \
	 curl -fsS localhost:8000/ready && echo "" && \
	 curl -fsS -X POST localhost:8000/predict -H 'Content-Type: application/json' \
	   -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}' && echo ""

promote-status: ## 🏷️  Show registered versions and their aliases
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m src.pipeline.promote --status
