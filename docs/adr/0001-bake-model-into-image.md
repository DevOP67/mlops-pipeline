# ADR-0001: Bake the trained model into the container image

- **Status:** Accepted; **partially superseded by [ADR-0004](0004-out-of-band-training-release-assets.md)**
  (2026-12-01). The model is still baked in at build time with no boot-time fetch. What changed is that the
  production model is now trained out-of-band and fetched (sha256-verified) during the build, instead of being
  trained during it.
- **Date:** 2026-09-06
- **Deciders:** DevOP67

## Context

The inference service needs a trained model before it can answer `/predict`.
There are two common ways to get one there:

1. **Fetch at boot.** The container starts, reaches out to a model registry
   (MLflow, S3, an artifact store), downloads the artifact, and begins serving.
2. **Bake at build.** The training step runs during the image build, and the
   resulting artifact is copied into the image as a layer.

The previous iteration of this repo nominally intended option 1 — some
documentation described `model_service.py` resolving `models:/IrisClassifier@production`
with retry logic — but the code never did that; it pickle-loaded a local file.
That gap between the documented and actual boot path is itself part of the
motivation for writing this down.

Constraints that matter here:

- The target deployment is Render's free tier, where instances spin down when
  idle and cold-start on the next request. Every boot-time dependency is paid
  again on every cold start, and paid while a user is waiting.
- MLflow in this project runs in single-user dev mode against SQLite. It is not
  something an inference container should depend on at runtime.
- This is a portfolio artifact. A reviewer pulling the image should get a
  working API immediately, without credentials or a running registry.

## Decision

**The model artifact is produced during the image build and shipped inside the
image.** The service loads it from the local filesystem at `MODEL_PATH`
(default `artifacts/models/model.pkl`) and makes no network calls at startup.

A given image tag therefore identifies exactly one model. `:<sha>` is the
immutable reference; `:latest` tracks `main`. Deploying a new model means
building and deploying a new image — there is no other path.

## Consequences

**What this buys**

- **No boot-time failure mode.** The container cannot start-and-then-fail
  because a registry was unreachable, credentials expired, or an artifact was
  deleted. If the image builds, it serves.
- **Cold starts stay cheap.** Nothing is downloaded on the critical path when
  Render wakes an idle instance.
- **Reproducibility is exact.** `docker run ghcr.io/devop67/mlops-pipeline:<sha>`
  reproduces the same predictions six months from now, with no dependency on
  external state that may have moved.
- **The image is the unit of rollback.** Rolling back a model is redeploying an
  earlier tag — the same mechanism as rolling back code, with no separate
  registry operation to get wrong.
- **No runtime credentials.** The serving container needs no registry access,
  which removes a class of secrets from the deployment.

**What this costs**

- **Retraining requires a rebuild and redeploy.** A model cannot be swapped in a
  running container. For a weekly-or-slower retrain cadence this is fine; for
  hourly retraining it would not be, and this ADR should be revisited if that
  changes.
- **Build times grow with training time.** Iris trains in under a second. A model
  that takes twenty minutes to fit would make every image build take twenty
  minutes, and the training step would need to move to a separate job that
  publishes an artifact the build consumes.
- **Images grow.** The artifact and its dependencies ship together. Acceptable
  for a small sklearn pipeline; a multi-gigabyte model would argue the other way.
- **No A/B or shadow deployment from one image.** Serving two models means
  running two containers.

**Revisit when:** training time exceeds a few minutes, model size exceeds a few
hundred megabytes, or retraining cadence goes sub-daily.
