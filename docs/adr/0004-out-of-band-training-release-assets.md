# ADR-0004: Out-of-band training; models published as verified release assets

- **Status:** Accepted
- **Date:** 2026-12-01
- **Deciders:** DevOP67
- **Partially supersedes:** [ADR-0001](0001-bake-model-into-image.md), in the part about where training runs. The
  model is still baked into the image at build time.

## Context

ADR-0001 trained the model inside the Docker build. That worked because Iris trains in under a second from data
that ships with scikit-learn. It listed its own revisit triggers: *"training time exceeds a few minutes, model size
exceeds a few hundred megabytes"*.

The headline model is now a LightGBM intrusion detector trained on CIC-IDS2017:

- The data is about 1 GB of CSV (about 2.8M flows) from the Canadian Institute for Cybersecurity. It is not in the
  repository and isn't something every image build or CI run should download.
- Training on the full data takes minutes and needs gigabytes of RAM. GitHub's runners and Render's free tier are
  the wrong place for that, and Colab or a workstation is the right one.
- The trained model must still be reproducible, reviewable and tamper-evident. "Someone uploaded a pickle" is not
  a release process, and a pickle is executable code.

Retraining in CI on a committed sample was considered and rejected by the maintainer. It would keep the build
self-contained, but the deployed model would then not be the model trained on the real data.

## Decision

1. **Training runs out-of-band** with the same entrypoint and config as everywhere else
   (`mlops-train`, `configs/config.yaml`). It logs to MLflow and writes `artifacts/`.
2. **`scripts/package_model.py` bundles** `model.pkl`, `metadata.json`, `metrics.json` (with the per-class report),
   `confusion_matrix.json`, `reference.parquet` (the drift reference sample) and `runs.json` (an MLflow snapshot)
   into one tarball, and writes **`model.lock.json`**: the asset's URL, its sha256, and its headline metric.
3. **The bundle is published as a GitHub Release asset.** Releases are immutable-by-convention, versioned and
   publicly downloadable for a public repo.
4. **`model.lock.json` is the only pointer to "the production model"**, and it changes only through a pull request.
   The Retrain workflow downloads a named release, verifies its checksum, gates it with `check_metrics.py`
   (floor *and* "must beat the currently pinned model") and opens that PR. ADR-0003 is unchanged: merging is the
   promotion.
5. **Images fetch the pinned bundle at build time** (`scripts/fetch_model.py`, stdlib only, in the
   `model-release` stage). It refuses any byte that doesn't match the sha256 and any tar member with an absolute or
   `..` path. The running container still makes **no network calls at boot**; that part of ADR-0001 stands.
6. A `MODEL_SOURCE=train` build path keeps in-build training for the small example configs. CI uses it only while
   no release is pinned, and in that state it **does not publish or deploy**.

## Consequences

**What this buys**

- Training is no longer bounded by CI or by image-build time.
- The model that serves is identified by a content hash in version control, reviewed in a PR, and verified at every
  build. A swapped asset fails the build instead of shipping.
- The image is still the unit of deployment and rollback. Rolling back means reverting `model.lock.json`, or
  redeploying an earlier `:sha-…` image tag.
- The drift reference sample and evaluation reports travel with the model they describe.

**What this costs**

- **CI can no longer reproduce the production model.** It reproduces the *pipeline* (tests train the headline config
  on a synthetic fixture), but the released bytes come from a machine CI doesn't control. The mitigations are the
  recorded `git_sha` and library versions in `metadata.json`, the MLflow run, and the sha256 pin. Reproducing the
  exact model needs the same data, commit and library versions.
- **Pickle trust moves to the release publisher.** The sha256 proves the bytes are the reviewed ones, not that the
  reviewed ones are benign. Only maintainers can publish releases.
- **Private repositories need a token at build time.** That is supported through a BuildKit secret and never baked
  into a layer.
- **One more moving part** (the lock file) that must stay in sync with a release. `fetch_model.py` makes a
  mismatch a loud build failure, not a silent one.

**Revisit when:** model size exceeds GitHub's release-asset limit or Render's image-size comfort, retraining becomes
sub-daily, or a managed registry (MLflow with object storage) is deployed and can provide the same
content-addressed, PR-gated pointer.
