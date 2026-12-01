# ADR-0003: Model promotion happens through a pull request

- **Status:** Accepted
- **Date:** 2026-09-06
- **Deciders:** DevOP67

## Context

Something has to decide which trained model serves production traffic. The
options considered:

1. **Automatic promotion on metric threshold.** A scheduled retrain workflow
   fits a new model, compares a metric against the incumbent, and promotes if it
   wins. The previous `retrain.yml` and `cd.yml` workflows gestured at this —
   though neither worked: the old gate echoed a message in *both* branches of
   its `if` and exited 0 either way, and `cd.yml` keyed its `workflow_run`
   trigger off a workflow name that did not exist, so it never fired.
2. **Manual `workflow_dispatch`.** A human clicks a button in the Actions UI and
   a workflow promotes a chosen run.
3. **Promotion as a code change.** The production model reference lives in the
   repository; changing it is a pull request that CI validates and a human
   reviews and merges.

Option 1 is the one that sounds most impressive and is the most dangerous here.
Automatic promotion delegates a production decision to a single scalar, and a
single scalar is exactly what a subtly broken pipeline is best at producing.
A leaked target, a mislabeled column, a train/test split that overlaps, an
evaluation set that drifted to be easier — each of these *raises* the metric.
An auto-promote gate reads that as success and ships it. This project makes the
failure mode concrete: every recorded run scores accuracy `1.00`, because Iris
is trivially separable. A threshold gate of "promote if accuracy improves or
holds" would promote literally anything.

Option 2 removes the automation but keeps the weakest part: the decision leaves
no artifact. Six months later there is no record of who promoted what, when, or
why — only a mutated pointer in a registry.

There is also a mechanical constraint. Per ADR-0001 the model is baked into the
image, so promotion is already coupled to a build. A promotion mechanism that
bypasses the repository would be inconsistent with how the model reaches
production in the first place.

## Decision

**Promotion is a pull request.** `retrain.yml` runs on a monthly cron and on
manual dispatch. It trains, then `scripts/check_metrics.py` enforces a minimum
primary metric — a gate that exits non-zero on failure, which the old one did
not. Only if that passes does the workflow open a pull request, with the run ID,
the primary metric and its threshold, and the hyperparameters used, in the body.

**Merging that PR is the promotion.** The merge to `main` runs CI — lint, tests,
image build, live-container smoke test — and on green publishes the image and
deploys it behind the `/health` check. The MLflow **alias** `@production` (not
the deprecated stage API, removed in MLflow 3) is moved as part of that flow, so
the registry reflects what is actually serving.

Automation stops one step short of production on purpose. `registry.auto_promote`
may move the `staging` alias unattended, because staging is not serving users;
the `production` alias moves only through a merged PR. The workflow's job is to
produce evidence and put it in front of a human, not to make the call.

The retrain cadence is monthly rather than weekly for a related reason: the
shipped dataset is a static 150-row sklearn built-in, so a weekly retrain would
produce an identical model and a weekly green checkmark that means nothing.
Drift here comes from code and dependency changes, not from new data, and the
schedule should say so honestly.

## Consequences

**What this buys**

- **A human looks at the numbers before they ship.** The scenarios above —
  leakage, mislabeling, an easier eval set — are caught by someone asking "why
  did this jump?", which is a question no threshold can ask.
- **An audit trail that outlives the registry.** Git records who promoted which
  run, when, with what justification, and who approved it. A registry pointer
  records none of that.
- **One mechanism for one kind of change.** Model changes and code changes go
  through the same review, the same CI, the same deploy, and the same rollback.
  There is no second, less-scrutinized path into production.
- **Rollback is `git revert`** plus the redeploy it triggers — no separate
  registry surgery, and the revert is itself reviewed and recorded.
- **Branch protection applies to models.** Whatever rules guard `main` — required
  checks, required review — now guard model promotion for free.

**What this costs**

- **Promotion is not fast.** It takes a PR, a review, a build, and a deploy —
  minutes to hours, not seconds. This system is not designed for models that
  need to be replaced on a fifteen-minute cadence, and if that requirement
  appears, this ADR and ADR-0001 both need revisiting together.
- **It requires an available reviewer.** For a solo project the "review" is the
  author re-reading their own PR, which is weaker than genuine review — but
  still stronger than a threshold, and it still produces the record.
- **Continuous training is off the table** in its fully automatic form. Frequent
  retraining is possible; frequent *unattended promotion to production* is not,
  by design.
- **Unmerged promotion PRs accumulate.** A monthly cron that nobody reviews
  leaves a growing pile of stale branches. That is a visible, fixable mess —
  which is better than an invisible one, but it does need someone to close them.
- **Some ceremony for small changes.** A hyperparameter tweak that is obviously
  an improvement still needs a PR. Accepted: the cost is a few minutes, and the
  alternative is a second path into production that skips review precisely when
  someone is confident — which is when they are most likely to be wrong.
