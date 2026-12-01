# ADR-0002: Docker as the deployment unit, replacing VM + systemd + nginx

- **Status:** Accepted
- **Date:** 2026-09-06
- **Deciders:** DevOP67
- **Supersedes:** the `deploy/` provisioning scripts, now removed

## Context

The original deployment path was a set of shell scripts and unit files under
`deploy/`: `setup_server.sh` to provision a Linux VM, `deploy.sh` and
`rollback.sh` to push code onto it, `mlops-api.service` and `mlflow.service`
systemd units to keep processes running, an nginx reverse proxy, a
`sudoers.conf` granting the deploy user permission to restart services, and a
separate `render_build.sh` for the hosted path.

That approach has a specific structural problem: **the deployment target is
configured, not built.** Its correctness lives in the accumulated effects of
scripts run against a mutable machine — which Python version is installed, which
system packages exist, what state the last failed deploy left behind. None of
that is captured anywhere reviewable. Two servers provisioned from the same
scripts a month apart are not the same server, and neither is reproducible
locally. In practice the scripts were never verified against a live host, so
they were an unfalsifiable claim about how deployment worked.

The hosted path was broken in a way that makes the point concretely: every
`deploy/*.sh` was committed mode `100644` (not executable) with CRLF line
endings, so Render's `buildCommand: ./deploy/render_build.sh` could only ever
fail with `Permission denied` or `set: Illegal option -\r`. Nothing in the repo
could have caught that, because nothing in the repo ever ran it.

Secondary costs: the setup requires an SSH-reachable host with a sudoers grant
(a persistent credential and a real attack surface), it cannot be exercised in
CI, and a contributor cannot run the production configuration on a laptop.

## Decision

**The container image is the deployment unit.** A multi-stage `Dockerfile`
(`deps` → `trainer` → `runtime`) defines the runtime environment;
`docker-compose.yml` defines the local topology — the API, an MLflow tracking
server, and a `train` profile so a plain `up` never retrains. Images are built
in CI, smoke-tested as a running container, and published to GHCR.

Render switches from `env: python` with a shell `buildCommand` to
`runtime: docker` with `dockerfilePath: ./Dockerfile`, and `healthCheckPath:
/health` gates the rollout. The `deploy/` directory — provisioning scripts,
systemd units, nginx config, sudoers grant — is deleted rather than kept "just
in case"; unmaintained deployment scripts are worse than none, because they
document a path nobody has walked.

## Consequences

**What this buys**

- **The environment is built, not configured.** The Dockerfile is the complete,
  reviewable, diffable specification of the runtime. A change to the deployment
  environment shows up in a pull request.
- **Local and production are the same artifact.** `docker run <tag>` on a laptop
  is the same bytes Render runs. "Works on my machine" stops being a category of
  bug.
- **Deployment is testable in CI.** The image builds and can be smoke-tested on
  every push. The old scripts could only be tested by running them against a
  real server and observing the damage.
- **No standing SSH credential or sudoers grant.** The deploy path is
  push-to-registry, pull-by-platform. Nothing holds shell access to a host.
- **Rollback is a tag.** Redeploy the previous image; the whole environment goes
  back, not just the application code.
- **Portability.** Anything that runs OCI images — Render, Fly, Cloud Run, ECS,
  a Kubernetes cluster, a laptop — is now a valid target without new scripts.

**What this costs**

- **Docker becomes a hard prerequisite** for the recommended local workflow. The
  plain-Python path still works and stays documented, but it is now the
  secondary path.
- **Slower iteration on dependency changes.** Editing `requirements.txt` means
  rebuilding a layer rather than running `pip install` in a live venv. Layer
  caching mitigates this; it does not eliminate it.
- **Less control over the host.** Kernel tuning, custom nginx rules, and
  co-located sidecar processes are no longer freely available. None are needed
  today; adopting one would mean revisiting this.
- **A registry dependency for deployment** (not for serving — see ADR-0001). If
  GHCR is unavailable, new deploys are blocked, though running containers are
  unaffected.
- **Image size and build time** are now things that need occasional attention,
  in a way that rsyncing source files was not.
