"""MLflow model registry access, using aliases rather than stages.

Why aliases: ``transition_model_version_stage`` is deprecated since MLflow 2.9
and removed in MLflow 3, so stage-based code has a known expiry date. Aliases
are also arbitrary strings, so a version can carry several -- which is what makes
champion/challenger or per-region pointers expressible at all.

This registry is not starting from scratch: ``IrisClassifier`` already has
``staging`` and ``production`` aliases, both pointing at version 3 while version 5
exists. They were set once by hand and drifted. Re-pointing them through a gate
is this module's first real job.
"""

from dataclasses import dataclass
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class PromotionDecision:
    promoted: bool
    reason: str
    version: str | None = None
    alias: str | None = None
    candidate_value: float | None = None
    incumbent_value: float | None = None


class ModelRegistry:
    def __init__(self, tracking_uri: str | None = None, client: Any = None) -> None:
        if client is not None:
            self.client = client
            return
        import mlflow
        from mlflow.tracking import MlflowClient

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()

    def register(self, model_uri: str, name: str, tags: dict | None = None) -> Any:
        from mlflow import register_model

        version = register_model(model_uri=model_uri, name=name, tags=tags or {})
        logger.info("Registered %s version %s", name, version.version)
        return version

    def set_alias(self, name: str, alias: str, version: str | int) -> None:
        self.client.set_registered_model_alias(name, alias, str(version))
        logger.info("Alias %s@%s -> version %s", name, alias, version)

    def get_version_by_alias(self, name: str, alias: str):
        try:
            return self.client.get_model_version_by_alias(name, alias)
        except Exception:  # noqa: BLE001 - alias simply may not exist yet
            return None

    def metric_for_version(self, version: Any, metric: str) -> float | None:
        """Read the metric from the version's source run, falling back to a
        version tag for runs that have since been garbage-collected."""
        tag_value = (getattr(version, "tags", {}) or {}).get(f"metric.{metric}")
        if tag_value is not None:
            try:
                return float(tag_value)
            except (TypeError, ValueError):
                pass
        run_id = getattr(version, "run_id", None)
        if not run_id:
            return None
        try:
            run = self.client.get_run(run_id)
            value = run.data.metrics.get(metric)
            return float(value) if value is not None else None
        except Exception:  # noqa: BLE001
            return None

    def evaluate_gate(self, name: str, gate: dict, candidate_metrics: dict[str, float]) -> PromotionDecision:
        metric = gate.get("metric", "f1_macro")
        min_value = gate.get("min_value")
        must_beat = gate.get("must_beat_alias")
        tolerance = float(gate.get("tolerance", 0.0))

        candidate = candidate_metrics.get(metric)
        if candidate is None:
            return PromotionDecision(False, f"Candidate has no {metric!r} metric", candidate_value=None)

        if min_value is not None and candidate < float(min_value):
            return PromotionDecision(
                False, f"{metric}={candidate:.4f} is below the floor of {min_value}", candidate_value=candidate
            )

        incumbent_value = None
        if must_beat:
            incumbent = self.get_version_by_alias(name, must_beat)
            if incumbent is not None:
                incumbent_value = self.metric_for_version(incumbent, metric)
                if incumbent_value is not None and candidate < incumbent_value - tolerance:
                    return PromotionDecision(
                        False,
                        f"{metric}={candidate:.4f} does not beat @{must_beat} ({incumbent_value:.4f})",
                        candidate_value=candidate,
                        incumbent_value=incumbent_value,
                    )

        return PromotionDecision(
            True,
            f"{metric}={candidate:.4f} passed the gate",
            candidate_value=candidate,
            incumbent_value=incumbent_value,
        )

    def promote(
        self,
        name: str,
        version: str,
        alias: str,
        gate: dict | None = None,
        candidate_metrics: dict[str, float] | None = None,
    ) -> PromotionDecision:
        if gate:
            decision = self.evaluate_gate(name, gate, candidate_metrics or {})
            if not decision.promoted:
                logger.warning("Not promoting %s v%s to @%s: %s", name, version, alias, decision.reason)
                return decision

        self.set_alias(name, alias, version)
        return PromotionDecision(True, f"Promoted to @{alias}", version=str(version), alias=alias)

    def describe(self, name: str) -> list[dict]:
        rows = []
        for version in self.client.search_model_versions(f"name='{name}'"):
            rows.append(
                {
                    "version": version.version,
                    "aliases": list(getattr(version, "aliases", []) or []),
                    "run_id": getattr(version, "run_id", None),
                }
            )
        return sorted(rows, key=lambda r: int(r["version"]))
