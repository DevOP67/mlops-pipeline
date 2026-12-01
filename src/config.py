"""Config loading: env interpolation, dotted overrides, and a legacy shim."""

import os
import re
from pathlib import Path
from typing import Any, Sequence

import yaml

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

DEFAULT_CONFIG_PATH = "configs/config.yaml"


class ConfigError(ValueError):
    """Raised with the offending key path when a config is malformed."""


def _resolve_env(node: Any) -> Any:
    if isinstance(node, str):
        return _ENV_RE.sub(lambda m: os.getenv(m.group(1), m.group(2) or ""), node)
    if isinstance(node, dict):
        return {k: _resolve_env(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve_env(v) for v in node]
    return node


def _coerce(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def apply_overrides(cfg: dict, pairs: Sequence[str]) -> dict:
    """Apply ``a.b.c=value`` overrides. Used by --set and by CI retraining.

    Steps are addressable by name (``model.steps.classifier.params.n_estimators``)
    so a workflow never has to know a list index.
    """
    for pair in pairs:
        if "=" not in pair:
            raise ConfigError(f"Override must be key=value, got: {pair!r}")
        key, raw = pair.split("=", 1)
        node: Any = cfg
        parts = key.split(".")
        for i, part in enumerate(parts[:-1]):
            if isinstance(node, list):
                match = next((s for s in node if isinstance(s, dict) and s.get("name") == part), None)
                if match is None:
                    raise ConfigError(f"No step named {part!r} while resolving {key!r}")
                node = match
                continue
            if part not in node:
                raise ConfigError(f"Unknown config key {'.'.join(parts[: i + 1])!r} in override {key!r}")
            node = node[part]
        node[parts[-1]] = _coerce(raw)
    return cfg


def migrate_legacy(raw: dict) -> dict:
    """Map the v1 schema onto v2 so old configs keep working for one release."""
    if raw.get("version") == 2:
        return raw

    import warnings

    warnings.warn(
        "Loading a v1 config; migrating in memory. Update to the v2 schema "
        "(see configs/config.yaml) -- this shim will be removed.",
        DeprecationWarning,
        stacklevel=2,
    )
    model = raw.get("model", {}) or {}
    training = raw.get("training", {}) or {}
    migrated: dict[str, Any] = {
        "version": 2,
        "experiment": raw.get("experiment", {"name": "Default"}),
        "data": {
            "source": {"type": "sklearn", "dataset": "iris"},
            "target": "target",
            "split": {
                "test_size": training.get("test_size", 0.2),
                "random_state": model.get("random_state", 42),
                "stratify": True,
            },
        },
        "model": {
            "registered_name": "IrisClassifier",
            "task": "classification",
            "steps": [
                {"name": "scaler", "class": "sklearn.preprocessing.StandardScaler", "params": {}},
                {
                    "name": "classifier",
                    "class": "sklearn.ensemble.RandomForestClassifier",
                    "params": {k: v for k, v in model.items()},
                },
            ],
        },
    }
    return migrated


def validate(cfg: dict) -> None:
    for key in ("data", "model", "experiment"):
        if key not in cfg:
            raise ConfigError(f"Missing required top-level section: {key!r}")
    steps = cfg["model"].get("steps")
    if not steps:
        raise ConfigError("model.steps must contain at least one step")
    for i, step in enumerate(steps):
        for field_name in ("name", "class"):
            if field_name not in step:
                raise ConfigError(f"model.steps[{i}] missing {field_name!r}")
    _validate_data(cfg["data"])


def _validate_data(data: dict) -> None:
    mode = data.get("normalize_column_names")
    if mode not in (None, False, "strip", "slug"):
        raise ConfigError(f"data.normalize_column_names must be 'strip', 'slug' or null, got {mode!r}")

    target_map = data.get("target_map")
    if target_map is not None and not isinstance(target_map, dict):
        raise ConfigError("data.target_map must be a mapping of {raw_label: new_label | null}")

    path = (data.get("source") or {}).get("path")
    if path is not None and not isinstance(path, (str, list)):
        raise ConfigError("data.source.path must be a path, a glob, or a list of them")

    cap = (data.get("split") or {}).get("train_max_per_class")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0):
        raise ConfigError(f"data.split.train_max_per_class must be a positive integer, got {cap!r}")


class Config:
    """Thin dict wrapper. ``__getitem__`` is kept so existing call sites and
    tests that do ``config["model"]`` keep working."""

    def __init__(self, raw: dict, path: str | None = None) -> None:
        self.raw = raw
        self.path = path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def __contains__(self, key: str) -> bool:
        return key in self.raw

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def data(self) -> dict:
        return self.raw["data"]

    @property
    def model(self) -> dict:
        return self.raw["model"]

    @property
    def evaluation(self) -> dict:
        return self.raw.get("evaluation", {})

    @property
    def registry(self) -> dict:
        return self.raw.get("registry", {})

    @property
    def artifacts(self) -> dict:
        return self.raw.get("artifacts", {})

    @property
    def serving(self) -> dict:
        return self.raw.get("serving", {})

    @property
    def security(self) -> dict:
        return self.raw.get("security", {})

    @property
    def allowed_prefixes(self) -> tuple[str, ...]:
        from src.components.model_factory import DEFAULT_ALLOWED_PREFIXES

        return tuple(self.security.get("allowed_module_prefixes") or DEFAULT_ALLOWED_PREFIXES)


def _locate(path: str | os.PathLike | None) -> Path:
    if path:
        return Path(path)
    candidate = Path(DEFAULT_CONFIG_PATH)
    if candidate.exists():
        return candidate
    return Path(__file__).resolve().parent.parent / DEFAULT_CONFIG_PATH


def load_config(path: str | os.PathLike | None = None, overrides: Sequence[str] = ()) -> Config:
    resolved = _locate(path)
    if not resolved.exists():
        raise ConfigError(f"Config not found: {resolved}")
    with open(resolved, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    raw = migrate_legacy(raw)
    raw = _resolve_env(raw)
    if overrides:
        raw = apply_overrides(raw, overrides)
    validate(raw)
    return Config(raw, str(resolved))
