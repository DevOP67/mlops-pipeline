"""Logging setup.

The previous implementation called ``logging.basicConfig()`` on every call and
returned the **root** logger, so every component shared one unnamed logger and
any process importing this package had its root logging hijacked -- including
pytest and uvicorn, which then double-printed.
"""

import json
import logging
import os
import sys
from datetime import datetime, timezone

_CONFIGURED = False

_RESERVED = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "taskName",
}


class JsonFormatter(logging.Formatter):
    """Container-friendly one-line JSON records. No third-party dependency."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        service_version = os.getenv("SERVICE_VERSION")
        if service_version:
            payload["version"] = service_version
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        return json.dumps(payload, default=str)


def configure_logging(level: str | None = None, fmt: str | None = None) -> None:
    """Configure root handlers exactly once. Call from entrypoints only."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    fmt = (fmt or os.getenv("LOG_FORMAT", "text")).lower()

    handler = logging.StreamHandler(sys.stdout)
    if fmt == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s"))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    _CONFIGURED = True


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a named logger. Does NOT configure handlers -- that is the
    entrypoint's job, so importing a component never mutates global state."""
    return logging.getLogger(name or "iris")
