"""Structured logging configuration for gsift.

Provides JSON-line formatting for production/serve mode and a helper to
wire up the root logger.  Import this module only from CLI entry-points;
library code should never configure logging directly.
"""

import json
import logging
from typing import Any


# Attributes that are always present on a LogRecord — we exclude them from
# the extra-fields pass so the JSON stays clean.
_STANDARD_LOG_ATTRS: frozenset[str] = frozenset({
    "name", "msg", "args", "created", "relativeCreated", "msecs",
    "levelname", "levelno", "pathname", "filename", "module",
    "funcName", "lineno", "thread", "threadName", "process", "processName",
    "exc_info", "exc_text", "stack_info", "message", "taskName",
})


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects.

    Each record becomes one JSON object with at minimum:
      {"ts": "...", "level": "...", "logger": "...", "msg": "..."}

    Any extra fields passed via ``logger.error("...", extra={...})`` are
    merged in at the top level, enabling structured events like:
      {"event": "extraction_failed", "file_id": "...", "error": "...", "attempt": 1}
    """

    def format(self, record: logging.LogRecord) -> str:
        record.message = record.getMessage()
        log_dict: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.message,
        }
        # Merge extra fields (e.g. event, file_id, error, attempt)
        for key, value in record.__dict__.items():
            if key not in _STANDARD_LOG_ATTRS and not key.startswith("_") and key not in log_dict:
                log_dict[key] = value
        if record.exc_info:
            log_dict["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_dict, default=str)


def configure_json_logging() -> None:
    """Configure the root logger to emit one JSON object per line.

    Safe to call multiple times — replaces any existing handlers on the
    root logger so there are no duplicate outputs.
    """
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


# Log-config dict accepted by ``uvicorn.run(log_config=...)``.
# References JsonFormatter by dotted import path so uvicorn can instantiate it.
UVICORN_JSON_LOG_CONFIG: dict[str, Any] = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "json": {
            "()": "gsift.core.log_config.JsonFormatter",
        }
    },
    "handlers": {
        "default": {
            "class": "logging.StreamHandler",
            "formatter": "json",
            "stream": "ext://sys.stdout",
        }
    },
    "loggers": {
        "uvicorn": {"handlers": ["default"], "level": "INFO", "propagate": False},
        "uvicorn.error": {"handlers": ["default"], "level": "ERROR", "propagate": False},
        "uvicorn.access": {"handlers": ["default"], "level": "INFO", "propagate": False},
    },
}
