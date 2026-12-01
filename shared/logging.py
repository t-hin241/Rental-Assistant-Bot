"""Structured JSON logging with `request_id` and without secrets or PII.

Bind the request id received from Go once per request:
`structlog.contextvars.bind_contextvars(request_id=...)`.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

from shared.pii import redact_pii

# Keys whose values never reach a log line.
SECRET_KEYS = frozenset(
    {"api_key", "x-api-key", "authorization", "password", "token", "hf_token", "cookie", "secret"}
)
# Free-text keys that may hold what the customer typed.
TEXT_KEYS = frozenset({"message", "reply", "text", "prompt", "user_message"})


def _scrub(_: Any, __: str, event: dict[str, Any]) -> dict[str, Any]:
    for key in list(event):
        lowered = key.lower()
        if lowered in SECRET_KEYS:
            event[key] = "[REDACTED]"
        elif lowered in TEXT_KEYS and isinstance(event[key], str):
            event[key] = redact_pii(event[key])
    return event


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=level.upper())
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _scrub,
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
