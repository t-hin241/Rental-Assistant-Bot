"""Who the chatbot is calling the website for (decision T2, 2026-12-01).

The website counts `POST /availability` and `POST /quotes` per IP; for the
chatbot (one IP) it will count per customer when the request carries the
service key. The orchestrator sets the pseudonymous caller of the current turn
here; `WebeeClient` forwards it. Never a real id: `user.ref` (HMAC made by Go)
or, for guests, a hash of the chat session.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_caller: ContextVar[str | None] = ContextVar("webee_caller", default=None)


def caller_ref(user_ref: str | None, session_id: str) -> str:
    if user_ref:
        return f"u:{user_ref}"
    digest = hashlib.sha256(session_id.encode()).hexdigest()[:16]
    return f"g:{digest}"


def current_caller() -> str | None:
    return _caller.get()


@contextmanager
def acting_for(ref: str) -> Iterator[None]:
    token = _caller.set(ref)
    try:
        yield
    finally:
        _caller.reset(token)
