"""`SessionStore` implementations (Stage 8, step 1). TTL 24h.

- `InMemorySessionStore`: tests, CLI.
- `RedisSessionStore`: local Docker Compose.
- `PostgresSessionStore`: deploy targets without Redis (`chat_sessions` table).
State holds PII-masked text only.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import Any

from services.orchestrator.contracts import ConversationState

SESSION_TTL_SECONDS = 24 * 3600
_REDIS_PREFIX = "ra:session:"


class InMemorySessionStore:
    def __init__(self, ttl_seconds: int = SESSION_TTL_SECONDS, now=time.monotonic) -> None:
        self._items: dict[str, tuple[float, str]] = {}
        self._ttl = ttl_seconds
        self._now = now

    def load(self, session_id: str) -> ConversationState | None:
        hit = self._items.get(session_id)
        if hit is None or hit[0] < self._now():
            self._items.pop(session_id, None)
            return None
        return ConversationState.model_validate_json(hit[1])

    def save(self, state: ConversationState) -> None:
        self._items[state.session_id] = (self._now() + self._ttl, state.model_dump_json())

    def delete(self, session_id: str) -> None:
        self._items.pop(session_id, None)


class RedisSessionStore:
    def __init__(self, client: Any, ttl_seconds: int = SESSION_TTL_SECONDS) -> None:
        self._r = client  # redis.Redis
        self._ttl = ttl_seconds

    @classmethod
    def from_url(cls, url: str) -> RedisSessionStore:
        import redis

        return cls(redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2))

    def load(self, session_id: str) -> ConversationState | None:
        raw = self._r.get(_REDIS_PREFIX + session_id)
        return ConversationState.model_validate_json(raw) if raw else None

    def save(self, state: ConversationState) -> None:
        self._r.setex(_REDIS_PREFIX + state.session_id, self._ttl, state.model_dump_json())

    def delete(self, session_id: str) -> None:
        self._r.delete(_REDIS_PREFIX + session_id)


class PostgresSessionStore:
    """Uses `chat_sessions`; parameters are always bound, never formatted in."""

    def __init__(self, conninfo: str, ttl_seconds: int = SESSION_TTL_SECONDS) -> None:
        import psycopg

        self._connect = lambda: psycopg.connect(conninfo, connect_timeout=3)
        self._ttl = ttl_seconds

    def load(self, session_id: str) -> ConversationState | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state FROM chat_sessions WHERE session_id = %s AND expires_at > now()",
                (session_id,),
            ).fetchone()
        return ConversationState.model_validate(row[0]) if row else None

    def save(self, state: ConversationState) -> None:
        from psycopg.types.json import Jsonb

        expires = datetime.now(UTC) + timedelta(seconds=self._ttl)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (session_id, user_ref, state, expires_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (session_id) DO UPDATE
                SET state = EXCLUDED.state, user_ref = EXCLUDED.user_ref,
                    updated_at = now(), expires_at = EXCLUDED.expires_at
                """,
                (state.session_id, state.user_ref, Jsonb(state.model_dump(mode="json")), expires),
            )

    def delete(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_sessions WHERE session_id = %s", (session_id,))
