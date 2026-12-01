"""Per-turn anonymised log rows (`chat_logs`, Stage 8 step 5).

Decision T6 (2026-11-30): only PII-masked text, only the pseudonymous
`user.ref`, rows deleted after 12 months (`purge_chat_logs`, run daily).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

RETENTION_MONTHS = 12  # T6


@dataclass
class ChatLogRow:
    request_id: str
    session_id: str
    user_ref: str | None
    turn_index: int
    message_redacted: str
    reply_redacted: str
    intent: str | None
    intent_confidence: float | None
    slots: dict[str, Any]
    tools: list[str]
    website_error_code: str | None
    used_llm: bool
    llm_rounds: int
    fallback: bool
    guardrail_blocked: bool
    booking_step: str | None
    booking_prefill: bool
    latency_ms: int
    llm_latency_ms: int | None
    policy_version: str | None
    model_version: str
    feedback: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ChatLogSink(Protocol):
    def write(self, row: ChatLogRow) -> None: ...


class MemoryChatLogSink:
    def __init__(self) -> None:
        self.rows: list[ChatLogRow] = []

    def write(self, row: ChatLogRow) -> None:
        self.rows.append(row)


_COLUMNS = [
    "request_id",
    "session_id",
    "user_ref",
    "turn_index",
    "message_redacted",
    "reply_redacted",
    "intent",
    "intent_confidence",
    "slots",
    "tools",
    "website_error_code",
    "used_llm",
    "llm_rounds",
    "fallback",
    "guardrail_blocked",
    "booking_step",
    "booking_prefill",
    "latency_ms",
    "llm_latency_ms",
    "policy_version",
    "model_version",
    "feedback",
]


class PostgresChatLogSink:
    def __init__(self, conninfo: str) -> None:
        import psycopg

        self._connect = lambda: psycopg.connect(conninfo, connect_timeout=3)

    def write(self, row: ChatLogRow) -> None:
        from psycopg.types.json import Jsonb

        data = asdict(row)
        data["slots"] = Jsonb(data["slots"])
        cols = ", ".join(_COLUMNS)
        marks = ", ".join(["%s"] * len(_COLUMNS))
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO chat_logs ({cols}) VALUES ({marks}) "  # noqa: S608 - fixed column list
                "ON CONFLICT (session_id, turn_index) DO NOTHING",
                [data[c] for c in _COLUMNS],
            )


def purge_chat_logs(conninfo: str, months: int = RETENTION_MONTHS) -> int:
    """Delete rows older than the retention period (T6). Returns rows deleted."""
    import psycopg

    with psycopg.connect(conninfo, connect_timeout=3) as conn:
        cur = conn.execute(
            "DELETE FROM chat_logs WHERE created_at < now() - make_interval(months => %s)",
            (months,),
        )
        deleted = cur.rowcount
        conn.execute("DELETE FROM chat_sessions WHERE expires_at < now()")
    return deleted


if __name__ == "__main__":
    from shared.config import get_settings

    n = purge_chat_logs(get_settings().database_url.get_secret_value())
    print(f"purged {n} chat_logs rows older than {RETENTION_MONTHS} months")
