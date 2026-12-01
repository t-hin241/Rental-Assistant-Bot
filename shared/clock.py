"""Injectable clock and business-time helpers.

Business dates are `YYYY-MM-DD` in `Asia/Ho_Chi_Minh`, never the server's local
time. Code that needs "now" takes a `Clock` so tests can pin it.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

BUSINESS_TZ = ZoneInfo("Asia/Ho_Chi_Minh")

Clock = Callable[[], datetime]


def system_clock() -> datetime:
    return datetime.now(UTC)


def fixed_clock(at: datetime) -> Clock:
    if at.tzinfo is None:
        raise ValueError("fixed_clock needs an aware datetime")
    return lambda: at


def business_today(clock: Clock = system_clock) -> date:
    return clock().astimezone(BUSINESS_TZ).date()
