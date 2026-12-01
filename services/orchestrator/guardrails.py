"""Answer guardrails (Stage 8, step 4).

`check_numbers` finds every amount, percent, date, time and bare number in a
draft reply and verifies it appears in the tool results of the turn (or in
what the customer typed). Anything else is a made-up number: the caller
regenerates or falls back to a template. Target rate of invented numbers: 0%.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from shared.clock import BUSINESS_TZ

_MONEY = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{3})+|\d+)\s*(?:đ|đồng|VND|vnđ)", re.IGNORECASE)
_PERCENT = re.compile(r"(?<![\d.])(\d{1,3})\s*%")
_TIME = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_DATE = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(\d{4}))?(?![\d/])")
_INT = re.compile(r"(?<![\w.,:/])(\d+)(?![\w.,:/%])")
_ISO_DT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
_ISO_D = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DIGITS = re.compile(r"\d+")


@dataclass
class AllowedFacts:
    ints: set[int] = field(default_factory=set)
    dates: set[tuple[int, int, int]] = field(default_factory=set)
    times: set[tuple[int, int]] = field(default_factory=set)

    def add_value(self, value: Any) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, int):
            self.ints.add(value)
        elif isinstance(value, float):
            self.ints.add(int(value))
        elif isinstance(value, str):
            self.add_text(value)
        elif isinstance(value, dict):
            for v in value.values():
                self.add_value(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                self.add_value(v)

    def add_text(self, text: str) -> None:
        if _ISO_DT.match(text):
            try:
                t = datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(BUSINESS_TZ)
            except ValueError:
                t = None
            if t is not None:
                self.dates.add((t.day, t.month, t.year))
                self.times.add((t.hour, t.minute))
                self.ints.update({t.day, t.month, t.year, t.hour, t.minute})
                return
        m = _ISO_D.match(text)
        if m:
            y, mo, d = map(int, m.groups())
            self.dates.add((d, mo, y))
            self.ints.update({d, mo, y})
            return
        for h, mi in _TIME.findall(text):
            self.times.add((int(h), int(mi)))
        for d, mo, y in _DATE.findall(text):
            self.dates.add((int(d), int(mo), int(y) if y else 0))
        for money in _MONEY.findall(text):
            self.ints.add(int(money.replace(".", "")))
        self.ints.update(int(x) for x in _DIGITS.findall(text))


@dataclass
class NumberCheck:
    ok: bool
    unknown: list[str]


def check_numbers(reply: str, tool_results: list[Any], user_text: str = "") -> NumberCheck:
    facts = AllowedFacts()
    for result in tool_results:
        facts.add_value(result)
    facts.add_text(user_text)
    unknown: list[str] = []
    rest = reply

    def consume(rx: re.Pattern[str], ok) -> None:
        nonlocal rest
        for m in list(rx.finditer(rest)):
            if not ok(m):
                unknown.append(m.group(0))
        rest = rx.sub(" ", rest)

    consume(_MONEY, lambda m: int(m.group(1).replace(".", "")) in facts.ints)
    consume(_PERCENT, lambda m: int(m.group(1)) in facts.ints)
    consume(_TIME, lambda m: (int(m.group(1)), int(m.group(2))) in facts.times)

    def date_ok(m: re.Match[str]) -> bool:
        d, mo = int(m.group(1)), int(m.group(2))
        y = int(m.group(3)) if m.group(3) else None
        return any(
            fd == d and fm == mo and (y is None or fy in (y, 0)) for fd, fm, fy in facts.dates
        )

    consume(_DATE, date_ok)
    consume(_INT, lambda m: int(m.group(1)) in facts.ints)
    return NumberCheck(ok=not unknown, unknown=unknown)
