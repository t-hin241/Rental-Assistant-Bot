"""Display helpers for website `Money` values.

Amounts stay `int` VND everywhere; formatting happens only at display time
(money rule). No float ever touches an amount.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from shared.webee.models import Money


def format_vnd(amount: int) -> str:
    """`450000` -> `"450.000đ"`, `-1500` -> `"-1.500đ"`."""
    if isinstance(amount, bool) or not isinstance(amount, int):
        raise TypeError(f"VND amount must be int, got {type(amount).__name__}")
    sign = "-" if amount < 0 else ""
    digits = f"{abs(amount):,}".replace(",", ".")
    return f"{sign}{digits}đ"


def format_money(money: Money) -> str:
    return format_vnd(money.amount)
