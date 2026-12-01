"""Mask personal data a customer may type into the chat.

The chatbot never asks for phone, address, password or card details, but a
customer may still type them. Mask before logging and before sending text to
the LLM (answer guardrails).
"""

from __future__ import annotations

import re

PHONE_MASK = "[SĐT]"
EMAIL_MASK = "[EMAIL]"
CARD_MASK = "[THẺ]"

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# 13-19 digits, optionally grouped by spaces or dashes, checked with Luhn below.
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
# Vietnamese mobile/landline: 0xxxxxxxxx or +84/84 then 9 digits, separators allowed.
_PHONE = re.compile(r"(?<![\d\w])(?:\+?84|0)(?:[ .-]?\d){9}(?![\d])")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _mask_card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    return CARD_MASK if 13 <= len(digits) <= 19 and _luhn_ok(digits) else match.group(0)


def redact_pii(text: str) -> str:
    text = _EMAIL.sub(EMAIL_MASK, text)
    text = _CARD.sub(_mask_card, text)
    return _PHONE.sub(PHONE_MASK, text)
