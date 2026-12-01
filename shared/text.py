"""Vietnamese text helpers shared by search, NLU post-processing and pipelines."""

from __future__ import annotations

import unicodedata


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def fold_vietnamese(text: str) -> str:
    """Lowercase and strip diacritics: `"Áo Choàng Đỏ"` -> `"ao choang do"`."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d")
