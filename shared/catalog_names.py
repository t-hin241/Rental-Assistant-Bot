"""Short names customers type instead of the long catalog names.

The demo catalog names are long ("Bodysuit cosplay 2B (Nikke x NieR:Automata) kèm
găng tay và bịt mắt"); customers write "2B" or "NieR:Automata". Used by the NLU
data generator (Stage 3) and by the offering gazetteer of the rule-based NLU.
"""

from __future__ import annotations

import re

_PARENS = re.compile(r"\(([^)]+)\)")
_CUT = re.compile(r"\s+(kèm|–|-|bản|phong cách|cho người lớn)\s+.*$")
_GENERIC_HEAD = re.compile(r"^(trang phục|bộ|đồ)?\s*(cosplay)?\s*", re.IGNORECASE)
_INSPIRED = re.compile(r"(?:lấy cảm hứng(?: từ)?|cosplay)\s+([^()–,]+?)(?:\s*\(|\s*–|,|$)")


def short_forms(name: str) -> set[str]:
    """What customers type instead of the long demo names: character, series, head."""
    forms: set[str] = set()
    for series in _PARENS.findall(name):
        series = series.replace("lấy cảm hứng từ", "").strip()
        if 0 < len(series.split()) <= 5:
            forms.add(series)
    for m in _INSPIRED.finditer(name):
        who = m.group(1).strip()
        if 0 < len(who.split()) <= 4:
            forms.add(who)
    head = _CUT.sub("", _PARENS.sub("", name)).strip()
    if 0 < len(head.split()) <= 7:
        forms.add(head)
        # "Trang phục cosplay Gunko nữ" -> "Gunko nữ": templates already say "trang phục".
        bare = _GENERIC_HEAD.sub("", head).strip()
        if bare and bare != head:
            forms.add(bare)
    return {f for f in forms if len(f) >= 2}
