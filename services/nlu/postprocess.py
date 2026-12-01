"""Slot post-processing (Stage 5, step 5): text -> website values.

Pure functions, no model: used by the rule-based NLU now and after PhoBERT
later. Dates are business dates in Asia/Ho_Chi_Minh relative to an injected
`today` (never the server clock). A day/month without a year means the nearest
such date that is not in the past.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from shared.text import fold_vietnamese, nfc

_NUM = {
    "mot": 1,
    "hai": 2,
    "ba": 3,
    "bon": 4,
    "tu": 4,
    "nam": 5,
    "sau": 6,
    "bay": 7,
    "tam": 8,
    "chin": 9,
    "muoi": 10,
}
_WEEKDAY = {  # Monday = 0
    "thu 2": 0,
    "thu hai": 0,
    "t2": 0,
    "thu 3": 1,
    "thu ba": 1,
    "t3": 1,
    "thu 4": 2,
    "thu tu": 2,
    "t4": 2,
    "thu 5": 3,
    "thu nam": 3,
    "t5": 3,
    "thu 6": 4,
    "thu sau": 4,
    "t6": 4,
    "thu 7": 5,
    "thu bay": 5,
    "t7": 5,
    "chu nhat": 6,
    "cn": 6,
}
# Bare "mot" is not here: folded, "mốt" (day after tomorrow) and "một" (one) collide.
# "mốt" typed with its tone mark is handled on the original text in find_dates.
_RELATIVE = {"hom nay": 0, "ngay mai": 1, "mai": 1, "ngay mot": 2, "ngay kia": 2}
_MOT_RE = re.compile(r"(?<!\w)mốt(?!\w)", re.IGNORECASE)

_WD = "|".join(sorted(map(re.escape, _WEEKDAY), key=len, reverse=True))
_DATE_RE = re.compile(
    r"(?<![\w/.-])(?:"
    r"(?P<d1>\d{1,2})\s*[/.-]\s*(?P<m1>\d{1,2})(?:\s*[/.-]\s*(?P<y1>\d{4}))?"
    r"|(?:ngay\s+)?(?P<d2>\d{1,2})\s+thang\s+(?P<m2>\d{1,2})(?:\s+nam\s+(?P<y2>\d{4}))?"
    r"|ngay\s+(?P<d3>\d{1,2})(?!\s*(?:ngay|hom|thang|\d))"
    r"|mung\s+(?P<d4>\d{1,2})"
    rf"|(?P<wd>{_WD})(?:\s+(?P<wk>tuan sau|tuan toi|tuan nay|nay|toi))?"
    r"|cuoi tuan(?:\s+(?P<cw>nay|sau|toi))?"
    r"|(?P<rel>hom nay|ngay mai|ngay mot|ngay kia|mai)"
    r")(?![\w/])"
)


@dataclass(frozen=True)
class DateMatch:
    value: date
    start: int
    end: int
    text: str


def _next_on_or_after(today: date, day: int, month: int) -> date | None:
    for year in (today.year, today.year + 1):
        try:
            candidate = date(year, month, day)
        except ValueError:
            continue
        if candidate >= today:
            return candidate
    return None


def _from_match(m: re.Match[str], today: date) -> date | None:
    g = m.groupdict()
    if g["d1"] or g["d2"]:
        d, mo = int(g["d1"] or g["d2"]), int(g["m1"] or g["m2"])
        year = g["y1"] or g["y2"]
        if year:
            try:
                return date(int(year), mo, d)
            except ValueError:
                return None
        return _next_on_or_after(today, d, mo)
    if g["d3"] or g["d4"]:
        d = int(g["d3"] or g["d4"])
        month, year = today.month, today.year
        for _ in range(2):
            try:
                candidate = date(year, month, d)
            except ValueError:
                candidate = None
            if candidate and candidate >= today:
                return candidate
            month, year = (1, year + 1) if month == 12 else (month + 1, year)
        return None
    if g["wd"]:
        target = _WEEKDAY[g["wd"]]
        if g["wk"] in ("tuan sau", "tuan toi", "toi"):
            monday_next = today - timedelta(days=today.weekday()) + timedelta(weeks=1)
            return monday_next + timedelta(days=target)
        delta = (target - today.weekday()) % 7
        return today + timedelta(days=delta)
    if m.group(0).startswith("cuoi tuan"):
        sat = today + timedelta(days=(5 - today.weekday()) % 7)
        return sat + timedelta(weeks=1) if g["cw"] in ("sau", "toi") else sat
    if g["rel"]:
        return today + timedelta(days=_RELATIVE[g["rel"]])
    return None


def find_dates(text: str, today: date) -> list[DateMatch]:
    """All date expressions in order. Offsets refer to the folded text."""
    folded = fold_vietnamese(nfc(text))
    out = []
    for m in _DATE_RE.finditer(folded):
        value = _from_match(m, today)
        if value is not None:
            out.append(DateMatch(value, m.start(), m.end(), m.group(0)))
    for m in _MOT_RE.finditer(nfc(text)):
        if not any(d.start <= m.start() < d.end for d in out):
            out.append(DateMatch(today + timedelta(days=2), m.start(), m.end(), "mot"))
    return sorted(out, key=lambda d: d.start)


def parse_date(text: str, today: date) -> date | None:
    found = find_dates(text, today)
    return found[0].value if found else None


_DAYS_RE = re.compile(
    # "thứ 7 tuần sau" is a weekday, not "7 weeks": no weekday word right before.
    r"(?<!thu )(?<!\bt)(?<!\w)(?P<n>\d{1,2}|"
    + "|".join(_NUM)
    + r")\s*(?P<u>ngay|hom|tuan)(?!\s*(?:\d|thang))"
)


def parse_days(text: str) -> int | None:
    """`"thuê 3 ngày"` -> 3, `"1 tuần"` -> 7. Ignores dates like `"ngày 20"`."""
    folded = fold_vietnamese(text)
    for m in _DAYS_RE.finditer(folded):
        raw = m.group("n")
        n = int(raw) if raw.isdigit() else _NUM[raw]
        return n * 7 if m.group("u") == "tuan" else n
    return None


_HEIGHT_M_RE = re.compile(r"(?<!\d)1\s*m\s*(\d{1,2})(?!\d)|(?<!\d)1[.,](\d{2})\s*m\b")
_HEIGHT_CM_RE = re.compile(r"(?<!\d)(1[3-9]\d)\s*cm\b|cao\s+(1[3-9]\d)(?!\d)")
_WEIGHT_RE = re.compile(r"(?<!\d)(\d{2,3})\s*(?:kg|ky|ki|can|kilo)\b|nang\s+(\d{2,3})(?!\d)")


def parse_height_cm(text: str) -> int | None:
    """`"1m6"` -> 160, `"1m62"` / `"1,62m"` -> 162, `"162cm"` / `"cao 162"` -> 162."""
    folded = fold_vietnamese(text)
    m = _HEIGHT_M_RE.search(folded)
    if m:
        rest = m.group(1) or m.group(2)
        return 100 + int(rest) * (10 if len(rest) == 1 else 1)
    m = _HEIGHT_CM_RE.search(folded)
    return int(m.group(1) or m.group(2)) if m else None


def parse_weight_kg(text: str) -> int | None:
    m = _WEIGHT_RE.search(fold_vietnamese(text))
    return int(m.group(1) or m.group(2)) if m else None


_BODY_WORDS = {
    "bust": r"(?:vong\s*1|vong\s*nguc|nguc|v1)",
    "waist": r"(?:vong\s*2|vong\s*eo|eo|v2)",
    "hip": r"(?:vong\s*3|vong\s*mong|mong|hong|v3)",
}
_THREE = re.compile(
    r"(?:so do|3 vong|ba vong)?\s*(\d{2,3})\s*[-/ ]\s*(\d{2,3})\s*[-/ ]\s*(\d{2,3})(?!\d)"
)


def parse_body_measures(text: str) -> dict[str, int]:
    """`"vòng ngực 86 eo 64"` -> {bust: 86, waist: 64}; `"số đo 86-64-90"` -> all three.
    Only plausible values (40-200 cm) are kept."""
    folded = fold_vietnamese(text)
    out: dict[str, int] = {}
    for key, word in _BODY_WORDS.items():
        m = re.search(rf"\b{word}\s*(?:la|:)?\s*(\d{{2,3}})\s*(?:cm)?\b", folded)
        if m and 40 <= int(m.group(1)) <= 200:
            out[key] = int(m.group(1))
    if not out:
        m = _THREE.search(folded)
        if m and re.search(r"so do|3 vong|ba vong|vong", folded):
            values = [int(x) for x in m.groups()]
            if all(40 <= v <= 200 for v in values):
                out = dict(zip(("bust", "waist", "hip"), values, strict=True))
    return out


_QTY_RE = re.compile(r"(?P<n>\d{1,2}|" + "|".join(_NUM) + r")\s*(?:bo|cai|set|mon)\b")


def parse_quantity(text: str) -> int | None:
    m = _QTY_RE.search(fold_vietnamese(text))
    if not m:
        return None
    raw = m.group("n")
    return int(raw) if raw.isdigit() else _NUM[raw]


_COUPON_RE = re.compile(
    r"(?i:\bmã|\bma)(?:\s+(?i:giảm giá|giam gia))?\s+([A-Z0-9][A-Z0-9_-]{2,31})(?![\w])"
)


def parse_coupon(text: str) -> str | None:
    """Coupon codes are typed in capitals after "mã": `"mã WEBEE10"` -> `"WEBEE10"`."""
    m = _COUPON_RE.search(text)
    return m.group(1) if m else None


def parse_leg_mode(text: str) -> str | None:
    folded = fold_vietnamese(text)
    if re.search(r"giao tan noi|ship|giao hang|shipper|giao den|giao ve|tan nha", folded):
        return "COURIER"
    if re.search(r"tai quay|tai cua hang|tai shop|qua lay|den lay|den shop|tu lay", folded):
        return "STORE"
    return None


_PERIODS = {"sang": (6, 12), "trua": (11, 14), "chieu": (12, 18), "toi": (17, 23)}
_HOUR_RE = re.compile(r"(?<!\d)(\d{1,2})\s*(?:h|gio)(?:\s*(sang|chieu|toi|trua))?")


def parse_time_of_day(text: str) -> tuple[int, int] | None:
    """A wanted hour range: `"sáng"` -> (6, 12), `"2h chiều"` -> (14, 15)."""
    folded = fold_vietnamese(text)
    m = _HOUR_RE.search(folded)
    if m:
        hour = int(m.group(1))
        if m.group(2) in ("chieu", "toi") and hour < 12:
            hour += 12
        if 0 <= hour <= 23:
            return hour, hour + 1
    for word, period in _PERIODS.items():
        if re.search(rf"\b{word}\b", folded):
            return period
    return None


_LABEL_RE = re.compile(r"(\d{1,2}):(\d{2})\D+(\d{1,2}):(\d{2})")


def pick_slot(slots: list[dict], wanted: tuple[int, int]) -> dict | None:
    """Slot of the day (from get_store_calendar) overlapping the wanted hours."""
    for slot in slots:
        m = _LABEL_RE.search(slot["label"])
        if not m:
            continue
        start, end = int(m.group(1)), int(m.group(3))
        if start < wanted[1] and wanted[0] < end:
            return slot
    return None


def match_package(days: int, packages: list[dict]) -> dict | None:
    """Package whose duration is exactly `days` days (D2: never round)."""
    for p in packages:
        if p["duration_hours"] == days * 24:
            return p
    return None


def find_package_mention(text: str, packages: list[dict]) -> dict | None:
    """`"gói 3 ngày"`, `"gói 3D"` or a package code typed alone."""
    folded = fold_vietnamese(text)
    for p in packages:
        if re.search(rf"\b{re.escape(p['code'].lower())}\b", folded):
            return p
        if re.search(rf"goi\s+{re.escape(fold_vietnamese(p['label']))}", folded):
            return p
    return None


_SIZE_WORD = r"(?:size|sz|sai|co|lay|mac|chot|doi)"


def find_size(text: str, sizes: list[str]) -> str | None:
    """Longest catalog size mentioned as a whole word (`"Nữ M"` before `"M"`).

    Sizes of one or two letters ("s", "m", "xl") only count after a size word
    ("size m", "lấy m") or when the message is just the size.
    """
    folded = fold_vietnamese(text).strip(" .!?")
    for size in sorted(sizes, key=len, reverse=True):
        needle = re.escape(fold_vietnamese(size))
        if len(fold_vietnamese(size)) > 2 or "/" in size:
            if re.search(rf"(?<![\w/]){needle}(?![\w/])", folded):
                return size
        elif folded == fold_vietnamese(size) or re.search(
            rf"{_SIZE_WORD}\s+{needle}(?![\w/])", folded
        ):
            return size
    return None
