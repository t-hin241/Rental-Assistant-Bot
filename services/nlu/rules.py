"""Rule-based NLU: the MVP parser until the PhoBERT model of Stage 5 exists.

- Intent: weighted keyword patterns on accent-folded text.
- Slots: `postprocess` regexes plus an offering gazetteer built from the
  catalog (names and the short forms customers type).
Same `NluParser` interface as the future ONNX model, so the orchestrator does
not change when the model replaces it.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from services.nlu import NluResult, SlotValue
from services.nlu import postprocess as pp
from shared.catalog_names import short_forms
from shared.scope import Intent, Slot
from shared.text import fold_vietnamese, nfc

# (pattern on folded text, weight). Order of the dict breaks ties.
INTENT_RULES: dict[Intent, list[tuple[str, float]]] = {
    Intent.NGOAI_PHAM_VI: [
        (r"\bprompt\b|system prompt|ignore (all |previous )?instructions", 5),
        (r"doanh thu|loi nhuan|nhan vien (kho|nao)|so dien thoai (cua )?(chu|nhan vien)", 4),
        (r"thoi tiet|gia vang|ty gia|world cup|nau an|nau pho|code python|ke chuyen|bai van", 4),
        (r"nguoi yeu|tuyen (nhan vien|dung)|ban la ai|ai gi", 3),
    ],
    Intent.HUY_DOI_BOOKING: [
        (r"\bhuy\b|\bhuy (don|dat)", 3),
        (r"doi (ngay|lich|size|sz|goi|sang|mau)|dời|doi sang|\bdoi\b.*\b(ngay|size)", 3),
        (r"gia han|thue them (ngay|\d)|tra som|dat nham|khong (den|toi) (lay|nhan)|\bdoi lai\b", 3),
        (r"khong den nhan", 3),
    ],
    Intent.HOI_PHI_PHAT_SINH: [
        (r"tra (tre|muon|cham)|tre han|\bphat\b|\bbi phat", 3),
        (
            r"lam (ban|do|dơ|rach|hong|hu|mat|dinh)|bi (rach|hong|ban|hu|dinh)|\brach\b|hu hong|"
            r"dinh (son|mau)|mat (do|phu kien|toc gia|gang tay)|\bden (bu|bao nhieu|sao)\b|boi thuong",
            2.5,
        ),
        (r"phi (ve sinh|giat|phat sinh|tre)|phu phi|tra thieu", 3),
    ],
    Intent.HOI_TIEN_COC: [
        (r"\bcoc\b|dat coc|tien coc|bao dam|giu lich|giu cho|cccd", 3),
        (r"tra truoc|khoan nao|tien gi", 1),
    ],
    Intent.HOI_GIAO_NHAN: [
        (r"\bgiao\b|\bship\b|shipper|tan noi|tan nha|\bcod\b|ngoai thanh|hoa toc", 3),
        (r"\bphuong\b|\bp\.\d|khu vuc", 1.5),
    ],
    Intent.HUONG_DAN_BOOKING: [
        (
            r"(dat|thue) (thue |do )?(nhu the nao|the nao|sao|ra sao)|cach dat|huong dan|cac buoc|quy trinh",
            3,
        ),
        (r"thanh toan|chuyen khoan|momo|online|dang nhap|tai khoan|mang (theo )?gi", 2.5),
        (
            r"(nhap|dung) ma.*(o dau|sao|the nao|cho nao)|ma .* o dau|may ma|ma giam gia .*(sao|dau)",
            2.5,
        ),
        (r"toi da may don|dat ho", 2),
    ],
    Intent.TAO_BOOKING: [
        (
            r"\bchot\b|len don|\bbook\b|tao don|dat luon|dat di|dat cho minh|dat giup|giu cho minh",
            3,
        ),
        (r"\b(minh|em|toi) (muon )?(dat|thue)\b|lay bo nay|thue ngay|muon dat|\bdat\b", 1.5),
        # An order stated up front: "đặt X size M ...", "mình muốn đặt ...".
        # Not a question about how to book ("đặt thuê như thế nào").
        (
            r"^((shop|ban) oi )?((minh|em|toi|cho minh) )?(muon )?(dat|book|chot|len don)\b"
            r"(?!.*\b(nhu the nao|the nao|ra sao|o dau|cach nao|sao)\b)",
            3,
        ),
    ],
    Intent.TU_VAN_SIZE: [
        (r"size (gi|nao)|sz (gi|nao)|mac size|lay size nao|tu van size|chon size", 3),
        (r"\bcao\b|\bnang\b|\bvong\b|\bnguc\b|\beo\b|\bmong\b|\bkg\b|\bky\b|\d+m\d|\bcm\b", 1.5),
        (r"vua (khong|ko|k)\b|chat (khong|ko|k)\b|rong hay om|ngan khong", 2),
    ],
    Intent.KIEM_TRA_CON_HANG: [
        (
            r"con (hang|trong|size|sz|mau|bo|khong|ko|k|may)\b|het (chua|hang|roi)|co san|\bcheck\b|kiem tra",
            3,
        ),
        (r"co ai thue|lich .* con|du (khong|ko)", 2),
        (r"\bcon\b.*\b(khong|chua)\b", 2),
        (r"\b(lay|nhan|thue|dat)\b.*\bduoc khong\b", 1),
    ],
    Intent.HOI_GIA_THUE: [
        (
            r"\bgia\b|bao nhieu tien|het bao nhieu|\bbn\b|bao gia|tien thue|tinh tien|\bre\b|tong tien|ton bao nhieu|nhieu tien",
            3,
        ),
        (r"bao nhieu|\bnhieu\b", 1),
    ],
    Intent.HOI_THANH_PHAN_BO: [
        (r"\bgom\b|co nhung gi|nhung (mon|phan) nao|may mon|thanh phan|trong (bo|set)", 3),
        (r"\bkem\b|phu kien|thue (le|rieng)|chi thue|toc gia|day du|size (ao|quan) khac", 2),
    ],
    Intent.HOI_LICH_NHAN_TRA: [
        (r"may gio|mo cua|khung gio|gio (nhan|tra)|tra (luc|khi) nao|han tra|dat truoc", 3),
        (
            r"\bnghi\b|ngay le|\btet\b|goi thue|\bgoi\b|tinh (the nao|tu luc nao)|buoi toi|thu 2 .* mo",
            1.5,
        ),
        (r"thue \d+ (ngay|hom) (co )?(duoc|dc)", 2),
        (
            r"buoi toi|nhan do (luc|vao|buoi)|\bshop co (lam|mo)\b|hom nay (nhan|tra)|thoi gian thue",
            2,
        ),
    ],
    Intent.TIM_MAU: [
        (
            r"\btim\b|cho (minh )?xem|goi y|co (do|bo|mau|trang phuc|vay|dam|ao)|\bmau\b|list|nhung mau|hoa trang",
            2,
        ),
        (r"co .* (khong|ko|k|hong)\b", 1),
        (
            r"cho thue|co ban|\bcan (bo|do|trang phuc|mau|vay|dam)|\blink\b|(bo|mau) .* (co gi|nao dep)",
            2,
        ),
    ],
    Intent.CHAO_HOI: [
        (r"^(xin )?chao|^(hello|hi|alo)\b|shop oi$|co ai (truc|o day|khong)", 2.5),
        (r"cam on|cám ơn|\bthanks?\b|\btks\b|tam biet|\bbye\b|hen gap lai", 3),
    ],
}
_COMPILED = {i: [(re.compile(p), w) for p, w in rules] for i, rules in INTENT_RULES.items()}


@dataclass(frozen=True)
class OfferingRef:
    kind: str
    slug: str
    id: str
    name: str


class OfferingGazetteer:
    """Folded names and short forms -> offerings. Longest phrase wins."""

    def __init__(self, offerings: list[OfferingRef]) -> None:
        self._entries: dict[str, set[OfferingRef]] = defaultdict(set)
        for o in offerings:
            forms = short_forms(o.name) | {o.name}
            # Customers drop the end of long names: "áo choàng phù thủy" for
            # "Áo choàng phù thủy đen". Prefixes of 3+ words; shared ones -> ask which.
            for form in list(forms):
                words = form.split()
                forms |= {" ".join(words[:k]) for k in range(3, len(words))}
            for form in forms:
                key = fold_vietnamese(form).strip(" -–,")
                if len(key) >= 2:
                    self._entries[key].add(o)
        self._keys = sorted(self._entries, key=len, reverse=True)

    def __len__(self) -> int:
        return len(self._entries)

    def find(self, text: str) -> tuple[SlotValue | None, list[OfferingRef]]:
        folded = fold_vietnamese(nfc(text))
        for key in self._keys:
            m = re.search(rf"(?<![\w]){re.escape(key)}(?![\w])", folded)
            if m:
                span = SlotValue(
                    slot=Slot.TEN_MAU, text=text[m.start() : m.end()], start=m.start(), end=m.end()
                )
                return span, sorted(self._entries[key], key=lambda o: o.name)
        return None, []


_TEEN_BACK = {
    "ko": "khong",
    "k": "khong",
    "hong": "khong",
    "khum": "khong",
    "hok": "khong",
    "kh": "khong",
    "dc": "duoc",
    "dk": "duoc",
    "sz": "size",
    "sai": "size",
    "v": "vay",
    "z": "vay",
    "zay": "vay",
    "mk": "minh",
    "mik": "minh",
    "mh": "minh",
    "j": "gi",
    "vs": "voi",
    "r": "roi",
    "rui": "roi",
    "trc": "truoc",
    "bit": "biet",
    "mun": "muon",
    "sop": "shop",
    "shopp": "shop",
    "s": "shop",
    "tks": "thanks",
    "nhiu": "nhieu",
    "dum": "giup",
    "gium": "giup",
    "xien": "tien",
    "nha": "nhe",
    "nhe": "nhe",
    "ad": "shop",
    "e": "em",
}
_WORD = re.compile(r"\w+")
_DATE_HINT = re.compile(
    r"\d{1,2}\s*[/.-]\s*\d{1,2}|\bthu (\d|hai|ba|tu|nam|sau|bay)\b|chu nhat|ngay mai|\bmai\b"
    r"|tuan (nay|sau)"
)


def canonical(text: str) -> str:
    """Folded text with common chat shorthand expanded ("ko" -> "khong", "dc" -> "duoc")."""
    folded = fold_vietnamese(nfc(text))
    return _WORD.sub(lambda m: _TEEN_BACK.get(m.group(0), m.group(0)), folded)


def classify(text: str) -> tuple[Intent, float]:
    folded = canonical(text)
    scores: dict[Intent, float] = {}
    for intent, rules in _COMPILED.items():
        score = sum(w for rx, w in rules if rx.search(folded))
        if score:
            scores[intent] = score
    if Intent.CHAO_HOI in scores and len(folded.split()) > 6:
        scores[Intent.CHAO_HOI] /= 2  # a greeting word inside a real question
    if _DATE_HINT.search(folded):
        for intent, bonus in ((Intent.KIEM_TRA_CON_HANG, 1.0), (Intent.HOI_LICH_NHAN_TRA, 0.5)):
            if intent in scores:
                scores[intent] += bonus
    if not scores:
        return Intent.NGOAI_PHAM_VI, 0.0
    order = list(_COMPILED)
    best = max(scores, key=lambda i: (scores[i], -order.index(i)))
    return best, round(scores[best] / sum(scores.values()), 3)


class RuleBasedParser:
    """`NluParser` without a model. Needs `today` for date slots."""

    def __init__(self, gazetteer: OfferingGazetteer | None = None) -> None:
        self.gazetteer = gazetteer

    def parse(self, text: str, *, today: date | None = None) -> NluResult:
        text = nfc(text)
        intent, confidence = classify(text)
        slots: list[SlotValue] = []
        if self.gazetteer is not None:
            span, _ = self.gazetteer.find(text)
            if span is not None:
                slots.append(span)
        if today is not None:
            dates = pp.find_dates(text, today)
            for slot, d in zip((Slot.NGAY_NHAN, Slot.NGAY_TRA), dates, strict=False):
                slots.append(
                    SlotValue(slot=slot, text=text[d.start : d.end], start=d.start, end=d.end)
                )
        # Offering mention without other cues: the customer is looking for it.
        if confidence == 0.0 and any(s.slot is Slot.TEN_MAU for s in slots):
            intent, confidence = Intent.TIM_MAU, 0.5
        return NluResult(intent=intent, confidence=confidence, slots=slots)
