"""NLU samples: text, char-level slot spans and token-level BIO tags.

Two ways to build a sample:
- from pieces (literal text and slot values), used by the template generator,
  so slot positions are known exactly and BIO labels come for free;
- from markup `"mình cao [1m6](chieu_cao_cm) nặng [48kg](can_nang_kg)"`, used for
  the hand-written test set.

Tokens are syllables and punctuation (`\\w+|[^\\w\\s]`). PhoBERT word
segmentation and sub-word alignment happen in Stage 5, from these spans.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from shared.scope import Intent, Slot

TOKEN = re.compile(r"\w+|[^\w\s]")
MARKUP = re.compile(r"\[([^\]]+)\]\(([a-z_]+)\)")


@dataclass(frozen=True)
class SlotSpan:
    slot: Slot
    start: int
    end: int
    text: str


@dataclass
class Sample:
    text: str
    intent: Intent
    spans: list[SlotSpan] = field(default_factory=list)
    source: str = "template"
    template_id: str = ""
    meta: dict = field(default_factory=dict)

    def tokens_and_tags(self) -> tuple[list[str], list[str]]:
        tokens, tags = [], []
        started: set[int] = set()
        for m in TOKEN.finditer(self.text):
            tokens.append(m.group(0))
            tag = "O"
            for i, span in enumerate(self.spans):
                if span.start <= m.start() < span.end:
                    tag = ("I-" if i in started else "B-") + span.slot.value
                    started.add(i)
                    break
            tags.append(tag)
        return tokens, tags

    def to_json(self) -> dict:
        tokens, tags = self.tokens_and_tags()
        return {
            "text": self.text,
            "intent": self.intent.value,
            "tokens": tokens,
            "tags": tags,
            "slots": [
                {"slot": s.slot.value, "text": s.text, "start": s.start, "end": s.end}
                for s in self.spans
            ],
            "source": self.source,
            "template_id": self.template_id,
            **({"meta": self.meta} if self.meta else {}),
        }

    @classmethod
    def from_json(cls, data: dict) -> Sample:
        spans = [SlotSpan(Slot(s["slot"]), s["start"], s["end"], s["text"]) for s in data["slots"]]
        return cls(
            text=data["text"],
            intent=Intent(data["intent"]),
            spans=spans,
            source=data.get("source", ""),
            template_id=data.get("template_id", ""),
            meta=data.get("meta", {}),
        )


class SampleBuilder:
    """Concatenate literal pieces and slot values, keeping exact char spans."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._spans: list[SlotSpan] = []
        self._len = 0

    def text(self, piece: str) -> SampleBuilder:
        self._parts.append(piece)
        self._len += len(piece)
        return self

    def slot(self, slot: Slot, value: str) -> SampleBuilder:
        value = value.strip()
        if value:
            self._spans.append(SlotSpan(slot, self._len, self._len + len(value), value))
            self.text(value)
        return self

    def build(self, intent: Intent, **kwargs) -> Sample:
        raw = "".join(self._parts)
        # Collapse spaces while shifting spans accordingly.
        text, mapping = _collapse_spaces(raw)
        spans = [
            SlotSpan(s.slot, a, b, text[a:b])
            for s in self._spans
            for a, b in [(mapping[s.start], mapping[s.end])]
        ]
        return Sample(text=text, intent=intent, spans=spans, **kwargs)


def _collapse_spaces(raw: str) -> tuple[str, list[int]]:
    """Strip and collapse runs of spaces; mapping[i] = new index of raw index i."""
    out: list[str] = []
    mapping: list[int] = []
    prev_space = True  # drops leading spaces
    for ch in raw:
        mapping.append(len(out))
        if ch.isspace():
            if prev_space:
                continue
            out.append(" ")
            prev_space = True
        else:
            out.append(ch)
            prev_space = False
    mapping.append(len(out))
    text = "".join(out)
    if text.endswith(" "):
        text = text[:-1]
        mapping = [min(m, len(text)) for m in mapping]
    return text, mapping


def parse_markup(markup: str, intent: Intent, **kwargs) -> Sample:
    """`"cao [1m6](chieu_cao_cm) thì size gì"` -> Sample with one chieu_cao_cm span."""
    builder = SampleBuilder()
    pos = 0
    for m in MARKUP.finditer(markup):
        builder.text(markup[pos : m.start()])
        builder.slot(Slot(m.group(2)), m.group(1))
        pos = m.end()
    builder.text(markup[pos:])
    return builder.build(intent, **kwargs)
