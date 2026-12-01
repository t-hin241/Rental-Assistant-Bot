"""nlu-service: intent + slot extraction (PhoBERT exported to ONNX, Stage 5)."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from shared.scope import Intent, Slot


class SlotValue(BaseModel):
    slot: Slot
    text: str  # surface form as typed, e.g. "thứ 7 tuần sau"
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class NluResult(BaseModel):
    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)
    slots: list[SlotValue] = Field(default_factory=list)


class NluParser(Protocol):
    """`POST /parse`. Implementations: TF-IDF baseline, PhoBERT ONNX."""

    def parse(self, text: str) -> NluResult: ...
