"""size-service: size recommendation from body measurements (decision T3).

Rule-based for now (no training until real fit feedback exists). Recommendations
are limited to ACTIVE variants of the same offering, are not a promise of
availability, and always say which chart they used.
"""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, Field, model_validator

from shared.webee.models import OfferingKind


class SizeRequest(BaseModel):
    kind: OfferingKind
    slug: str
    chieu_cao_cm: int | None = Field(default=None, ge=80, le=230)
    can_nang_kg: int | None = Field(default=None, ge=15, le=200)
    vong_nguc: int | None = Field(default=None, ge=40, le=200)
    vong_eo: int | None = Field(default=None, ge=40, le=200)
    vong_mong: int | None = Field(default=None, ge=40, le=200)

    @model_validator(mode="after")
    def _some_measure(self) -> SizeRequest:
        if not any(
            (self.chieu_cao_cm, self.can_nang_kg, self.vong_nguc, self.vong_eo, self.vong_mong)
        ):
            raise ValueError("at least one body measurement is needed")
        return self


ChartSource = Literal["store", "supplier", "generic"]


class SizePick(BaseModel):
    """One size for an item, or for one bundle component (`component_key`)."""

    component_key: str | None = None
    size: str | None
    confidence: float = Field(ge=0.0, le=1.0)
    alternative: str | None = None
    variant_ids: list[str] = Field(default_factory=list)
    reason: Literal["NOT_OFFERED", "FREESIZE", "NO_CHART"] | None = None
    nearest: str | None = None


class SizeRecommendation(BaseModel):
    picks: list[SizePick]
    source: ChartSource | None = None  # which chart the numbers came from
    chart_is_assumption: bool = True


class SizeRecommender(Protocol):
    """`POST /recommend`."""

    def recommend(self, request: SizeRequest) -> SizeRecommendation: ...
