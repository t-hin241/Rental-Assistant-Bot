"""Public contract of `POST /v1/chat` (Stage 10, step 2).

This is what the Go backend calls. Money, dates and errors follow the website
conventions so Go and the frontend never convert. `api/openapi.yaml` is
generated from these models (Stage 10).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from shared.webee.models import BookingInput, Money, OfferingKind, Quote

MAX_MESSAGE_CHARS = 1000


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatUser(StrictModel):
    """`ref` is a pseudonym made by Go (HMAC of the user id), never a real id."""

    ref: str | None = Field(default=None, max_length=128)
    authenticated: bool = False


class OfferingRef(StrictModel):
    kind: OfferingKind
    slug: str = Field(max_length=200)


class ChatContext(StrictModel):
    offering: OfferingRef | None = None


class BookingResultEvent(StrictModel):
    """Sent by the frontend after it called `POST /bookings` itself."""

    type: Literal["booking_result"]
    code: str | None = Field(default=None, max_length=32)
    error: str | None = Field(default=None, max_length=100)


class ChatRequest(StrictModel):
    session_id: str = Field(min_length=8, max_length=64)
    message: str = Field(default="", max_length=MAX_MESSAGE_CHARS)
    user: ChatUser = Field(default_factory=ChatUser)
    context: ChatContext | None = None
    event: BookingResultEvent | None = None
    locale: Literal["vi-VN"] = "vi-VN"


class OfferingCardOut(StrictModel):
    type: Literal["offering"] = "offering"
    kind: OfferingKind
    slug: str
    selections: dict[str, str] | None = None
    variant_id: str | None = None
    rent_total: Money | None = None
    security_total: Money | None = None
    reservation_deposit: Money | None = None


class SuggestedAction(StrictModel):
    type: Literal["quick_reply", "open_url"]
    label: str
    value: str | None = None


class BookingPrefill(StrictModel):
    """The frontend uses `input` to call `POST /bookings` with the customer's
    session. Amounts in `quote` are for display; the website recomputes them."""

    input: BookingInput
    quote: Quote


class SourceRef(StrictModel):
    doc: str
    section: str
    policy_version: str


class ChatResponse(StrictModel):
    session_id: str
    reply: str  # plain text; the frontend never renders HTML from the chatbot
    intent: str | None = None
    cards: list[OfferingCardOut] = Field(default_factory=list)
    suggested_actions: list[SuggestedAction] = Field(default_factory=list)
    booking_prefill: BookingPrefill | None = None
    sources: list[SourceRef] = Field(default_factory=list)
    policy_version: str | None = None
    model_version: str
