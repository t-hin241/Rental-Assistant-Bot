"""Tools, booking steps and session storage interfaces used by the orchestrator."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, Field


class ToolName(StrEnum):
    """Tools of Stage 7. Website tools map to public endpoints only."""

    SEARCH_OFFERINGS = "search_offerings"  # GET /catalog/offerings
    GET_OFFERING = "get_offering"  # GET /catalog/offerings/{kind}/{slug}
    LIST_PACKAGES = "list_packages"  # GET /catalog/packages
    GET_STORE_CALENDAR = "get_store_calendar"  # GET /store/calendar
    GET_FULFILLMENT_OPTIONS = "get_fulfillment_options"  # GET /store/fulfillment-options
    CHECK_AVAILABILITY = "check_availability"  # POST /availability
    GET_QUOTE = "get_quote"  # POST /quotes
    GET_PUBLIC_POLICY = "get_public_policy"  # GET /policies/public
    SEARCH_POLICY = "search_policy"  # retrieval-service
    RECOMMEND_SIZE = "recommend_size"  # size-service
    PREPARE_BOOKING = "prepare_booking"  # no website call: builds booking_prefill


class BookingStep(StrEnum):
    """Booking state machine, in the order `BookingInput` needs data (Stage 8)."""

    COLLECT_ITEM = "COLLECT_ITEM"
    COLLECT_VARIANT = "COLLECT_VARIANT"
    COLLECT_PACKAGE = "COLLECT_PACKAGE"
    COLLECT_DATE_SLOT = "COLLECT_DATE_SLOT"
    COLLECT_FULFILLMENT = "COLLECT_FULFILLMENT"
    CHECK_AVAILABILITY = "CHECK_AVAILABILITY"
    QUOTE = "QUOTE"
    CONFIRM = "CONFIRM"
    HANDOFF = "HANDOFF"


class ConversationState(BaseModel):
    session_id: str
    user_ref: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)  # PII already masked
    slots: dict[str, Any] = Field(default_factory=dict)
    booking_draft: dict[str, Any] | None = None  # partial BookingInput
    booking_step: BookingStep | None = None
    pending: str | None = None  # slot the bot asked for last turn
    turn_index: int = 0
    last_quote_policy_version: str | None = None
    updated_at: datetime | None = None


class SessionStore(Protocol):
    """Redis (local) or Postgres `chat_sessions` (deploy), TTL 24h."""

    def load(self, session_id: str) -> ConversationState | None: ...

    def save(self, state: ConversationState) -> None: ...

    def delete(self, session_id: str) -> None: ...
