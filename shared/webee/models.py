"""Pydantic mirror of the public part of `web/src/lib/api/types.ts` (Webee Rental).

Only the types the chatbot reads or sends are mirrored. Field names and enum
values match the website exactly. Response models ignore unknown fields so a
new website field does not break the chatbot at runtime; contract tests use
`find_unknown_fields` to notice such changes. Request models forbid unknown
fields, like the website does.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator


class WebeeModel(BaseModel):
    """Response shape: tolerant to new fields, immutable once parsed."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class WebeeInput(BaseModel):
    """Request shape: the website refuses unknown fields, so do we."""

    model_config = ConfigDict(extra="forbid")


# ---- shared ----------------------------------------------------------------


class Money(WebeeModel):
    """Whole VND amount. `amount` is an int; floats are rejected."""

    amount: StrictInt
    currency: Literal["VND"]


class CatalogStatus(StrEnum):
    DRAFT = "DRAFT"
    ACTIVE = "ACTIVE"
    ARCHIVED = "ARCHIVED"


class OfferingKind(StrEnum):
    ITEM = "ITEM"
    BUNDLE = "BUNDLE"


class LegMode(StrEnum):
    STORE = "STORE"
    COURIER = "COURIER"


class ReservationTreatment(StrEnum):
    APPLIED_TO_RENT = "APPLIED_TO_RENT"
    REFUNDED_AFTER_RETURN = "REFUNDED_AFTER_RETURN"


T = TypeVar("T")


class Page(WebeeModel, Generic[T]):
    items: list[T]
    page: int
    page_size: int
    total: int


# ---- catalog ---------------------------------------------------------------


class Image(WebeeModel):
    url: str
    alt: str


class CategoryRef(WebeeModel):
    id: str
    slug: str
    name: str


class Category(CategoryRef):
    image: Image | None
    offering_count: int


class RentalPackage(WebeeModel):
    id: str
    code: str
    label: str
    duration_hours: int
    status: CatalogStatus


class Variant(WebeeModel):
    id: str
    sku: str
    size: str
    color: str
    status: CatalogStatus


class OfferingCard(WebeeModel):
    id: str
    kind: OfferingKind
    slug: str
    name: str
    categories: list[CategoryRef]
    images: list[Image]
    from_price: Money
    from_package_label: str
    sizes: list[str]
    colors: list[str]
    component_count: int


class BundleComponent(WebeeModel):
    key: str
    item_name: str
    quantity: int
    options: list[Variant]


class PackagePrice(WebeeModel):
    package: RentalPackage
    price: Money


class OfferingDetail(OfferingCard):
    description: str
    variants: list[Variant]
    components: list[BundleComponent]
    prices: list[PackagePrice]
    security_deposit: Money

    def active_variants(self) -> list[Variant]:
        return [v for v in self.variants if v.status is CatalogStatus.ACTIVE]


class CatalogFacets(WebeeModel):
    sizes: list[str]
    colors: list[str]


class OfferingPage(Page[OfferingCard]):
    facets: CatalogFacets


# ---- store -----------------------------------------------------------------


class StoreInfo(WebeeModel):
    name: str
    address: str
    phone: str
    email: str
    hours: str
    online_payment_available: bool
    payment_methods: list[str]
    payment_channels: list[str]
    payment_instructions: str


class StoreSlot(WebeeModel):
    id: str
    label: str


class CalendarDay(WebeeModel):
    date: date
    open: bool
    reason: str | None
    slots: list[StoreSlot]


class StoreCalendar(WebeeModel):
    timezone: str
    min_date: date
    max_date: date
    days: list[CalendarDay]


class Ward(WebeeModel):
    code: str
    name: str


class DeliveryZone(WebeeModel):
    id: str
    name: str
    wards: list[Ward]
    outbound_fee: Money
    return_fee: Money
    redelivery_fee: Money


class FulfillmentOptions(WebeeModel):
    outbound: list[LegMode]
    return_: list[LegMode] = Field(alias="return")
    zones: list[DeliveryZone]


# ---- booking input, availability, quote -------------------------------------


class BookingLineInput(WebeeInput):
    kind: OfferingKind
    offering_id: str
    variant_id: str | None = None
    selections: dict[str, str] | None = None
    quantity: int = Field(ge=1)

    @model_validator(mode="after")
    def _one_way_to_pick(self) -> BookingLineInput:
        # An item names its variant; a bundle names one variant per component.
        if self.kind is OfferingKind.ITEM and (not self.variant_id or self.selections):
            raise ValueError("an ITEM line needs variant_id and no selections")
        if self.kind is OfferingKind.BUNDLE and (self.variant_id or not self.selections):
            raise ValueError("a BUNDLE line needs selections and no variant_id")
        return self


class DeliveryAddress(WebeeInput):
    """Only the frontend fills this (T5): the chatbot never collects addresses."""

    recipient_name: str
    phone: str
    line: str
    ward_code: str


class BookingInput(WebeeInput):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    package_id: str
    pickup_date: date
    slot_id: str
    outbound: LegMode = LegMode.STORE
    return_: LegMode = Field(default=LegMode.STORE, alias="return")
    lines: list[BookingLineInput] = Field(min_length=1)
    address: DeliveryAddress | None = None
    coupon_code: str | None = None

    def to_wire(self) -> dict:
        """JSON body for `POST /availability` and `POST /quotes`."""
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)


class Shortage(WebeeModel):
    line_ref: str
    label: str
    requested: int
    available: int


class Availability(WebeeModel):
    available: bool
    shortages: list[Shortage]
    pickup_at: datetime
    due_at: datetime


class QuoteLine(WebeeModel):
    label: str
    quantity: int
    list_rent: Money
    discount: Money
    rent: Money
    security: Money


class Quote(WebeeModel):
    lines: list[QuoteLine]
    pickup_at: datetime
    due_at: datetime
    gross_rent: Money
    discount_total: Money
    rent_total: Money
    reservation_deposit: Money
    reservation_treatment: ReservationTreatment | None
    security_total: Money
    delivery_outbound_fee: Money
    delivery_return_fee: Money
    due_to_confirm: Money
    due_before_handover: Money
    refundable_total: Money
    hold_minutes: int
    policy_version: str


# ---- policy ----------------------------------------------------------------


class CancellationTier(WebeeModel):
    min_notice_hours: int
    fee_percent: int


class LateFeeTier(WebeeModel):
    up_to_hours: int
    percent: int


class ReservationRule(WebeeModel):
    kind: Literal["NONE", "FIXED", "RENT_PERCENT"]
    amount: Money | None
    rent_percent: int | None
    treatment: ReservationTreatment


class CancellationRule(WebeeModel):
    tiers: list[CancellationTier]
    no_show_after_hours: int
    no_show_fee_percent: int


class LateFeeRule(WebeeModel):
    grace_minutes: int
    tiers: list[LateFeeTier]
    extra_period_hours: int
    extra_percent: int


class PublicPolicy(WebeeModel):
    version: str
    hold_minutes: int
    max_unpaid_holds: int
    reservation: ReservationRule
    cancellation: CancellationRule
    late_fee: LateFeeRule
    loss_verification_hours: int
    reschedule_cutoff_hours: int
    modification_cutoff_hours: int


# ---- errors ----------------------------------------------------------------


class FieldError(WebeeModel):
    field: str
    reason: str


class ErrorDetail(WebeeModel):
    code: str
    message: str
    fields: list[FieldError] = Field(default_factory=list)


class ErrorBody(WebeeModel):
    error: ErrorDetail
    request_id: str = ""
