"""Errors raised by the Webee client.

The website answers `{ error: { code, message, fields }, request_id }`. Callers
branch on `code` (stable), never on `message` (API_CONTRACT §1).
"""

from __future__ import annotations

from shared.webee.models import FieldError

# Codes the chatbot explains to the customer. Values are the website's own
# (internal/*/errors in webee_rentor); keep them in sync when the website adds one.
VALIDATION_FAILED = "validation_failed"
RATE_LIMITED = "request.rate_limited"
NOT_FOUND = "request.not_found"
INVALID_BODY = "request.invalid_body"
DURATION_MISMATCH = "rentals.duration_mismatch"
STORE_CLOSED = "rentals.store_closed"
SLOT_NOT_FOUND = "rentals.slot_not_found"
RETURN_OUTSIDE_SLOTS = "rentals.return_outside_slots"
PICKUP_TOO_SOON = "rentals.pickup_too_soon"
NO_DELIVERY_WINDOW = "rentals.no_delivery_window"
DELIVERY_NOT_OFFERED = "rentals.delivery_not_offered"
MIXED_PACKAGES = "rentals.mixed_packages"
TOO_MANY_UNPAID_HOLDS = "rentals.too_many_unpaid_holds"
OUT_OF_SERVICE_AREA = "delivery.out_of_service_area"
INSUFFICIENT_INVENTORY = "inventory.insufficient"
OFFERING_UNAVAILABLE = "catalog.offering_unavailable"
NOT_INDIVIDUALLY_RENTABLE = "catalog.not_individually_rentable"
VARIANT_UNAVAILABLE = "catalog.variant_unavailable"
PACKAGE_UNAVAILABLE = "catalog.package_unavailable"
NO_PRICE_FOR_PACKAGE = "catalog.no_price_for_package"
INVALID_SELECTION = "catalog.invalid_selection"
COUPON_NOT_FOUND = "promotions.coupon_not_found"
COUPON_INACTIVE = "promotions.coupon_inactive"
COUPON_INELIGIBLE = "promotions.coupon_ineligible"
COUPON_USAGE_LIMIT = "promotions.usage_limit_reached"
NOT_COMBINABLE = "promotions.not_combinable"


class WebeeError(Exception):
    """Base class: anything that went wrong talking to the website."""


class WebeeUnavailable(WebeeError):
    """Network failure, timeout or 5xx after the allowed retries."""


class WebeeContractError(WebeeError):
    """The website answered something that does not match the mirrored types."""


class WebeeApiError(WebeeError):
    """The website refused the request with its uniform error body."""

    def __init__(
        self,
        *,
        status: int,
        code: str,
        message: str,
        fields: list[FieldError] | None = None,
        request_id: str = "",
        endpoint: str = "",
    ) -> None:
        super().__init__(f"{endpoint}: {status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.fields = fields or []
        self.request_id = request_id
        self.endpoint = endpoint

    @property
    def is_validation(self) -> bool:
        return self.status == 400

    @property
    def is_conflict(self) -> bool:
        return self.status == 409


class WebeeRateLimited(WebeeApiError):
    """`429 request.rate_limited`; `retry_after` comes from the header."""

    def __init__(self, *, retry_after: float | None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.retry_after = retry_after
