"""`CatalogProvider`: the only way the chatbot reads Webee Rental data.

- `GoApiCatalogProvider` calls the website's public API (local stack or prod).
- `FixtureCatalogProvider` reads recorded/synthetic responses from disk, so
  tests and CI run without the website (Stage 11.2).

Pick one with `CATALOG_PROVIDER` (`build_catalog_provider`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Hashable
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from shared.config import CatalogProviderKind, Settings
from shared.text import fold_vietnamese
from shared.webee.client import WebeeClient
from shared.webee.errors import NOT_FOUND, WebeeApiError, WebeeContractError
from shared.webee.models import (
    Availability,
    BookingInput,
    Category,
    ErrorBody,
    FulfillmentOptions,
    LegMode,
    OfferingDetail,
    OfferingKind,
    OfferingPage,
    PublicPolicy,
    Quote,
    RentalPackage,
    StoreCalendar,
    StoreInfo,
)

MAX_CALENDAR_DAYS = 62  # API_CONTRACT: GET /store/calendar covers at most 62 days
MAX_PAGE_SIZE = 100

M = TypeVar("M", bound=BaseModel)


class CatalogProvider(Protocol):
    def categories(self) -> list[Category]: ...

    def packages(self) -> list[RentalPackage]: ...

    def offerings(
        self,
        *,
        q: str | None = None,
        category: str | None = None,
        kind: OfferingKind | None = None,
        size: str | None = None,
        color: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> OfferingPage: ...

    def offering(self, kind: OfferingKind, slug: str) -> OfferingDetail: ...

    def store_info(self) -> StoreInfo: ...

    def store_calendar(
        self, *, from_: date, to: date, outbound: LegMode | None = None
    ) -> StoreCalendar: ...

    def fulfillment_options(self) -> FulfillmentOptions: ...

    def public_policy(self) -> PublicPolicy: ...

    def check_availability(self, booking: BookingInput) -> Availability: ...

    def quote(self, booking: BookingInput) -> Quote: ...


def _check_calendar_range(from_: date, to: date) -> None:
    if to < from_:
        raise ValueError("calendar 'to' is before 'from'")
    if (to - from_).days + 1 > MAX_CALENDAR_DAYS:
        raise ValueError(f"calendar range is limited to {MAX_CALENDAR_DAYS} days")


def _parse(model: type[M], data: Any, source: str) -> M:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise WebeeContractError(f"{source}: does not match {model.__name__}: {exc}") from exc


def _parse_list(model: type[M], data: Any, source: str) -> list[M]:
    if not isinstance(data, list):
        raise WebeeContractError(f"{source}: expected a JSON array")
    return [_parse(model, item, source) for item in data]


class _TtlCache:
    """Tiny per-process cache for catalog, calendar and policy reads."""

    def __init__(self, ttl_seconds: float, now: Callable[[], float] = time.monotonic) -> None:
        self._ttl = ttl_seconds
        self._now = now
        self._items: dict[Hashable, tuple[float, Any]] = {}

    def get_or_load(self, key: Hashable, load: Callable[[], Any]) -> Any:
        if self._ttl <= 0:
            return load()
        hit = self._items.get(key)
        now = self._now()
        if hit is not None and hit[0] > now:
            return hit[1]
        value = load()
        self._items[key] = (now + self._ttl, value)
        return value

    def clear(self) -> None:
        self._items.clear()


class GoApiCatalogProvider:
    """Reads the website's public API. Availability and quotes bypass the cache."""

    def __init__(
        self,
        client: WebeeClient,
        *,
        cache_ttl_seconds: float = 45,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._cache = _TtlCache(cache_ttl_seconds, now)

    def clear_cache(self) -> None:
        self._cache.clear()

    def _cached_get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        key = (path, tuple(sorted((params or {}).items())))
        return self._cache.get_or_load(key, lambda: self._client.get_json(path, params))

    def categories(self) -> list[Category]:
        return _parse_list(Category, self._cached_get("/catalog/categories"), "categories")

    def packages(self) -> list[RentalPackage]:
        return _parse_list(RentalPackage, self._cached_get("/catalog/packages"), "packages")

    def offerings(
        self,
        *,
        q: str | None = None,
        category: str | None = None,
        kind: OfferingKind | None = None,
        size: str | None = None,
        color: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> OfferingPage:
        params = {
            "q": q,
            "category": category,
            "kind": kind.value if kind else None,
            "size": size,
            "color": color,
            "page": page,
            "page_size": min(page_size, MAX_PAGE_SIZE),
        }
        params = {k: v for k, v in params.items() if v is not None}
        return _parse(OfferingPage, self._cached_get("/catalog/offerings", params), "offerings")

    def offering(self, kind: OfferingKind, slug: str) -> OfferingDetail:
        path = f"/catalog/offerings/{kind.value}/{slug}"
        return _parse(OfferingDetail, self._cached_get(path), path)

    def store_info(self) -> StoreInfo:
        return _parse(StoreInfo, self._cached_get("/store/info"), "store_info")

    def store_calendar(
        self, *, from_: date, to: date, outbound: LegMode | None = None
    ) -> StoreCalendar:
        _check_calendar_range(from_, to)
        params = {"from": from_.isoformat(), "to": to.isoformat()}
        if outbound is not None:
            params["outbound"] = outbound.value
        return _parse(StoreCalendar, self._cached_get("/store/calendar", params), "calendar")

    def fulfillment_options(self) -> FulfillmentOptions:
        data = self._cached_get("/store/fulfillment-options")
        return _parse(FulfillmentOptions, data, "fulfillment_options")

    def public_policy(self) -> PublicPolicy:
        return _parse(PublicPolicy, self._cached_get("/policies/public"), "policy")

    def check_availability(self, booking: BookingInput) -> Availability:
        data = self._client.post_json("/availability", booking.to_wire())
        return _parse(Availability, data, "availability")

    def quote(self, booking: BookingInput) -> Quote:
        return _parse(Quote, self._client.post_json("/quotes", booking.to_wire()), "quote")


class FixtureNotFound(LookupError):
    """No fixture answers this request; record one with `make record-fixtures`."""


class FixtureCatalogProvider:
    """Serves fixtures from a directory laid out like `data/fixtures/synthetic/`.

    Catalog search is emulated locally (accent-insensitive, like the website).
    `POST` endpoints answer only requests recorded in `availability/*.json` or
    `quotes/*.json` (`{"request": ..., "status": ..., "response": ...}`).
    """

    def __init__(self, fixture_dir: Path) -> None:
        if not fixture_dir.is_dir():
            raise FileNotFoundError(f"fixture directory not found: {fixture_dir}")
        self._dir = fixture_dir

    def _load(self, relative: str) -> Any:
        path = self._dir / relative
        if not path.is_file():
            raise FixtureNotFound(f"missing fixture {path}")
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)

    def categories(self) -> list[Category]:
        return _parse_list(Category, self._load("categories.json"), "categories")

    def packages(self) -> list[RentalPackage]:
        return _parse_list(RentalPackage, self._load("packages.json"), "packages")

    def offerings(
        self,
        *,
        q: str | None = None,
        category: str | None = None,
        kind: OfferingKind | None = None,
        size: str | None = None,
        color: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> OfferingPage:
        everything = _parse(OfferingPage, self._load("offerings.json"), "offerings")
        items = list(everything.items)
        if q:
            needle = fold_vietnamese(q)
            items = [o for o in items if needle in fold_vietnamese(o.name)]
        if category:
            items = [o for o in items if any(c.slug == category for c in o.categories)]
        if kind:
            items = [o for o in items if o.kind is kind]
        if size:
            items = [o for o in items if size in o.sizes]
        if color:
            items = [o for o in items if color in o.colors]
        page_size = min(page_size, MAX_PAGE_SIZE)
        start = (page - 1) * page_size
        return OfferingPage(
            items=items[start : start + page_size],
            page=page,
            page_size=page_size,
            total=len(items),
            facets=everything.facets,
        )

    def offering(self, kind: OfferingKind, slug: str) -> OfferingDetail:
        relative = f"offerings/{kind.value}/{slug}.json"
        if not (self._dir / relative).is_file():
            raise WebeeApiError(
                status=404, code=NOT_FOUND, message="offering not found", endpoint=relative
            )
        return _parse(OfferingDetail, self._load(relative), relative)

    def store_info(self) -> StoreInfo:
        return _parse(StoreInfo, self._load("store_info.json"), "store_info")

    def store_calendar(
        self, *, from_: date, to: date, outbound: LegMode | None = None
    ) -> StoreCalendar:
        _check_calendar_range(from_, to)
        name = "calendar_courier.json" if outbound is LegMode.COURIER else "calendar.json"
        full = _parse(StoreCalendar, self._load(name), name)
        days = [d for d in full.days if from_ <= d.date <= to]
        return full.model_copy(update={"days": days})

    def fulfillment_options(self) -> FulfillmentOptions:
        data = self._load("fulfillment_options.json")
        return _parse(FulfillmentOptions, data, "fulfillment_options")

    def public_policy(self) -> PublicPolicy:
        return _parse(PublicPolicy, self._load("policy_public.json"), "policy")

    def check_availability(self, booking: BookingInput) -> Availability:
        return _parse(Availability, self._recorded("availability", booking), "availability")

    def quote(self, booking: BookingInput) -> Quote:
        return _parse(Quote, self._recorded("quotes", booking), "quote")

    def _recorded(self, folder: str, booking: BookingInput) -> Any:
        wanted = booking.to_wire()
        for path in sorted((self._dir / folder).glob("*.json")):
            with path.open(encoding="utf-8") as fh:
                case = json.load(fh)
            if case.get("request") != wanted:
                continue
            status = int(case.get("status", 200))
            if status >= 400:
                body = ErrorBody.model_validate(case["response"])
                raise WebeeApiError(
                    status=status,
                    code=body.error.code,
                    message=body.error.message,
                    fields=list(body.error.fields),
                    request_id=body.request_id,
                    endpoint=f"fixture {path.name}",
                )
            return case["response"]
        raise FixtureNotFound(f"no {folder} fixture matches request {wanted}")


def build_catalog_provider(settings: Settings) -> CatalogProvider:
    if settings.catalog_provider is CatalogProviderKind.FIXTURE:
        return FixtureCatalogProvider(settings.webee_fixture_dir)
    key = settings.webee_service_key
    client = WebeeClient(
        settings.webee_api_base_url,
        timeout=settings.webee_timeout_seconds,
        max_retries=settings.webee_max_retries,
        service_key=key.get_secret_value() if key else None,
        service_key_header=settings.webee_service_key_header,
        caller_header=settings.webee_caller_header,
    )
    return GoApiCatalogProvider(client, cache_ttl_seconds=settings.webee_cache_ttl_seconds)


def calendar_window(start: date, days: int = MAX_CALENDAR_DAYS) -> tuple[date, date]:
    """Largest calendar range the website accepts starting at `start`."""
    days = max(1, min(days, MAX_CALENDAR_DAYS))
    return start, start + timedelta(days=days - 1)
