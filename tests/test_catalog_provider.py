from datetime import date

import httpx
import pytest

from shared.webee.client import WebeeClient
from shared.webee.errors import WebeeApiError
from shared.webee.models import BookingInput, LegMode, OfferingKind
from shared.webee.provider import FixtureNotFound, GoApiCatalogProvider
from tests.conftest import load_fixture


def test_search_is_accent_insensitive(fixture_provider):
    assert [o.slug for o in fixture_provider.offerings(q="ao choang").items] == [
        "ao-choang-phu-thuy-den"
    ]
    assert fixture_provider.offerings(q="LUFFY").items[0].kind is OfferingKind.BUNDLE


def test_filters_and_pagination(fixture_provider):
    assert fixture_provider.offerings(category="lolita").total == 1
    assert fixture_provider.offerings(kind=OfferingKind.ITEM).total == 2
    assert fixture_provider.offerings(size="Nữ S").items[0].slug == "dam-lolita-hong"
    page2 = fixture_provider.offerings(page=2, page_size=2)
    assert (page2.total, len(page2.items)) == (3, 1)


def test_unknown_offering_is_404(fixture_provider):
    with pytest.raises(WebeeApiError) as info:
        fixture_provider.offering(OfferingKind.ITEM, "khong-co")
    assert info.value.status == 404


def test_calendar_range_and_limit(fixture_provider):
    cal = fixture_provider.store_calendar(from_=date(2026, 12, 28), to=date(2027, 1, 2))
    assert [d.date.isoformat() for d in cal.days if not d.open] == ["2026-12-28", "2027-01-01"]
    courier = fixture_provider.store_calendar(
        from_=date(2026, 12, 28), to=date(2026, 12, 29), outbound=LegMode.COURIER
    )
    assert all(not d.slots for d in courier.days)
    with pytest.raises(ValueError):
        fixture_provider.store_calendar(from_=date(2026, 12, 1), to=date(2027, 2, 1))


def test_availability_ok_and_short(fixture_provider):
    ok = BookingInput.model_validate(load_fixture("availability/cloak_m_3d_ok.json")["request"])
    assert fixture_provider.check_availability(ok).available is True
    short = BookingInput.model_validate(
        load_fixture("availability/cloak_m_1d_short.json")["request"]
    )
    result = fixture_provider.check_availability(short)
    assert result.available is False and result.shortages[0].available == 0


def test_recorded_error_is_raised_with_code(fixture_provider):
    req = BookingInput.model_validate(load_fixture("quotes/coupon_not_found.json")["request"])
    with pytest.raises(WebeeApiError) as info:
        fixture_provider.quote(req)
    assert (info.value.status, info.value.code) == (400, "promotions.coupon_not_found")


def test_bundle_quote_with_selections(fixture_provider):
    req = BookingInput.model_validate(load_fixture("quotes/bundle_luffy_3d.json")["request"])
    assert fixture_provider.quote(req).reservation_deposit.amount == 135000


def test_unrecorded_request_is_explicit(fixture_provider):
    req = BookingInput.model_validate(load_fixture("quotes/cloak_m_3d.json")["request"])
    with pytest.raises(FixtureNotFound):
        fixture_provider.quote(req.model_copy(update={"slot_id": "afternoon"}))


class FakeNow:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def go_provider(now):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path.endswith("/catalog/packages"):
            return httpx.Response(200, json=load_fixture("packages.json"))
        if request.url.path.endswith("/availability"):
            case = load_fixture("availability/cloak_m_3d_ok.json")
            return httpx.Response(200, json=case["response"])
        return httpx.Response(404, json={"error": {"code": "request.not_found", "message": "x"}})

    client = WebeeClient("http://webee.test/api/v1", transport=httpx.MockTransport(handler))
    return GoApiCatalogProvider(client, cache_ttl_seconds=45, now=now), calls


def test_catalog_reads_are_cached_for_ttl():
    now = FakeNow()
    provider, calls = go_provider(now)
    provider.packages()
    now.t = 44
    provider.packages()
    assert calls == ["GET /api/v1/catalog/packages"]
    now.t = 46
    provider.packages()
    assert len(calls) == 2


def test_availability_is_never_cached():
    provider, calls = go_provider(FakeNow())
    req = BookingInput.model_validate(load_fixture("availability/cloak_m_3d_ok.json")["request"])
    provider.check_availability(req)
    provider.check_availability(req)
    assert calls == ["POST /api/v1/availability", "POST /api/v1/availability"]
