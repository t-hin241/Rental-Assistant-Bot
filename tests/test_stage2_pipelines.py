"""export_catalog, record_fixtures and seed_bookings without the website (MockTransport)."""

from datetime import UTC, date, datetime

import httpx
import pytest

from pipelines.export_catalog import Exporter, record_catalog_fixtures, slot_values
from pipelines.record_fixtures import (
    UNKNOWN_COUPON,
    UNKNOWN_SLOT,
    build_scenarios,
    find_closed_day,
    find_closed_return,
    find_schedule,
)
from pipelines.seed_bookings import SeedError, require_local
from shared.clock import fixed_clock
from shared.webee.client import WebeeClient
from shared.webee.models import OfferingKind
from shared.webee.provider import FixtureCatalogProvider
from tests.conftest import load_fixture

ROUTES = {
    "/api/v1/catalog/categories": "categories.json",
    "/api/v1/catalog/packages": "packages.json",
    "/api/v1/catalog/offerings": "offerings.json",
    "/api/v1/store/info": "store_info.json",
    "/api/v1/store/fulfillment-options": "fulfillment_options.json",
    "/api/v1/policies/public": "policy_public.json",
}


def fake_website(extra_field: bool = False):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ROUTES:
            data = load_fixture(ROUTES[path])
        elif path == "/api/v1/store/calendar":
            courier = request.url.params.get("outbound") == "COURIER"
            data = load_fixture("calendar_courier.json" if courier else "calendar.json")
        elif path.startswith("/api/v1/catalog/offerings/"):
            kind, slug = path.rsplit("/", 2)[-2:]
            data = load_fixture(f"offerings/{kind}/{slug}.json")
            if extra_field:
                data["rating"] = 5
        else:
            return httpx.Response(404, json={"error": {"code": "request.not_found", "message": ""}})
        return httpx.Response(200, json=data)

    return WebeeClient("http://localhost:3000/api/v1", transport=httpx.MockTransport(handler))


CLOCK = fixed_clock(datetime(2026, 11, 30, 3, 0, tzinfo=UTC))


@pytest.fixture
def snapshot():
    return Exporter(fake_website(), clock=CLOCK).run()


def test_export_collects_everything(snapshot):
    meta = snapshot["meta"]
    assert meta["business_date"] == "2026-11-30"
    assert meta["policy_version"] == "demo-2026-11-02"
    assert meta["counts"] == {"categories": 3, "packages": 3, "offerings": 3, "details": 3}
    assert meta["contract_warnings"] == []


def test_export_reports_new_website_fields():
    snap = Exporter(fake_website(extra_field=True), clock=CLOCK).run()
    assert any("$.rating" in w for w in snap["meta"]["contract_warnings"])


def test_slot_values_only_active_sizes(snapshot):
    values = slot_values(snapshot)
    assert "Nữ L" not in values["size"]  # archived variant
    assert {"S", "M", "L", "Nữ S", "Nữ M"} <= set(values["size"])
    assert values["goi_thue"] == ["1 ngày", "3 ngày", "7 ngày"]
    assert values["phuong"] == []


def test_recorded_catalog_fixtures_round_trip(snapshot, tmp_path):
    n = record_catalog_fixtures(snapshot, tmp_path, limit=2)
    provider = FixtureCatalogProvider(tmp_path)
    page = provider.offerings(page_size=100)
    assert page.total == n == 2
    kinds = {o.kind for o in page.items}
    assert kinds == {OfferingKind.ITEM, OfferingKind.BUNDLE}  # diverse pick
    for card in page.items:
        assert provider.offering(card.kind, card.slug).id == card.id
    assert provider.public_policy().version == "demo-2026-11-02"


def test_schedule_lands_on_open_slots():
    cal = load_fixture("calendar.json")
    # 1-day package: 2026-12-02 (Wed) -> 12-03 (Thu), both open.
    assert find_schedule(cal, 24).pickup_date == date(2026, 12, 2)
    # A pickup on Sunday 12-06 would return on closed Monday: never chosen for 1 day.
    one_day = find_closed_return(cal, 24)
    assert one_day.pickup_date == date(2026, 12, 6)
    assert find_closed_day(cal) == date(2026, 12, 7)
    assert find_schedule(cal, 30) is None  # not whole days: no slot mapping


def test_scenarios_cover_success_and_errors(snapshot):
    names = {(folder, name) for folder, name, _ in build_scenarios(snapshot, coupon="DEMO10")}
    for expected in [
        ("availability", "item_1d_ok"),
        ("quotes", "item_1d"),
        ("availability", "bundle_3d_ok"),
        ("quotes", "bundle_3d"),
        ("quotes", "slot_not_found"),
        ("quotes", "coupon_not_found"),
        ("quotes", "coupon_ok"),
        ("availability", "closed_day"),
        ("quotes", "return_outside_slots"),
    ]:
        assert expected in names
    assert ("quotes", "out_of_service_area") not in names  # fixture offers STORE only
    requests = {name: req for _, name, req in build_scenarios(snapshot)}
    assert requests["slot_not_found"]["slot_id"] == UNKNOWN_SLOT
    assert requests["coupon_not_found"]["coupon_code"] == UNKNOWN_COUPON
    bundle = requests["bundle_3d"]["lines"][0]
    assert set(bundle["selections"]) == {"top", "pants"} and "variant_id" not in bundle


@pytest.mark.parametrize("url", ["https://webee.vn/api/v1", "http://10.0.0.5:3000/api/v1"])
def test_seed_refuses_non_local_hosts(url):
    with pytest.raises(SeedError):
        require_local(url)


def test_seed_accepts_local_stack():
    require_local("http://localhost:3000/api/v1")
    require_local("http://127.0.0.1:3000/api/v1")
