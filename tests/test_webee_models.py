"""Contract: mirrored models vs fixtures shaped like the website responses."""

from datetime import date

import pytest
from pydantic import ValidationError

from shared.webee.contract import find_unknown_fields
from shared.webee.models import (
    Availability,
    BookingInput,
    BookingLineInput,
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
from tests.conftest import SYNTHETIC, load_fixture

SINGLE = {
    "offerings.json": OfferingPage,
    "store_info.json": StoreInfo,
    "calendar.json": StoreCalendar,
    "calendar_courier.json": StoreCalendar,
    "fulfillment_options.json": FulfillmentOptions,
    "policy_public.json": PublicPolicy,
}
LISTS = {"categories.json": Category, "packages.json": RentalPackage}


@pytest.mark.parametrize(("name", "model"), sorted(SINGLE.items()))
def test_fixture_matches_model_exactly(name, model):
    data = load_fixture(name)
    model.model_validate(data)
    assert find_unknown_fields(model, data) == []


@pytest.mark.parametrize(("name", "model"), sorted(LISTS.items()))
def test_list_fixture_matches_model(name, model):
    for item in load_fixture(name):
        model.model_validate(item)
        assert find_unknown_fields(model, item) == []


@pytest.mark.parametrize("path", sorted((SYNTHETIC / "offerings").rglob("*.json")), ids=str)
def test_offering_details_match(path):
    data = load_fixture(str(path.relative_to(SYNTHETIC)))
    detail = OfferingDetail.model_validate(data)
    assert find_unknown_fields(OfferingDetail, data) == []
    assert path.parent.name == detail.kind.value and path.stem == detail.slug


@pytest.mark.parametrize(
    "path",
    sorted((SYNTHETIC / "availability").glob("*.json"))
    + sorted((SYNTHETIC / "quotes").glob("*.json")),
    ids=lambda p: p.name,
)
def test_recorded_posts_match(path):
    case = load_fixture(str(path.relative_to(SYNTHETIC)))
    BookingInput.model_validate(case["request"])
    if case["status"] >= 400:
        ErrorBody.model_validate(case["response"])
        return
    model = Availability if path.parent.name == "availability" else Quote
    model.model_validate(case["response"])
    assert find_unknown_fields(model, case["response"]) == []


def test_unknown_field_is_reported_not_fatal():
    data = load_fixture("offerings/BUNDLE/bo-luffy-wano.json")
    data["new_field"] = 1
    data["components"][0]["options"][0]["weight_g"] = 300
    OfferingDetail.model_validate(data)  # runtime keeps working
    assert set(find_unknown_fields(OfferingDetail, data)) == {
        "$.new_field",
        "$.components[0].options[0].weight_g",
    }


def test_quote_keeps_the_three_amounts_apart():
    q = Quote.model_validate(load_fixture("quotes/bundle_luffy_3d.json")["response"])
    assert (q.rent_total.amount, q.security_total.amount, q.reservation_deposit.amount) == (
        450000,
        500000,
        135000,
    )


def test_active_variants_drop_archived():
    detail = OfferingDetail.model_validate(load_fixture("offerings/ITEM/dam-lolita-hong.json"))
    assert [v.size for v in detail.active_variants()] == ["Nữ S", "Nữ M"]


def test_booking_input_wire_format():
    booking = BookingInput(
        package_id="pkg-demo-3d",
        pickup_date=date(2026, 12, 20),
        slot_id="morning",
        lines=[
            BookingLineInput(
                kind=OfferingKind.BUNDLE,
                offering_id="bundle-demo-luffy",
                selections={"top": "v1", "pants": "v2"},
                quantity=1,
            )
        ],
    )
    assert booking.to_wire() == {
        "package_id": "pkg-demo-3d",
        "pickup_date": "2026-12-20",
        "slot_id": "morning",
        "outbound": "STORE",
        "return": "STORE",
        "lines": [
            {
                "kind": "BUNDLE",
                "offering_id": "bundle-demo-luffy",
                "selections": {"top": "v1", "pants": "v2"},
                "quantity": 1,
            }
        ],
    }
    assert BookingInput.model_validate(booking.to_wire()).return_ is LegMode.STORE


@pytest.mark.parametrize(
    "line",
    [
        {"kind": "ITEM", "offering_id": "x", "quantity": 1},
        {
            "kind": "ITEM",
            "offering_id": "x",
            "variant_id": "v",
            "selections": {"a": "b"},
            "quantity": 1,
        },
        {"kind": "BUNDLE", "offering_id": "x", "variant_id": "v", "quantity": 1},
        {"kind": "BUNDLE", "offering_id": "x", "quantity": 1},
        {"kind": "ITEM", "offering_id": "x", "variant_id": "v", "quantity": 0},
    ],
)
def test_booking_line_needs_the_right_pick(line):
    with pytest.raises(ValidationError):
        BookingLineInput.model_validate(line)


def test_booking_input_rejects_unknown_fields_like_the_website():
    with pytest.raises(ValidationError):
        BookingInput.model_validate(
            {
                "package_id": "p",
                "pickup_date": "2026-12-20",
                "slot_id": "morning",
                "lines": [{"kind": "ITEM", "offering_id": "x", "variant_id": "v", "quantity": 1}],
                "customer_id": "someone",
            }
        )
