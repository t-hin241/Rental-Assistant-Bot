"""Contract test on responses recorded from the real website (data/fixtures/recorded).

Skipped when no recorded set exists. Any field the website added or retyped shows
up here before it can surprise the chatbot at runtime.
"""

import json

import pytest

from shared.webee.contract import find_unknown_fields
from shared.webee.models import (
    Availability,
    BookingInput,
    Category,
    ErrorBody,
    FulfillmentOptions,
    OfferingDetail,
    OfferingPage,
    PublicPolicy,
    Quote,
    RentalPackage,
    StoreCalendar,
    StoreInfo,
)
from tests.conftest import REPO_ROOT

RECORDED = REPO_ROOT / "data" / "fixtures" / "recorded"
pytestmark = pytest.mark.skipif(
    not (RECORDED / "manifest.json").is_file(), reason="no recorded fixtures (make export-catalog)"
)

FILES = {
    "offerings.json": OfferingPage,
    "store_info.json": StoreInfo,
    "calendar.json": StoreCalendar,
    "calendar_courier.json": StoreCalendar,
    "fulfillment_options.json": FulfillmentOptions,
    "policy_public.json": PublicPolicy,
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_manifest_says_recorded():
    assert load(RECORDED / "manifest.json")["source"] == "recorded"


@pytest.mark.parametrize(("name", "model"), sorted(FILES.items()))
def test_single_responses(name, model):
    data = load(RECORDED / name)
    model.model_validate(data)
    assert find_unknown_fields(model, data) == []


@pytest.mark.parametrize(
    ("name", "model"), [("categories.json", Category), ("packages.json", RentalPackage)]
)
def test_list_responses(name, model):
    for item in load(RECORDED / name):
        model.model_validate(item)
        assert find_unknown_fields(model, item) == []


def test_offering_details():
    paths = sorted((RECORDED / "offerings").rglob("*.json"))
    assert paths
    for path in paths:
        data = load(path)
        OfferingDetail.model_validate(data)
        assert find_unknown_fields(OfferingDetail, data) == [], path.name


def test_recorded_posts_and_error_codes():
    seen_codes = set()
    for folder, model in (("availability", Availability), ("quotes", Quote)):
        for path in sorted((RECORDED / folder).glob("*.json")):
            case = load(path)
            BookingInput.model_validate(case["request"])
            if case["status"] >= 400:
                seen_codes.add(ErrorBody.model_validate(case["response"]).error.code)
            else:
                model.model_validate(case["response"])
                assert find_unknown_fields(model, case["response"]) == [], path.name
    # The website's own codes for these cases (the chatbot explains them by code).
    assert {"rentals.slot_not_found", "promotions.coupon_not_found"} <= seen_codes
