"""Rule-based NLU and slot post-processing (dates in Asia/Ho_Chi_Minh, D2, sizes)."""

from datetime import date

import pytest

from services.nlu import postprocess as pp
from services.nlu.rules import OfferingGazetteer, OfferingRef, RuleBasedParser, classify
from shared.scope import Intent, Slot

MONDAY = date(2026, 11, 30)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("nhận 20/12", date(2026, 12, 20)),
        ("2/1", date(2027, 1, 2)),  # past day/month -> next year
        ("31/12/2026", date(2026, 12, 31)),
        ("mai", date(2026, 12, 1)),
        ("ngày mốt", date(2026, 12, 2)),
        ("mốt nhé", date(2026, 12, 2)),
        ("thứ 7", date(2026, 12, 5)),
        ("thứ 7 tuần sau", date(2026, 12, 12)),
        ("chủ nhật", date(2026, 12, 6)),
        ("ngày 5", date(2026, 12, 5)),
        ("5 tháng 1", date(2027, 1, 5)),
        ("cuối tuần sau", date(2026, 12, 12)),
        ("thu 7 tuan sau", date(2026, 12, 12)),
    ],
)
def test_dates(text, expected):
    assert pp.parse_date(text, MONDAY) == expected


def test_year_rollover_from_late_december():
    assert pp.parse_date("3/1", date(2026, 12, 30)) == date(2027, 1, 3)
    assert pp.parse_date("mai", date(2026, 12, 31)) == date(2027, 1, 1)
    assert pp.parse_date("ngày 2", date(2026, 12, 30)) == date(2027, 1, 2)


def test_one_is_not_day_after_tomorrow():
    assert pp.find_dates("thuê một tuần", MONDAY) == []


@pytest.mark.parametrize(
    ("text", "days"),
    [("thuê 3 ngày", 3), ("1 tuần", 7), ("ba hôm", 3), ("ngày 20", None), ("thứ 7 tuần sau", None)],
)
def test_days(text, days):
    assert pp.parse_days(text) == days


def test_package_match_is_exact_d2():
    packages = [{"id": "p1", "duration_hours": 24}, {"id": "p3", "duration_hours": 72}]
    assert pp.match_package(3, packages)["id"] == "p3"
    assert pp.match_package(2, packages) is None  # never rounded


@pytest.mark.parametrize(
    ("text", "cm"),
    [("cao 1m6", 160), ("1m62", 162), ("1,58m", 158), ("162cm", 162), ("giá 160k", None)],
)
def test_height(text, cm):
    assert pp.parse_height_cm(text) == cm


def test_sizes_need_context_when_short():
    sizes = ["M", "L", "Nữ M", "L/XL"]
    assert pp.find_size("lấy size m nhé", sizes) == "M"
    assert pp.find_size("nữ m", sizes) == "Nữ M"
    assert pp.find_size("m", sizes) == "M"
    assert pp.find_size("mình muốn thuê", sizes) is None
    assert pp.find_size("size L/XL", sizes) == "L/XL"


def test_slot_pick_by_time_of_day():
    slots = [
        {"id": "morning", "label": "09:00 đến 12:00"},
        {"id": "afternoon", "label": "14:00 đến 18:00"},
    ]
    assert pp.pick_slot(slots, pp.parse_time_of_day("sáng"))["id"] == "morning"
    assert pp.pick_slot(slots, pp.parse_time_of_day("3h chiều"))["id"] == "afternoon"


def test_coupon_and_leg():
    assert pp.parse_coupon("dùng mã WEBEE10 nhé") == "WEBEE10"
    assert pp.parse_coupon("mã này dùng sao") is None
    assert pp.parse_leg_mode("giao tận nơi nhé") == "COURIER"
    assert pp.parse_leg_mode("mình qua lấy tại quầy") == "STORE"


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("chào shop", Intent.CHAO_HOI),
        ("tiền cọc bao nhiêu", Intent.HOI_TIEN_COC),
        ("ko biet thue sz nao, cao 1m6 nang 50kg", Intent.TU_VAN_SIZE),
        ("hủy đơn có mất phí không", Intent.HUY_DOI_BOOKING),
        ("shop có ship không", Intent.HOI_GIAO_NHAN),
        ("trả trễ bị phạt sao", Intent.HOI_PHI_PHAT_SINH),
        ("chốt đơn nhé", Intent.TAO_BOOKING),
    ],
)
def test_intent_rules(text, intent):
    assert classify(text)[0] is intent


def test_gazetteer_short_names_and_ambiguity():
    refs = [
        OfferingRef("ITEM", "a", "1", "Đầm cosplay Boa Hancock (One Piece) bản nâng cấp"),
        OfferingRef("ITEM", "b", "2", "Sườn xám cosplay Boa Hancock (One Piece) kèm khăn"),
        OfferingRef("ITEM", "c", "3", "Bodysuit cosplay 2B (Nikke x NieR:Automata) kèm găng tay"),
    ]
    gaz = OfferingGazetteer(refs)
    span, found = gaz.find("có 2b ko shop")
    assert [f.id for f in found] == ["3"] and span.text == "2b"
    _, found = gaz.find("boa hancock còn không")
    assert {f.id for f in found} == {"1", "2"}
    result = RuleBasedParser(gaz).parse("thuê 2B ngày 20/12", today=MONDAY)
    assert {s.slot for s in result.slots} == {Slot.TEN_MAU, Slot.NGAY_NHAN}
