"""Size advice (decision T3): chart extraction, rule-based recommender, chat flow."""

import csv
import shutil

import pytest

from pipelines.size_charts import base_size, parse_cm, parse_page, rows_for_offering
from services.nlu.postprocess import parse_body_measures
from services.orchestrator.contracts import BookingStep
from services.size import SizeRequest
from services.size.recommender import ChartBook, RuleBasedSizeRecommender
from shared.webee.models import OfferingDetail
from tests.conftest import REPO_ROOT, load_fixture
from tests.test_orchestrator import Chat

PAGE = """
<table><tr><td>Reference of Body Measurements for Women (inch/cm)</td></tr>
<tr><td>Size</td><td>S</td><td>M</td></tr>
<tr><td>Bust</td><td>32.3-34.3/82-87</td><td>34.3-36.2/87-92</td></tr>
<tr><td>Height</td><td>5'1"-5'3"/155-160</td><td>5'3"-5'5"/160-165</td></tr>
<tr><td>Cup Size</td><td>A</td><td>B</td></tr></table>
<table><tr><td>Women Cosplay Costume Size Chart (inch/cm)</td></tr>
<tr><td>Size</td><td>S</td><td>M</td></tr>
<tr><td>Waist</td><td>26.0/66</td><td>27.6/70</td></tr></table>
<table><tr><td>Reference of Body Measurements for Women Swimsuit (inch/cm)</td></tr>
<tr><td>Size</td><td>S</td></tr><tr><td>Bust</td><td>30/76</td></tr></table>
"""


@pytest.mark.parametrize(
    ("cell", "cm"),
    [
        ("32.3-34.3/82-87", (82, 87)),
        ("26.9/68.5", (68.5, 68.5)),
        ("5'1\"-5'3\"/155-160", (155, 160)),
        ("34.6", None),
    ],
)
def test_parse_cm(cell, cm):
    assert parse_cm(cell) == cm


def test_page_parsing_keeps_body_and_garment_skips_swimsuit():
    rows = parse_page(PAGE)
    kinds = {(r.kind, r.measure, r.size) for r in rows}
    assert ("body", "bust", "S") in kinds and ("garment", "waist", "M") in kinds
    assert all(not (r.kind == "body" and r.min_cm == 76) for r in rows)  # swimsuit skipped
    assert not any(r.measure == "cup" for r in rows)


def test_chart_labels_map_to_catalog_sizes():
    assert base_size("Nữ M") == "M" and base_size("Nam XS") == "XS" and base_size("L/XL") == "L/XL"
    detail = {
        "id": "miccostumes-1",
        "variants": [{"size": "Nữ S", "status": "ACTIVE"}, {"size": "Nữ M", "status": "ARCHIVED"}],
        "components": [],
    }
    rows = rows_for_offering(detail, parse_page(PAGE))
    assert {r["size"] for r in rows} == {"Nữ S"}  # archived size dropped


def test_body_measures_parser():
    assert parse_body_measures("vòng ngực 86 eo 64 mông 90") == {"bust": 86, "waist": 64, "hip": 90}
    assert parse_body_measures("số đo 3 vòng 84-62-88") == {"bust": 84, "waist": 62, "hip": 88}
    assert parse_body_measures("nhận 20/12 lúc 9h") == {}


def write_chart(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh, ["offering_id", "size", "kind", "measure", "min_cm", "max_cm", "source"]
        )
        w.writeheader()
        for r in rows:
            w.writerow(dict(zip(w.fieldnames, (*r, "test"), strict=True)))


@pytest.fixture
def book(tmp_path):
    shutil.copy(REPO_ROOT / "data" / "size" / "generic_size_chart.csv", tmp_path)
    write_chart(
        tmp_path / "size_charts.csv",
        [
            # supplier chart for the cloak: garment bust 96/100/104 (fixed values)
            ("item-demo-cloak", "S", "garment", "bust", 96, 96),
            ("item-demo-cloak", "M", "garment", "bust", 100, 100),
            ("item-demo-cloak", "L", "garment", "bust", 104, 104),
        ],
    )
    return ChartBook.load(tmp_path)


def cloak():
    return OfferingDetail.model_validate(load_fixture("offerings/ITEM/ao-choang-phu-thuy-den.json"))


def test_supplier_chart_wins_and_garment_gets_ease(book):
    rec = RuleBasedSizeRecommender(book)
    # Garment bust 100 -> body 90-98 for M; a 92 cm bust fits M, not S (body 86-94 too).
    out = rec.recommend_for(cloak(), SizeRequest(kind="ITEM", slug="x", vong_nguc=95))
    assert out.source == "supplier" and out.chart_is_assumption
    assert out.picks[0].size == "M" and out.picks[0].variant_ids == ["var-demo-cloak-m"]


def test_generic_chart_when_no_offering_chart(book):
    rec = RuleBasedSizeRecommender(book)
    lolita = OfferingDetail.model_validate(load_fixture("offerings/ITEM/dam-lolita-hong.json"))
    out = rec.recommend_for(
        lolita, SizeRequest(kind="ITEM", slug="x", chieu_cao_cm=156, can_nang_kg=44)
    )
    assert out.source == "generic"
    assert out.picks[0].size == "Nữ S"  # women group from the "Nữ" prefix; Nữ L archived


def test_far_from_every_size_is_not_offered(book):
    rec = RuleBasedSizeRecommender(book)
    lolita = OfferingDetail.model_validate(load_fixture("offerings/ITEM/dam-lolita-hong.json"))
    out = rec.recommend_for(
        lolita, SizeRequest(kind="ITEM", slug="x", chieu_cao_cm=185, can_nang_kg=95)
    )
    assert out.picks[0].size is None and out.picks[0].reason == "NOT_OFFERED"
    assert out.picks[0].nearest == "Nữ M"


def test_bundle_gets_one_pick_per_component(book):
    rec = RuleBasedSizeRecommender(book)
    luffy = OfferingDetail.model_validate(load_fixture("offerings/BUNDLE/bo-luffy-wano.json"))
    out = rec.recommend_for(
        luffy, SizeRequest(kind="BUNDLE", slug="x", chieu_cao_cm=170, can_nang_kg=60)
    )
    assert [p.component_key for p in out.picks] == ["top", "pants"]
    assert all(p.size for p in out.picks)


def test_freesize_and_no_chart(book):
    rec = RuleBasedSizeRecommender(book)
    req = SizeRequest(kind="ITEM", slug="x", chieu_cao_cm=160)
    pick, _ = rec.pick("o", [("Freesize", "v1")], req)
    assert pick.reason == "FREESIZE" and pick.size == "Freesize"
    pick, _ = rec.pick("o", [("1X/2X", "v1")], req)
    assert pick.reason == "NO_CHART"


def test_request_needs_a_measure():
    with pytest.raises(ValueError):
        SizeRequest(kind="ITEM", slug="x")


def test_chat_asks_for_measurements_then_advises(bot):
    chat = Chat(bot)
    res = chat.say("áo choàng phù thủy đen mặc size nào vừa")
    assert "chiều cao, cân nặng" in res.reply
    res = chat.say("mình cao 1m6 nặng 50kg")
    assert "Size phù hợp nhất với bạn là M" in res.reply
    assert "tham khảo" in res.reply and "không có nghĩa là còn hàng" in res.reply


def test_booking_takes_the_suggested_size(bot):
    chat = Chat(bot)
    chat.say("mình muốn đặt áo choàng phù thủy đen")
    res = chat.say("mình cao 1m6 nặng 50kg")
    assert "lấy size này luôn" in res.reply
    chat.say("ok")
    assert chat.state.slots["size"] == "M"
    assert chat.state.booking_step is BookingStep.COLLECT_PACKAGE
