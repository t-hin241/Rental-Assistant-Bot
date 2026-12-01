"""Stage 3: BIO labelling, generation, cleaning, split, paraphrase checks, dialogs."""

import json
import random
from collections import Counter

import pytest

from pipelines.dialog.build import Scenarios, build_provider, run_dialog, trim_for_training
from pipelines.export_catalog import Exporter, slot_values
from pipelines.nlu.augment import Noise, apply_literal, teencode
from pipelines.nlu.build import clean, generate, load_handwritten, skeleton, split
from pipelines.nlu.sample import Sample, SampleBuilder, parse_markup
from pipelines.paraphrase import align, run_shards
from services.orchestrator.chatlog import MemoryChatLogSink
from services.orchestrator.engine import Orchestrator
from shared.scope import Intent, Slot
from tests.test_orchestrator import CLOCK
from tests.test_stage2_pipelines import fake_website


@pytest.fixture(scope="module")
def snapshot():
    snap = Exporter(fake_website(), clock=CLOCK).run()
    snap["slot_values"] = slot_values(snap)
    return snap


def test_bio_tags_follow_slot_spans():
    s = parse_markup(
        "mình cao [1m62](chieu_cao_cm) nặng [48 kg](can_nang_kg) thì size gì", Intent.TU_VAN_SIZE
    )
    tokens, tags = s.tokens_and_tags()
    assert list(zip(tokens, tags, strict=True))[2:6] == [
        ("1m62", "B-chieu_cao_cm"),
        ("nặng", "O"),
        ("48", "B-can_nang_kg"),
        ("kg", "I-can_nang_kg"),
    ]


def test_dates_with_punctuation_get_inside_tags():
    s = parse_markup("nhận [20/12](ngay_nhan) nhé", Intent.KIEM_TRA_CON_HANG)
    assert s.tokens_and_tags() == (
        ["nhận", "20", "/", "12", "nhé"],
        ["O", "B-ngay_nhan", "I-ngay_nhan", "I-ngay_nhan", "O"],
    )


def test_builder_collapses_spaces_and_keeps_spans():
    s = (
        SampleBuilder()
        .text("  shop ơi  ")
        .slot(Slot.SIZE, " M ")
        .text("  nhé ")
        .build(Intent.TIM_MAU)
    )
    assert s.text == "shop ơi M nhé"
    assert s.text[s.spans[0].start : s.spans[0].end] == "M"


def test_sample_json_round_trip():
    s = parse_markup("còn [2B](ten_mau) không", Intent.KIEM_TRA_CON_HANG)
    again = Sample.from_json(s.to_json())
    assert again.text == s.text and again.spans == s.spans


def test_noise_keeps_meaning_markers():
    rng = random.Random(1)
    assert teencode("không được", random.Random(0), rate=1.0) != "không được"
    folded = apply_literal("Áo đẹp không", Noise(fold=True), rng)
    assert folded == "ao dep khong"


def test_generation_uses_catalog_values_and_valid_spans(snapshot):
    samples = generate(snapshot, per_intent=30, seed=3)
    assert Counter(s.intent for s in samples) == {i: 30 for i in Intent}
    for s in samples:
        for span in s.spans:
            assert s.text[span.start : span.end] == span.text
    names = {s.text.lower() for s in samples}
    assert any("luffy" in t or "lolita" in t or "áo choàng" in t or "ao choang" in t for t in names)


def test_generation_is_reproducible(snapshot):
    a = [s.text for s in generate(snapshot, per_intent=10, seed=5)]
    b = [s.text for s in generate(snapshot, per_intent=10, seed=5)]
    assert a == b


def test_clean_drops_duplicates_and_caps_templates():
    a = parse_markup("giá [Luffy](ten_mau) bao nhiêu", Intent.HOI_GIA_THUE)
    dup = parse_markup("Giá [Luffy](ten_mau) bao nhiêu?", Intent.HOI_GIA_THUE)
    others = [
        parse_markup(f"giá [Mẫu {i}](ten_mau) bao nhiêu", Intent.HOI_GIA_THUE) for i in range(6)
    ]
    kept, stats = clean([a, dup, *others], max_per_skeleton=4)
    assert stats["exact_duplicate"] == 1
    assert stats["near_duplicate"] == 3  # same skeleton "gia <ten_mau> bao nhieu"
    assert skeleton(a) == "gia <ten_mau> bao nhieu"
    assert len(kept) == 4


def test_split_is_stratified_and_deterministic(snapshot):
    samples = generate(snapshot, per_intent=40, seed=3)
    parts = split(samples, seed=9)
    assert {k: len(v) for k, v in parts.items()} == {"train": 448, "val": 56, "test": 56}
    for part in parts.values():
        counts = Counter(s.intent for s in part)
        assert len(set(counts.values())) == 1  # same count per intent
    again = split(samples, seed=9)
    assert [s.text for s in again["test"]] == [s.text for s in parts["test"]]


def test_handwritten_test_set_parses():
    rows = load_handwritten()
    assert len(rows) >= 140
    assert {r.intent for r in rows} == set(Intent)
    assert all(r.source == "handwritten" for r in rows)


def test_paraphrase_must_keep_slot_values():
    s = parse_markup("giá [Luffy](ten_mau) thuê [3 ngày](so_ngay) bao nhiêu", Intent.HOI_GIA_THUE)
    good = align(s, "cho hỏi thuê Luffy 3 ngày hết bao nhiêu tiền")
    assert good is not None and good.source == "paraphrase"
    assert [good.text[x.start : x.end] for x in good.spans] == ["Luffy", "3 ngày"]
    assert align(s, "cho hỏi thuê Luffy ba ngày hết bao nhiêu") is None  # value changed
    assert align(s, "Luffy Luffy 3 ngày giá sao") is None  # repeated
    assert align(s, s.text) is None  # not a paraphrase


def test_paraphrase_shards_skip_done_and_stop_at_deadline(tmp_path):
    samples = [
        parse_markup(f"giá [Mẫu {i}](ten_mau) bao nhiêu", Intent.HOI_GIA_THUE) for i in range(5)
    ]
    calls = []

    def gen(prompts):
        calls.append(len(prompts))
        return [p.split("Câu: ")[1].replace("giá", "cho hỏi giá") for p in prompts]

    stats = run_shards(samples, tmp_path, gen, shard_size=2, stop=lambda: False)
    assert stats["shards_done"] == 3 and stats["kept"] == 5
    stats = run_shards(samples, tmp_path, gen, shard_size=2, stop=lambda: False)
    assert stats["shards_skipped"] == 3 and calls == [2, 2, 1]
    (tmp_path / "shard-00002.jsonl").unlink()
    stats = run_shards(samples, tmp_path, gen, shard_size=2, stop=lambda: True)
    assert stats["stopped"] == 1 and not (tmp_path / "shard-00002.jsonl").exists()


def test_dialog_builder_refuses_synthetic_fixtures():
    from pathlib import Path

    import typer

    with pytest.raises(typer.BadParameter):
        build_provider(Path("data/fixtures/synthetic"), None)


def test_dialog_turns_carry_real_tool_results(fixture_provider, snapshot):
    from services.orchestrator.factory import keyword_policy_search

    bot = Orchestrator(
        fixture_provider,
        policy_search=keyword_policy_search(fixture_provider, require_approved=False, clock=CLOCK),
        chatlog=MemoryChatLogSink(),
        clock=CLOCK,
    )
    samples = run_dialog(
        bot,
        ["mình muốn đặt áo choàng phù thủy đen size M gói 3 ngày nhận 20/12 buổi sáng", "ok"],
    )
    assert samples is not None and len(samples) == 2
    quote_turn = samples[0]["messages"]
    tool_names = [m["name"] for m in quote_turn if m["role"] == "tool"]
    assert tool_names[-2:] == ["check_availability", "get_quote"]
    quote = json.loads(next(m["content"] for m in quote_turn if m.get("name") == "get_quote"))
    assert quote["reservation_deposit"]["amount"] == 105000
    handoff = samples[1]["messages"]
    assert handoff[1]["role"] == "user" and handoff[2]["role"] == "assistant"  # history as text
    prepared = json.loads(next(m["content"] for m in handoff if m.get("name") == "prepare_booking"))
    assert prepared == {
        "prepared": True,
        "hold_minutes": 15,
        "due_to_confirm": {"amount": 105000, "currency": "VND"},
        "policy_version": "demo-2026-11-02",
    }
    assert samples[1]["prefill"] is True


def test_trim_keeps_ids_needed_for_next_calls():
    offering = {
        "kind": "ITEM",
        "id": "x",
        "slug": "long-slug",
        "name": "n",
        "variants": [{"id": "v"}],
        "prices": [
            {
                "package_id": "p",
                "label": "1 ngày",
                "duration_hours": 24,
                "price": {"amount": 1, "currency": "VND"},
            }
        ],
    }
    trimmed = trim_for_training("get_offering", offering)
    assert "slug" not in trimmed and trimmed["variants"] == [{"id": "v"}]
    assert trimmed["prices"][0] == {
        "package_id": "p",
        "label": "1 ngày",
        "price": {"amount": 1, "currency": "VND"},
    }


def test_scenarios_only_use_unambiguous_names(snapshot):
    from services.orchestrator.engine import build_gazetteer
    from shared.webee.provider import FixtureCatalogProvider
    from tests.conftest import SYNTHETIC

    gaz = build_gazetteer(FixtureCatalogProvider(SYNTHETIC))
    sc = Scenarios(snapshot, gaz, random.Random(1))
    for _, names, _ in sc.offerings:
        for name in names:
            assert len(gaz.find(name)[1]) == 1
