from datetime import date

import pytest

from pipelines.policy_docs import (
    PLACEHOLDER,
    POLICY_DIR,
    RENDERERS,
    UnknownPlaceholder,
    collect_facts,
    load_templates,
    parse_template,
    problems,
    render,
)

EXPECTED_DOCS = {
    "tien_bao_dam_va_giu_lich",
    "goi_thue_va_lich_nhan_tra",
    "phi_tre_hu_hong_mat",
    "huy_va_doi_lich",
    "giao_nhan",
    "huong_dan_dat_thue",
    "faq",
}


@pytest.fixture(scope="module")
def templates():
    return load_templates(POLICY_DIR)


@pytest.fixture
def facts(fixture_provider):
    return collect_facts(fixture_provider, start=date(2026, 12, 1))


def test_all_planned_documents_exist(templates):
    assert {t.doc for t in templates} == EXPECTED_DOCS


def test_templates_pass_static_checks(templates):
    assert [p for t in templates for p in problems(t)] == []


def test_every_section_cites_decisions(templates):
    for t in templates:
        assert t.sections(), t.path.name
        assert set(t.sections()) == set(t.sources), t.path.name


def test_every_renderer_is_used_somewhere(templates):
    used = set().union(*(t.placeholders() for t in templates))
    assert used == set(RENDERERS)


def test_render_fills_every_placeholder(templates, facts):
    for t in templates:
        text = render(t, facts)
        assert not PLACEHOLDER.search(text), t.path.name
        assert "## Nguồn" not in text  # sources become metadata, not customer text
        assert facts.policy.version in text


def test_rendered_values_come_from_the_policy(templates, facts):
    by_doc = {t.doc: render(t, facts) for t in templates}
    hold = facts.policy.hold_minutes
    assert f"{hold} phút" in by_doc["goi_thue_va_lich_nhan_tra"]
    cancel = by_doc["huy_va_doi_lich"]
    for tier in facts.policy.cancellation.tiers:
        assert f"| {tier.fee_percent}% |" in cancel
    assert "giao tận nơi chưa mở" in by_doc["giao_nhan"]  # fixture: STORE only
    assert "09:00 đến 12:00" in by_doc["goi_thue_va_lich_nhan_tra"]


def test_digits_and_unknown_placeholders_are_caught(tmp_path, facts):
    bad = tmp_path / "bad.md"
    bad.write_text(
        "---\ndoc: bad\ntitle: Bad\nstatus: draft\n---\n\n## Phí\n\n"
        "Phí hủy là 30% nếu báo trước {{hold_minutes}} phút, {{khong_co}}.\n\n"
        "## Nguồn\n\n| Mục | Quyết định |\n|---|---|\n| Phí | D8 |\n",
        encoding="utf-8",
    )
    template = parse_template(bad)
    found = problems(template)
    assert any("digit" in p for p in found)
    assert any("khong_co" in p for p in found)
    with pytest.raises(UnknownPlaceholder):
        render(template, facts)
