"""Policy document templates (`data/policies/*.md`): parse, check and render.

Serving code (retrieval-service, orchestrator) renders templates with live
values; `pipelines/policy_docs.py` is the CLI around this module.

Stage 2, step 6 and Stage 6, step 1. Templates hold no numbers:
every policy value is a `{{placeholder}}` filled from the public API when the
documents are indexed, so a new policy version only needs re-indexing.

Template layout:
- front matter between `---` lines (`doc`, `title`, `status`);
- customer-facing sections (`## ...`);
- a final `## Nguồn` table mapping each section to decision codes (`Dxx`).
  It is kept out of the rendered text and becomes chunk metadata in Stage 6.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

from shared.clock import business_today
from shared.config import REPO_ROOT
from shared.money import format_money
from shared.webee.models import (
    FulfillmentOptions,
    LegMode,
    PublicPolicy,
    RentalPackage,
    ReservationTreatment,
    StoreCalendar,
)
from shared.webee.provider import MAX_CALENDAR_DAYS, CatalogProvider

POLICY_DIR = REPO_ROOT / "data" / "policies"
SOURCES_HEADING = "Nguồn"
PLACEHOLDER = re.compile(r"\{\{\s*([a-z_.]+)\s*\}\}")
DECISION = re.compile(r"\b[DT]\d{1,3}\b")


@dataclass
class PolicyTemplate:
    path: Path
    meta: dict[str, str]
    body: str  # without front matter and without the sources table
    sources: dict[str, list[str]]  # section heading -> decision codes
    sha256: str

    @property
    def doc(self) -> str:
        return self.meta.get("doc", self.path.stem)

    def sections(self) -> list[str]:
        return [m.group(1).strip() for m in re.finditer(r"^## (.+)$", self.body, re.MULTILINE)]

    def placeholders(self) -> set[str]:
        return set(PLACEHOLDER.findall(self.body))


@dataclass
class PolicyFacts:
    """Everything templates may mention, as read from the website."""

    policy: PublicPolicy
    packages: list[RentalPackage]
    calendar: StoreCalendar
    fulfillment: FulfillmentOptions
    values: dict[str, str] = field(default_factory=dict)


def parse_template(path: Path) -> PolicyTemplate:
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    text = raw
    if raw.startswith("---\n"):
        head, _, text = raw[4:].partition("\n---\n")
        for line in head.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                meta[key.strip()] = value.strip()
    body, sources = _split_sources(text)
    return PolicyTemplate(path, meta, body, sources, hashlib.sha256(raw.encode()).hexdigest())


def _split_sources(text: str) -> tuple[str, dict[str, list[str]]]:
    marker = re.search(rf"^## {SOURCES_HEADING}\s*$", text, re.MULTILINE)
    if not marker:
        return text, {}
    sources: dict[str, list[str]] = {}
    for line in text[marker.end() :].splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2 or set(cells[0]) <= {"-", ":"} or cells[0] == "Mục":
            continue
        sources[cells[0]] = DECISION.findall(cells[1])
    return text[: marker.start()].rstrip() + "\n", sources


def load_templates(folder: Path = POLICY_DIR) -> list[PolicyTemplate]:
    return [parse_template(p) for p in sorted(folder.glob("*.md")) if p.name != "README.md"]


# ---- values ------------------------------------------------------------------


def _duration(hours: int) -> str:
    if hours >= 48 and hours % 24 == 0:
        return f"{hours // 24} ngày"
    return f"{hours} giờ"


def _cancellation_table(policy: PublicPolicy) -> str:
    tiers = sorted(policy.cancellation.tiers, key=lambda t: t.min_notice_hours, reverse=True)
    rows = ["| Thời gian báo trước đến ngày nhận | Phí hủy (tính trên tiền thuê) |", "|---|---|"]
    for i, tier in enumerate(tiers):
        if i == 0:
            when = f"Từ {_duration(tier.min_notice_hours)} trở lên"
        elif tier.min_notice_hours == 0:
            when = f"Dưới {_duration(tiers[i - 1].min_notice_hours)}, kể cả sau giờ nhận"
        else:
            upper = _duration(tiers[i - 1].min_notice_hours)
            when = f"Từ {_duration(tier.min_notice_hours)} đến dưới {upper}"
        rows.append(f"| {when} | {tier.fee_percent}% |")
    return "\n".join(rows)


def _late_fee_table(policy: PublicPolicy) -> str:
    rule = policy.late_fee
    tiers = sorted(rule.tiers, key=lambda t: t.up_to_hours)
    rows = ["| Trả trễ | Phí (trên giá thuê một ngày của món) |", "|---|---|"]
    lower = f"{rule.grace_minutes} phút"
    for tier in tiers:
        rows.append(f"| Trên {lower} đến {_duration(tier.up_to_hours)} | {tier.percent}% |")
        lower = _duration(tier.up_to_hours)
    rows.append(
        f"| Trên {lower} | thêm {rule.extra_percent}% cho mỗi {_duration(rule.extra_period_hours)}"
        " hoặc phần lẻ |"
    )
    return "\n".join(rows)


def _reservation_summary(policy: PublicPolicy) -> str:
    rule = policy.reservation
    if rule.kind == "NONE":
        return "cửa hàng hiện không thu tiền giữ lịch"
    if rule.kind == "FIXED" and rule.amount is not None:
        return f"tiền giữ lịch là {format_money(rule.amount)} mỗi đơn"
    return f"tiền giữ lịch bằng {rule.rent_percent}% tiền thuê, làm tròn lên tới đồng"


def _reservation_treatment(policy: PublicPolicy) -> str:
    if policy.reservation.treatment is ReservationTreatment.APPLIED_TO_RENT:
        return "khoản này được trừ vào tiền thuê khi bạn nhận đồ"
    return "khoản này được hoàn lại sau khi bạn trả đồ"


def _slots(calendar: StoreCalendar) -> str:
    labels: list[str] = []
    for day in calendar.days:
        for slot in day.slots:
            if slot.label not in labels:
                labels.append(slot.label)
    return "; ".join(labels) if labels else "chưa có khung giờ nào được mở"


def _delivery_status(fulfillment: FulfillmentOptions) -> str:
    out = LegMode.COURIER in fulfillment.outbound
    back = LegMode.COURIER in fulfillment.return_
    if out and back:
        return "Cửa hàng có giao tận nơi và có shipper đến lấy đồ trả, trong các khu vực bên dưới."
    if out:
        return "Cửa hàng có giao tận nơi trong các khu vực bên dưới; đồ trả mang đến quầy."
    if back:
        return (
            "Bạn nhận đồ tại quầy; cửa hàng có shipper đến lấy đồ trả trong các khu vực bên dưới."
        )
    return "Hiện cửa hàng chỉ nhận và trả đồ tại quầy; giao tận nơi chưa mở."


def _delivery_zones(fulfillment: FulfillmentOptions) -> str:
    if not fulfillment.zones:
        return "Chưa có khu vực giao nhận nào đang phục vụ."
    rows = ["| Khu vực | Phường | Phí giao | Phí lấy trả | Phí giao lại |", "|---|---|---|---|---|"]
    for z in fulfillment.zones:
        wards = ", ".join(w.name for w in z.wards)
        rows.append(
            f"| {z.name} | {wards} | {format_money(z.outbound_fee)} | "
            f"{format_money(z.return_fee)} | {format_money(z.redelivery_fee)} |"
        )
    return "\n".join(rows)


def _packages(packages: list[RentalPackage]) -> str:
    active = sorted(
        (p for p in packages if p.status.value == "ACTIVE"), key=lambda p: p.duration_hours
    )
    return ", ".join(f"{p.label} ({p.duration_hours} giờ)" for p in active) or "chưa có gói nào"


RENDERERS: dict[str, Callable[[PolicyFacts], str]] = {
    "hold_minutes": lambda f: str(f.policy.hold_minutes),
    "max_unpaid_holds": lambda f: str(f.policy.max_unpaid_holds),
    "reservation.summary": lambda f: _reservation_summary(f.policy),
    "reservation.treatment": lambda f: _reservation_treatment(f.policy),
    "cancellation.tiers": lambda f: _cancellation_table(f.policy),
    "cancellation.no_show_after_hours": lambda f: str(f.policy.cancellation.no_show_after_hours),
    "cancellation.no_show_fee_percent": lambda f: str(f.policy.cancellation.no_show_fee_percent),
    "late_fee.grace_minutes": lambda f: str(f.policy.late_fee.grace_minutes),
    "late_fee.tiers": lambda f: _late_fee_table(f.policy),
    "loss_verification_hours": lambda f: str(f.policy.loss_verification_hours),
    "reschedule_cutoff_hours": lambda f: str(f.policy.reschedule_cutoff_hours),
    "modification_cutoff_hours": lambda f: str(f.policy.modification_cutoff_hours),
    "packages.list": lambda f: _packages(f.packages),
    "store.slots": lambda f: _slots(f.calendar),
    "delivery.status": lambda f: _delivery_status(f.fulfillment),
    "delivery.zones": lambda f: _delivery_zones(f.fulfillment),
}


class UnknownPlaceholder(KeyError):
    pass


def render(template: PolicyTemplate, facts: PolicyFacts) -> str:
    def fill(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in RENDERERS:
            raise UnknownPlaceholder(f"{template.path.name}: unknown placeholder {{{{{name}}}}}")
        return RENDERERS[name](facts)

    title = template.meta.get("title", template.doc)
    header = f"# {title}\n\n_Phiên bản chính sách: {facts.policy.version}_\n\n"
    return header + PLACEHOLDER.sub(fill, template.body).strip() + "\n"


def collect_facts(provider: CatalogProvider, start=None) -> PolicyFacts:
    start = start or business_today()
    end = start + timedelta(days=MAX_CALENDAR_DAYS - 1)
    return PolicyFacts(
        policy=provider.public_policy(),
        packages=provider.packages(),
        calendar=provider.store_calendar(from_=start, to=end),
        fulfillment=provider.fulfillment_options(),
    )


def problems(template: PolicyTemplate) -> list[str]:
    """Static checks: metadata, source table coverage, no hard-coded numbers."""
    found: list[str] = []
    name = template.path.name
    for key in ("doc", "title", "status"):
        if key not in template.meta:
            found.append(f"{name}: front matter lacks '{key}'")
    for section in template.sections():
        if section not in template.sources:
            found.append(f"{name}: section '{section}' missing from the {SOURCES_HEADING} table")
    for section, codes in template.sources.items():
        if section not in template.sections():
            found.append(f"{name}: {SOURCES_HEADING} row '{section}' matches no section")
        if not codes and section != "Câu hỏi thường gặp":
            found.append(f"{name}: {SOURCES_HEADING} row '{section}' has no Dxx code")
    prose = PLACEHOLDER.sub("", template.body)
    for lineno, line in enumerate(prose.splitlines(), start=1):
        if re.search(r"\d", DECISION.sub("", line)):
            found.append(f"{name}:{lineno}: digit in template text (use a placeholder): {line!r}")
    for placeholder in sorted(template.placeholders() - RENDERERS.keys()):
        found.append(f"{name}: unknown placeholder {{{{{placeholder}}}}}")
    return found
