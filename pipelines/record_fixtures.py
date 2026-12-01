"""Record `POST /availability` and `POST /quotes` fixtures from the local stack.

Stage 2, step 4. Builds requests from a catalog export (so ids,
packages, dates and slots are real), sends them to the website and stores
request + status + response: availability enough/short, quote with/without a
coupon, and `400` errors (slot, closed day, return outside slots, coupon,
delivery area). `409 rentals.too_many_unpaid_holds` comes from
`pipelines.seed_bookings`, since only `POST /bookings` returns it.

    python -m pipelines.record_fixtures --catalog data/raw/catalog_2026-11-30.json
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Any

import typer

from pipelines.fixture_store import read_json, write_case
from shared.config import REPO_ROOT, get_settings
from shared.webee.client import WebeeClient
from shared.webee.errors import WebeeApiError

app = typer.Typer(add_completion=False, help=__doc__)

UNKNOWN_SLOT = "khong-co-slot-nay"
UNKNOWN_COUPON = "KHONG-TON-TAI-0000"
# Clearly fake address used only to provoke `delivery.out_of_service_area`.
FAKE_ADDRESS = {
    "recipient_name": "Khach Test",
    "phone": "0000000000",
    "line": "Dia chi test",
    "ward_code": "ward-khong-ton-tai",
}


@dataclass(frozen=True)
class Schedule:
    pickup_date: date
    slot_id: str


def _days(calendar: dict) -> dict[date, dict]:
    return {date.fromisoformat(d["date"]): d for d in calendar["days"]}


def _due_day(pickup: date, duration_hours: int) -> date | None:
    if duration_hours % 24:
        return None  # only whole-day packages map to the same slot id on another day
    return pickup + timedelta(days=duration_hours // 24)


def find_schedule(calendar: dict, duration_hours: int) -> Schedule | None:
    """First pickup (open day, slot) whose due time lands on the same slot of an open day."""
    days = _days(calendar)
    min_date = date.fromisoformat(calendar["min_date"])
    for day in sorted(days):
        info = days[day]
        if day < min_date or not info["open"]:
            continue
        due = _due_day(day, duration_hours)
        due_info = days.get(due) if due else None
        if not due_info or not due_info["open"]:
            continue
        due_slots = {s["id"] for s in due_info["slots"]}
        for slot in info["slots"]:
            if slot["id"] in due_slots:
                return Schedule(day, slot["id"])
    return None


def find_closed_return(calendar: dict, duration_hours: int) -> Schedule | None:
    """Open pickup whose due day is closed: the website answers `return_outside_slots`."""
    days = _days(calendar)
    min_date = date.fromisoformat(calendar["min_date"])
    for day in sorted(days):
        info = days[day]
        due = _due_day(day, duration_hours)
        if day < min_date or not info["open"] or not info["slots"] or due not in days:
            continue
        if not days[due]["open"]:
            return Schedule(day, info["slots"][0]["id"])
    return None


def find_closed_day(calendar: dict) -> date | None:
    min_date = date.fromisoformat(calendar["min_date"])
    for d in calendar["days"]:
        day = date.fromisoformat(d["date"])
        if day >= min_date and not d["open"]:
            return day
    return None


def item_line(details: list[dict], package_id: str) -> dict | None:
    for d in details:
        if d["kind"] != "ITEM" or not any(p["package"]["id"] == package_id for p in d["prices"]):
            continue
        for v in d["variants"]:
            if v["status"] == "ACTIVE":
                return {
                    "kind": "ITEM",
                    "offering_id": d["id"],
                    "variant_id": v["id"],
                    "quantity": 1,
                }
    return None


def bundle_line(details: list[dict], package_id: str) -> dict | None:
    for d in details:
        if d["kind"] != "BUNDLE" or not any(p["package"]["id"] == package_id for p in d["prices"]):
            continue
        selections = {}
        for comp in d["components"]:
            active = [o for o in comp["options"] if o["status"] == "ACTIVE"]
            if not active:
                break
            selections[comp["key"]] = active[0]["id"]
        else:
            return {
                "kind": "BUNDLE",
                "offering_id": d["id"],
                "selections": selections,
                "quantity": 1,
            }
    return None


def booking(package_id: str, schedule: Schedule, lines: list[dict], **extra: Any) -> dict:
    body = {
        "package_id": package_id,
        "pickup_date": schedule.pickup_date.isoformat(),
        "slot_id": schedule.slot_id,
        "outbound": "STORE",
        "return": "STORE",
        "lines": lines,
    }
    body.update({k: v for k, v in extra.items() if v is not None})
    return body


def build_scenarios(
    snapshot: dict, *, coupon: str | None = None, seed: dict | None = None
) -> list[tuple[str, str, dict]]:
    """(folder, name, request) for every scenario the snapshot allows."""
    calendar = snapshot["calendar"]
    details = snapshot["details"]
    packages = sorted(
        (p for p in snapshot["packages"] if p["status"] == "ACTIVE"),
        key=lambda p: p["duration_hours"],
    )
    out: list[tuple[str, str, dict]] = []
    for pkg in packages:
        sched = find_schedule(calendar, pkg["duration_hours"])
        if sched is None:
            continue
        item = item_line(details, pkg["id"])
        bundle = bundle_line(details, pkg["id"])
        code = pkg["code"].lower()
        if item:
            req = booking(pkg["id"], sched, [item])
            out.append(("availability", f"item_{code}_ok", req))
            out.append(("quotes", f"item_{code}", req))
        if bundle:
            req = booking(pkg["id"], sched, [bundle])
            out.append(("availability", f"bundle_{code}_ok", req))
            out.append(("quotes", f"bundle_{code}", req))
        if item and pkg is packages[0]:
            bad_slot = Schedule(sched.pickup_date, UNKNOWN_SLOT)
            out.append(("quotes", "slot_not_found", booking(pkg["id"], bad_slot, [item])))
            out.append(
                (
                    "quotes",
                    "coupon_not_found",
                    booking(pkg["id"], sched, [item], coupon_code=UNKNOWN_COUPON),
                )
            )
            if coupon:
                out.append(
                    ("quotes", "coupon_ok", booking(pkg["id"], sched, [item], coupon_code=coupon))
                )
            closed = find_closed_day(calendar)
            if closed:
                closed_sched = Schedule(closed, sched.slot_id)
                out.append(("availability", "closed_day", booking(pkg["id"], closed_sched, [item])))
            ret = find_closed_return(calendar, pkg["duration_hours"])
            if ret:
                out.append(("quotes", "return_outside_slots", booking(pkg["id"], ret, [item])))
            if "COURIER" in snapshot["fulfillment_options"]["outbound"]:
                req = booking(pkg["id"], sched, [item], address=FAKE_ADDRESS)
                req["outbound"] = "COURIER"
                out.append(("quotes", "out_of_service_area", req))
    if seed and seed.get("exhausted"):
        out.append(("availability", "short", seed["exhausted"]["request"]))
    return out


@app.command()
def main(
    catalog: Annotated[Path, typer.Option(help="data/raw/catalog_<date>.json")],
    fixtures_dir: Annotated[Path, typer.Option()] = REPO_ROOT / "data" / "fixtures" / "recorded",
    base_url: Annotated[str | None, typer.Option(help="default: WEBEE_API_BASE_URL")] = None,
    coupon: Annotated[str | None, typer.Option(help="a valid coupon on the local stack")] = None,
    seed_file: Annotated[
        Path | None, typer.Option(help="output of pipelines.seed_bookings")
    ] = None,
) -> None:
    snapshot = read_json(catalog)
    seed = read_json(seed_file) if seed_file else None
    scenarios = build_scenarios(snapshot, coupon=coupon, seed=seed)
    settings = get_settings()
    with WebeeClient(
        base_url or settings.webee_api_base_url, timeout=settings.webee_timeout_seconds
    ) as client:
        for folder, name, request in scenarios:
            path = "/availability" if folder == "availability" else "/quotes"
            try:
                status, body = 200, client.post_json(path, request)
            except WebeeApiError as exc:
                status = exc.status
                error = {"code": exc.code, "message": exc.message}
                if exc.fields:
                    error["fields"] = [f.model_dump() for f in exc.fields]
                body = {"error": error, "request_id": exc.request_id}
            write_case(fixtures_dir / folder, name, request, status, body)
            typer.echo(f"{folder}/{name}: {status}")
    if not seed:
        typer.echo("no --seed-file: skipped the 'short' availability case (run seed_bookings)")


if __name__ == "__main__":
    app()
