"""Create real bookings on the LOCAL website stack to get "sold out on day X" cases.

Stage 2, step 3. This is a development tool, not chatbot code: the
chatbot itself never creates bookings. It refuses any host other than
localhost and needs `--yes`.

1. A test customer books one item variant (quantity 1 per booking) on one
   pickup date until `POST /availability` reports a shortage. A test staff
   account records the reservation deposit (`POST /bookings/{id}/payments`) so
   each hold is confirmed and stops counting toward `max_unpaid_holds` (D35).
2. The customer then places unpaid bookings on another variant until the
   website answers `409 rentals.too_many_unpaid_holds`; that response is saved
   as a fixture and those holds are cancelled (free, D26).

Accounts come from `WEBEE_SEED_CUSTOMER_EMAIL/_PASSWORD` and
`WEBEE_SEED_STAFF_EMAIL/_PASSWORD` (local test accounts only; the staff
account needs `payment.record` and no MFA). Output: `data/raw/seed_<date>.json`,
used by `pipelines.record_fixtures --seed-file`.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse

import typer

from pipelines.fixture_store import read_json, write_case, write_json
from pipelines.record_fixtures import booking, find_schedule
from shared.clock import business_today
from shared.config import REPO_ROOT, get_settings
from shared.webee.client import WebeeClient
from shared.webee.errors import TOO_MANY_UNPAID_HOLDS, WebeeApiError

app = typer.Typer(add_completion=False, help=__doc__)

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
MAX_BOOKINGS = 40  # safety stop for the exhaustion loop


class SeedError(RuntimeError):
    pass


def require_local(base_url: str) -> None:
    host = urlparse(base_url).hostname or ""
    if host not in LOCAL_HOSTS:
        raise SeedError(f"refusing to write bookings to {host!r}: local stack only")


def login(client: WebeeClient, email_var: str, password_var: str) -> None:
    email, password = os.environ.get(email_var), os.environ.get(password_var)
    if not email or not password:
        raise SeedError(f"set {email_var} and {password_var} (local test account)")
    res = client.post_json("/auth/login", {"email": email, "password": password}, retry=False)
    if not isinstance(res, dict) or res.get("status") != "authenticated":
        raise SeedError(f"{email_var}: login needs MFA or failed; use a test account without MFA")


def place(customer: WebeeClient, request: dict) -> dict:
    body = {**request, "request_key": f"seed-{uuid.uuid4()}"}
    return customer.post_json("/bookings", body, retry=False)


def pay_reservation(staff: WebeeClient, detail: dict) -> None:
    amount = detail["finance"]["reservation_deposit"]
    if amount["amount"] <= 0:
        return
    staff.post_json(
        f"/bookings/{detail['id']}/payments",
        {
            "idempotency_key": f"seed-{uuid.uuid4()}",
            "method": "CASH",
            "portions": [{"bucket": "RESERVATION", "amount": amount}],
        },
        retry=False,
    )


def active_item_variants(details: list[dict], package_id: str) -> list[tuple[dict, dict]]:
    out = []
    for d in details:
        if d["kind"] == "ITEM" and any(p["package"]["id"] == package_id for p in d["prices"]):
            out.extend((d, v) for v in d["variants"] if v["status"] == "ACTIVE")
    return out


def exhaust(customer: WebeeClient, staff: WebeeClient, request: dict) -> list[str]:
    codes: list[str] = []
    for _ in range(MAX_BOOKINGS):
        if not customer.post_json("/availability", request)["available"]:
            return codes
        detail = place(customer, request)
        pay_reservation(staff, detail)
        codes.append(detail["code"])
    raise SeedError(f"still available after {MAX_BOOKINGS} bookings; check the request")


def provoke_unpaid_limit(
    customer: WebeeClient, request: dict, fixtures_dir: Path
) -> dict[str, Any]:
    held: list[str] = []
    try:
        for _ in range(MAX_BOOKINGS):
            body = {**request, "request_key": f"seed-{uuid.uuid4()}"}
            try:
                held.append(customer.post_json("/bookings", body, retry=False)["id"])
            except WebeeApiError as exc:
                if exc.code != TOO_MANY_UNPAID_HOLDS:
                    raise
                error = {"code": exc.code, "message": exc.message}
                response = {"error": error, "request_id": exc.request_id}
                write_case(
                    fixtures_dir / "bookings", "too_many_unpaid_holds", body, exc.status, response
                )
                return {"unpaid_holds_before_409": len(held)}
        raise SeedError("never reached max_unpaid_holds")
    finally:
        for booking_id in held:
            customer.post_json(
                f"/bookings/{booking_id}/cancel",
                {"reason": "CUSTOMER_REQUEST", "note": "seed_bookings cleanup"},
                retry=False,
            )


@app.command()
def main(
    catalog: Annotated[Path, typer.Option(help="data/raw/catalog_<date>.json")],
    yes: Annotated[bool, typer.Option("--yes", help="confirm writing to the local stack")] = False,
    base_url: Annotated[str | None, typer.Option(help="default: WEBEE_API_BASE_URL")] = None,
    out_dir: Annotated[Path, typer.Option()] = REPO_ROOT / "data" / "raw",
    fixtures_dir: Annotated[Path, typer.Option()] = REPO_ROOT / "data" / "fixtures" / "recorded",
) -> None:
    settings = get_settings()
    url = base_url or settings.webee_api_base_url
    require_local(url)
    if not yes:
        raise typer.BadParameter("this creates bookings on the local stack; pass --yes")

    snapshot = read_json(catalog)
    package = min(
        (p for p in snapshot["packages"] if p["status"] == "ACTIVE"),
        key=lambda p: p["duration_hours"],
    )
    schedule = find_schedule(snapshot["calendar"], package["duration_hours"])
    variants = active_item_variants(snapshot["details"], package["id"])
    if schedule is None or len(variants) < 2:
        raise SeedError("catalog export has no usable schedule or fewer than 2 item variants")

    def line(pair: tuple[dict, dict]) -> dict:
        offering, variant = pair
        return {
            "kind": "ITEM",
            "offering_id": offering["id"],
            "variant_id": variant["id"],
            "quantity": 1,
        }

    exhaust_request = booking(package["id"], schedule, [line(variants[0])])
    limit_request = booking(package["id"], schedule, [line(variants[1])])
    timeout = settings.webee_timeout_seconds
    with WebeeClient(url, timeout=timeout) as customer, WebeeClient(url, timeout=timeout) as staff:
        login(customer, "WEBEE_SEED_CUSTOMER_EMAIL", "WEBEE_SEED_CUSTOMER_PASSWORD")
        login(staff, "WEBEE_SEED_STAFF_EMAIL", "WEBEE_SEED_STAFF_PASSWORD")
        codes = exhaust(customer, staff, exhaust_request)
        limit = provoke_unpaid_limit(customer, limit_request, fixtures_dir)

    result = {
        "business_date": business_today().isoformat(),
        "policy_version": snapshot["meta"]["policy_version"],
        "exhausted": {"request": exhaust_request, "bookings": codes},
        **limit,
    }
    path = write_json(out_dir / f"seed_{result['business_date']}.json", result)
    typer.echo(f"{len(codes)} paid bookings exhaust the variant; wrote {path}")


if __name__ == "__main__":
    app()
