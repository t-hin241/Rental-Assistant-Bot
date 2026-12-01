"""Export the catalog, store calendar and public policy from the website API.

Stage 2, step 2. Reads only public `/api/v1` endpoints (never the
website DB) and writes `data/raw/catalog_<business date>.json`, the source of
slot values for Stage 3. With `--fixtures-dir`, also records the raw responses
in the layout `FixtureCatalogProvider` reads.

    python -m pipelines.export_catalog --base-url http://localhost:3000/api/v1
"""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any

import typer

from pipelines.fixture_store import write_json
from shared.clock import Clock, business_today, system_clock
from shared.config import REPO_ROOT, get_settings
from shared.webee.client import WebeeClient
from shared.webee.contract import find_unknown_fields
from shared.webee.models import (
    Category,
    FulfillmentOptions,
    OfferingDetail,
    OfferingPage,
    PublicPolicy,
    RentalPackage,
    StoreCalendar,
    StoreInfo,
)
from shared.webee.provider import MAX_CALENDAR_DAYS, MAX_PAGE_SIZE

app = typer.Typer(add_completion=False, help=__doc__)


class Exporter:
    """Collects every public read the chatbot depends on, validating each response."""

    def __init__(self, client: WebeeClient, *, delay_seconds: float = 0.0, clock: Clock) -> None:
        self.client = client
        self.delay = delay_seconds
        self.clock = clock
        self.contract_warnings: list[str] = []

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        if self.delay:
            time.sleep(self.delay)
        return self.client.get_json(path, params)

    def _check(self, model, data: Any, source: str) -> None:
        if isinstance(data, list):
            for i, item in enumerate(data):
                self._check(model, item, f"{source}[{i}]")
            return
        model.model_validate(data)  # raises on a breaking change
        for path in find_unknown_fields(model, data):
            self.contract_warnings.append(f"{source}: unknown field {path}")

    def offerings_all(self) -> dict[str, Any]:
        items: list[dict] = []
        facets: dict = {"sizes": [], "colors": []}
        page = 1
        while True:
            data = self._get("/catalog/offerings", {"page": page, "page_size": MAX_PAGE_SIZE})
            self._check(OfferingPage, data, f"offerings page {page}")
            if page == 1:
                facets = data["facets"]
            items.extend(data["items"])
            if not data["items"] or len(items) >= data["total"]:
                return {
                    "items": items,
                    "page": 1,
                    "page_size": len(items),
                    "total": len(items),
                    "facets": facets,
                }
            page += 1

    def detail(self, kind: str, slug: str) -> dict:
        data = self._get(f"/catalog/offerings/{kind}/{slug}")
        self._check(OfferingDetail, data, f"offering {kind}/{slug}")
        return data

    def run(self, *, max_details: int | None = None) -> dict[str, Any]:
        today = business_today(self.clock)
        to = today + timedelta(days=MAX_CALENDAR_DAYS - 1)
        cal_params = {"from": today.isoformat(), "to": to.isoformat()}

        categories = self._get("/catalog/categories")
        self._check(Category, categories, "categories")
        packages = self._get("/catalog/packages")
        self._check(RentalPackage, packages, "packages")
        offerings = self.offerings_all()
        cards = offerings["items"][:max_details] if max_details else offerings["items"]
        details = [self.detail(c["kind"], c["slug"]) for c in cards]
        store_info = self._get("/store/info")
        self._check(StoreInfo, store_info, "store_info")
        calendar = self._get("/store/calendar", {**cal_params, "outbound": "STORE"})
        self._check(StoreCalendar, calendar, "calendar")
        calendar_courier = self._get("/store/calendar", {**cal_params, "outbound": "COURIER"})
        self._check(StoreCalendar, calendar_courier, "calendar_courier")
        fulfillment = self._get("/store/fulfillment-options")
        self._check(FulfillmentOptions, fulfillment, "fulfillment_options")
        policy = self._get("/policies/public")
        self._check(PublicPolicy, policy, "policy")

        return {
            "meta": {
                "exported_at": self.clock().isoformat(),
                "business_date": today.isoformat(),
                "policy_version": policy["version"],
                "counts": {
                    "categories": len(categories),
                    "packages": len(packages),
                    "offerings": len(offerings["items"]),
                    "details": len(details),
                },
                "contract_warnings": self.contract_warnings,
                "note": "Catalog demo (data_scrape): prices, deposits and stock are demo "
                "assumptions, not the store's numbers.",
            },
            "categories": categories,
            "packages": packages,
            "offerings": offerings,
            "details": details,
            "store_info": store_info,
            "calendar": calendar,
            "calendar_courier": calendar_courier,
            "fulfillment_options": fulfillment,
            "policy": policy,
        }


def slot_values(snapshot: dict[str, Any]) -> dict[str, list[str]]:
    """Distinct values Stage 3 fills templates with (names, sizes, packages, wards...)."""
    details = snapshot["details"]
    sizes = {v["size"] for d in details for v in d["variants"] if v["status"] == "ACTIVE"}
    sizes |= {
        o["size"]
        for d in details
        for c in d["components"]
        for o in c["options"]
        if o["status"] == "ACTIVE"
    }
    wards = {w["name"] for z in snapshot["fulfillment_options"]["zones"] for w in z["wards"]}
    return {
        "ten_mau": sorted({d["name"] for d in details}),
        "danh_muc": sorted({c["name"] for c in snapshot["categories"]}),
        "size": sorted(sizes),
        "mau_sac": sorted(set(snapshot["offerings"]["facets"]["colors"])),
        "goi_thue": sorted({p["label"] for p in snapshot["packages"] if p["status"] == "ACTIVE"}),
        "phuong": sorted(wards),
    }


def record_catalog_fixtures(snapshot: dict[str, Any], fixtures_dir: Path, limit: int) -> int:
    """Write a self-consistent subset (cards whose details are recorded too)."""
    details = _diverse(snapshot["details"], limit)
    keep = {(d["kind"], d["slug"]) for d in details}
    cards = [c for c in snapshot["offerings"]["items"] if (c["kind"], c["slug"]) in keep]
    write_json(fixtures_dir / "categories.json", snapshot["categories"])
    write_json(fixtures_dir / "packages.json", snapshot["packages"])
    write_json(
        fixtures_dir / "offerings.json",
        {
            "items": cards,
            "page": 1,
            "page_size": len(cards),
            "total": len(cards),
            "facets": snapshot["offerings"]["facets"],
        },
    )
    for d in details:
        write_json(fixtures_dir / "offerings" / d["kind"] / f"{d['slug']}.json", d)
    for name in ("store_info", "calendar", "calendar_courier", "fulfillment_options"):
        write_json(fixtures_dir / f"{name}.json", snapshot[name])
    write_json(fixtures_dir / "policy_public.json", snapshot["policy"])
    write_json(
        fixtures_dir / "manifest.json",
        {
            "source": "recorded",
            "recorded_at": snapshot["meta"]["exported_at"],
            "business_date": snapshot["meta"]["business_date"],
            "policy_version": snapshot["meta"]["policy_version"],
            "note": "Real responses of the local Webee stack with the demo catalog "
            "(data_scrape): values are demo assumptions, not the store's numbers.",
        },
    )
    return len(details)


def _diverse(details: list[dict], limit: int) -> list[dict]:
    """Round-robin over (kind, first category) so fixtures cover items and bundles."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for d in details:
        first = d["categories"][0]["slug"] if d["categories"] else ""
        groups.setdefault((d["kind"], first), []).append(d)
    picked: list[dict] = []
    while len(picked) < limit and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(picked) < limit:
                picked.append(groups[key].pop(0))
    return picked


@app.command()
def main(
    base_url: Annotated[str | None, typer.Option(help="default: WEBEE_API_BASE_URL")] = None,
    out_dir: Annotated[Path, typer.Option()] = REPO_ROOT / "data" / "raw",
    fixtures_dir: Annotated[
        Path | None, typer.Option(help="also record catalog fixtures here")
    ] = None,
    fixture_limit: Annotated[int, typer.Option(help="offering details kept as fixtures")] = 12,
    max_details: Annotated[int | None, typer.Option(help="debug: stop after N details")] = None,
    delay: Annotated[float, typer.Option(help="seconds between requests")] = 0.05,
) -> None:
    settings = get_settings()
    url = base_url or settings.webee_api_base_url
    with WebeeClient(url, timeout=settings.webee_timeout_seconds) as client:
        snapshot = Exporter(client, delay_seconds=delay, clock=system_clock).run(
            max_details=max_details
        )
    snapshot["slot_values"] = slot_values(snapshot)
    path = write_json(out_dir / f"catalog_{snapshot['meta']['business_date']}.json", snapshot)
    meta = snapshot["meta"]
    typer.echo(f"wrote {path} (policy {meta['policy_version']}, {meta['counts']})")
    for warning in meta["contract_warnings"]:
        typer.echo(f"contract: {warning}", err=True)
    if fixtures_dir is not None:
        n = record_catalog_fixtures(snapshot, fixtures_dir, fixture_limit)
        typer.echo(f"recorded catalog fixtures in {fixtures_dir} ({n} offering details)")


if __name__ == "__main__":
    app()
