"""Extract per-offering size charts from the scraped source pages (decision T3).

The demo catalog comes from a source shop whose product pages carry size
charts: "Reference of Body Measurements" (body ranges per size, incl. height)
and "... Costume Size Chart" (garment measurements). This dev-only CLI reads the
cached pages of `webee_rentor/data_scrape/raw/product/<id>.html` (path given as
an argument; code, tests and CI never depend on it) and writes
`data/size/size_charts.csv`, which stays out of git (not our data to publish).

    python -m pipelines.size_charts \
        --pages ../webee_rentor/data_scrape/raw/product \
        --catalog data/raw/catalog_2026-11-30.json
"""

from __future__ import annotations

import csv
import html
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from pipelines.fixture_store import read_json
from shared.config import REPO_ROOT

OUT = REPO_ROOT / "data" / "size" / "size_charts.csv"
FIELDS = ["offering_id", "size", "kind", "measure", "min_cm", "max_cm", "source"]
MEASURES = {
    "bust": "bust",
    "net bust": "bust",
    "waist": "waist",
    "hips": "hip",
    "hip": "hip",
    "jacket hips": "hip",
    "height": "height",
    "recommended height": "height",
}
SIZE_PREFIX = re.compile(r"^(nữ|nam|trẻ em|women|men|kid)\s+", re.IGNORECASE)
_NUM = r"\d+(?:\.\d+)?"
_CM = re.compile(rf"/\s*({_NUM})(?:\s*-\s*({_NUM}))?\s*$")

app = typer.Typer(add_completion=False, help=__doc__)


@dataclass(frozen=True)
class ChartRow:
    size: str  # label as written in the chart ("S", "XL", "S/M")
    kind: str  # body | garment
    measure: str
    min_cm: float
    max_cm: float


def base_size(label: str) -> str:
    """`"Nữ M"` -> `"M"`, `"Nam XS"` -> `"XS"`; other labels unchanged."""
    return SIZE_PREFIX.sub("", label.strip()).upper()


def parse_cm(cell: str) -> tuple[float, float] | None:
    """`"32.3-34.3/82-87"` -> (82, 87); `"26.9/68.5"` -> (68.5, 68.5); inch-only -> None."""
    m = _CM.search(cell.strip())
    if not m:
        return None
    low = float(m.group(1))
    high = float(m.group(2)) if m.group(2) else low
    return (low, high) if low <= high else (high, low)


def tables(page: str) -> list[list[list[str]]]:
    out = []
    for tb in re.finditer(r"<table.*?</table>", page, re.S | re.I):
        rows = []
        for tr in re.findall(r"<tr.*?</tr>", tb.group(0), re.S | re.I):
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.S | re.I)
            rows.append(
                [
                    re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip()
                    for c in cells
                ]
            )
        out.append(rows)
    return out


def parse_page(page: str) -> list[ChartRow]:
    """Charts of one product page: body references first, garment charts second.
    Swimsuit references are skipped (the costume is not a swimsuit)."""
    rows: list[ChartRow] = []
    for table in tables(page):
        title = " ".join(table[0]).lower() if table and table[0] else ""
        if "swimsuit" in title:
            continue
        kind = (
            "body" if "reference of body" in title else "garment" if "size chart" in title else None
        )
        if kind is None:
            continue
        header = next((r for r in table if r and r[0].lower() == "size"), None)
        if header is None:
            continue
        sizes = header[1:]
        for r in table:
            measure = MEASURES.get(r[0].lower()) if r else None
            if measure is None:
                continue
            for size, cell in zip(sizes, r[1:], strict=False):
                cm = parse_cm(cell)
                if cm and size:
                    rows.append(ChartRow(size.upper(), kind, measure, *cm))
    return rows


def rows_for_offering(detail: dict, chart: list[ChartRow]) -> list[dict]:
    """Map chart labels to the offering's ACTIVE variant sizes ("Nữ M" <- "M")."""
    by_base: dict[str, list[ChartRow]] = {}
    for row in chart:
        by_base.setdefault(row.size, []).append(row)
    sizes = {v["size"] for v in detail["variants"] if v["status"] == "ACTIVE"}
    sizes |= {
        o["size"] for c in detail["components"] for o in c["options"] if o["status"] == "ACTIVE"
    }
    out = []
    for size in sorted(sizes):
        for row in by_base.get(base_size(size), []):
            out.append(
                {
                    "offering_id": detail["id"],
                    "size": size,
                    "kind": row.kind,
                    "measure": row.measure,
                    "min_cm": row.min_cm,
                    "max_cm": row.max_cm,
                    "source": "miccostumes",
                }
            )
    return out


@app.command()
def main(
    pages: Annotated[Path, typer.Option(help="data_scrape/raw/product of the website repo")],
    catalog: Annotated[Path, typer.Option(help="data/raw/catalog_<date>.json")],
    out: Annotated[Path, typer.Option()] = OUT,
) -> None:
    snapshot = read_json(catalog)
    stats: Counter = Counter()
    rows: list[dict] = []
    for detail in snapshot["details"]:
        source_id = detail["id"].removeprefix("miccostumes-")
        page = pages / f"{source_id}.html"
        if not page.is_file():
            stats["no_page"] += 1
            continue
        found = rows_for_offering(
            detail, parse_page(page.read_text(encoding="utf-8", errors="replace"))
        )
        stats["with_chart" if found else "no_matching_chart"] += 1
        stats.update(
            f"kind_{r['kind']}" for r in {(r["size"], r["kind"]): r for r in found}.values()
        )
        rows += found
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    typer.echo(f"wrote {len(rows)} rows to {out} (not committed): {dict(stats)}")


if __name__ == "__main__":
    app()
