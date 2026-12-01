"""Rule-based size recommendation (decision T3, 2026-12-01).

For each ACTIVE size of the offering, compare the customer's measurements with
the size's body ranges and sum how far each measurement falls outside its range
(normalised per measure). Lowest distance wins; a close runner-up becomes the
alternative. Charts, by priority:

1. store charts (`data/size/store_size_charts.csv`): the store's own numbers;
2. supplier charts (`data/size/size_charts.csv`): demo catalog source shop;
3. generic chart (`data/size/generic_size_chart.csv`): project assumption.

Garment measurements are turned into body ranges with an ease allowance
(assumption: a costume is cut 2-10 cm larger than the body at bust and hip).
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from services.size import SizePick, SizeRecommendation, SizeRequest
from shared.config import REPO_ROOT
from shared.webee.models import OfferingDetail

SIZE_DIR = REPO_ROOT / "data" / "size"
# How much one unit outside a range costs, per measure (cm, kg).
SCALE = {"height": 5.0, "weight": 5.0, "bust": 4.0, "waist": 4.0, "hip": 4.0}
# Garment measure -> body range: body is `ease` smaller than the garment.
EASE = {"bust": (2.0, 10.0), "hip": (2.0, 10.0), "waist": (0.0, 8.0)}
FREESIZE = {"freesize", "free size", "one size", "onesize"}

Range = tuple[float, float]
Chart = dict[str, dict[str, Range]]  # size -> measure -> (min, max)


@dataclass
class ChartBook:
    """Per-offering charts (store, supplier) and generic group charts."""

    store: dict[str, Chart]
    supplier: dict[str, Chart]
    generic: dict[str, Chart]

    @classmethod
    def load(cls, folder: Path = SIZE_DIR) -> ChartBook:
        return cls(
            store=_load_offering_charts(folder / "store_size_charts.csv"),
            supplier=_load_offering_charts(folder / "size_charts.csv"),
            generic=_load_generic(folder / "generic_size_chart.csv"),
        )


def _merge(chart: Chart, size: str, measure: str, low: float, high: float) -> None:
    current = chart[size].get(measure)
    chart[size][measure] = (min(low, current[0]), max(high, current[1])) if current else (low, high)


def _load_offering_charts(path: Path) -> dict[str, Chart]:
    if not path.is_file():
        return {}
    body: dict[str, Chart] = defaultdict(lambda: defaultdict(dict))
    garment: dict[str, Chart] = defaultdict(lambda: defaultdict(dict))
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            low, high = float(r["min_cm"]), float(r["max_cm"])
            measure = r["measure"]
            if r["kind"] == "garment" and measure in EASE:
                if low == high:  # a fixed garment size, not a stretch range
                    lo_ease, hi_ease = EASE[measure]
                    low, high = low - hi_ease, high - lo_ease
                target = garment
            else:  # height/weight are always about the wearer
                target = body if r["kind"] == "body" else garment
            _merge(target[r["offering_id"]], r["size"], measure, low, high)
    # Body references win; garment-derived ranges fill the measures they lack.
    out: dict[str, Chart] = {}
    for oid in set(body) | set(garment):
        chart: Chart = defaultdict(dict)
        for src in (garment.get(oid, {}), body.get(oid, {})):
            for size, measures in src.items():
                chart[size].update(measures)
        out[oid] = dict(chart)
    return out


def _load_generic(path: Path) -> dict[str, Chart]:
    groups: dict[str, Chart] = defaultdict(lambda: defaultdict(dict))
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups[r["group"]][r["size"]][r["measure"]] = (float(r["min"]), float(r["max"]))
    return {g: dict(c) for g, c in groups.items()}


def _group(size: str) -> tuple[str, str]:
    low = size.lower()
    for prefix, group in (("nữ ", "women"), ("nam ", "men")):
        if low.startswith(prefix):
            return group, size[len(prefix) :].strip().upper()
    if "/" in size and size.upper() in ("S/M", "L/XL"):
        return "unisex", size.upper()
    return "women", size.upper()


def _measures(req: SizeRequest) -> dict[str, float]:
    pairs = {
        "height": req.chieu_cao_cm,
        "weight": req.can_nang_kg,
        "bust": req.vong_nguc,
        "waist": req.vong_eo,
        "hip": req.vong_mong,
    }
    return {k: float(v) for k, v in pairs.items() if v is not None}


def _distance(ranges: dict[str, Range], measures: dict[str, float]) -> float | None:
    """Sum of normalised gaps outside each range; None when nothing is comparable."""
    used = [m for m in measures if m in ranges]
    if not used:
        return None
    total = 0.0
    for m in used:
        low, high = ranges[m]
        value = measures[m]
        gap = low - value if value < low else value - high if value > high else 0.0
        total += gap / SCALE[m]
    return total / len(used)


class RuleBasedSizeRecommender:
    def __init__(self, charts: ChartBook | None = None) -> None:
        self.charts = charts or ChartBook.load()

    def _chart_for(self, offering_id: str, sizes: list[str]) -> tuple[Chart, str]:
        generic: Chart = {}
        for size in sizes:
            group, base = _group(size)
            ranges = self.charts.generic.get(group, {}).get(base)
            if ranges:
                generic[size] = ranges
        for source, book in (("store", self.charts.store), ("supplier", self.charts.supplier)):
            chart = book.get(offering_id)
            if chart and any(s in chart for s in sizes):
                # Measures the offering's chart lacks (usually weight) come from the
                # generic chart of the same size; the offering's own numbers win.
                return {s: {**generic.get(s, {}), **chart[s]} for s in chart}, source
        return generic, "generic"

    def pick(
        self,
        offering_id: str,
        options: list[tuple[str, str]],
        req: SizeRequest,
        component_key: str | None = None,
    ) -> tuple[SizePick, str | None]:
        """`options`: (size, variant_id) of ACTIVE variants, in website order."""
        sizes = list(dict.fromkeys(s for s, _ in options))
        ids = lambda size: [vid for s, vid in options if s == size]  # noqa: E731
        if len(sizes) == 1 and sizes[0].lower() in FREESIZE:
            return SizePick(
                component_key=component_key,
                size=sizes[0],
                confidence=1.0,
                variant_ids=ids(sizes[0]),
                reason="FREESIZE",
            ), None
        chart, source = self._chart_for(offering_id, sizes)
        measures = _measures(req)
        scored = [
            (d, s) for s in sizes if s in chart and (d := _distance(chart[s], measures)) is not None
        ]
        if not scored:
            return SizePick(
                component_key=component_key, size=None, confidence=0.0, reason="NO_CHART"
            ), None
        scored.sort(key=lambda x: (x[0], sizes.index(x[1])))
        best_d, best = scored[0]
        alt = scored[1][1] if len(scored) > 1 and scored[1][0] - best_d < 0.5 else None
        if best_d > 1.5:  # every offered size is far from the measurements
            return SizePick(
                component_key=component_key,
                size=None,
                confidence=0.0,
                reason="NOT_OFFERED",
                nearest=best,
            ), source
        margin = (scored[1][0] - best_d) if len(scored) > 1 else 1.0
        confidence = round(max(0.3, min(0.95, 0.5 + margin / 2 - best_d / 3)), 2)
        return SizePick(
            component_key=component_key,
            size=best,
            confidence=confidence,
            alternative=alt,
            variant_ids=ids(best),
        ), source

    def recommend_for(self, offering: OfferingDetail, req: SizeRequest) -> SizeRecommendation:
        picks: list[SizePick] = []
        sources: list[str] = []
        if offering.components:
            for comp in offering.components:
                opts = [(o.size, o.id) for o in comp.options if o.status.value == "ACTIVE"]
                pick, src = self.pick(offering.id, opts, req, component_key=comp.key)
                picks.append(pick)
                sources += [src] if src else []
        else:
            opts = [(v.size, v.id) for v in offering.active_variants()]
            pick, src = self.pick(offering.id, opts, req)
            picks.append(pick)
            sources += [src] if src else []
        order = ["generic", "supplier", "store"]
        source = min(sources, key=order.index) if sources else None  # report the weakest used
        return SizeRecommendation(picks=picks, source=source, chart_is_assumption=source != "store")
