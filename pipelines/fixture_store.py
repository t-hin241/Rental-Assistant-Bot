"""Read/write JSON snapshots and fixtures with a stable, diff-friendly format.

The fixture layout is the one `FixtureCatalogProvider` reads:
categories.json, packages.json, offerings.json, offerings/{KIND}/{slug}.json,
store_info.json, calendar.json, calendar_courier.json, fulfillment_options.json,
policy_public.json, availability/*.json, quotes/*.json, manifest.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def write_case(folder: Path, name: str, request: dict, status: int, response: Any) -> Path:
    """A recorded POST: what was sent, the HTTP status and the body received."""
    return write_json(
        folder / f"{name}.json", {"request": request, "status": status, "response": response}
    )
