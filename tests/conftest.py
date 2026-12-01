from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from shared.clock import fixed_clock
from shared.webee.provider import FixtureCatalogProvider

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC = REPO_ROOT / "data" / "fixtures" / "synthetic"


def load_fixture(relative: str):
    return json.loads((SYNTHETIC / relative).read_text(encoding="utf-8"))


@pytest.fixture
def fixture_provider() -> FixtureCatalogProvider:
    return FixtureCatalogProvider(SYNTHETIC)


CLOCK = fixed_clock(datetime(2026, 11, 30, 3, 0, tzinfo=UTC))


@pytest.fixture
def bot(fixture_provider):
    """Orchestrator on the synthetic fixtures, fixed clock, BM25 policy search."""
    from services.orchestrator.chatlog import MemoryChatLogSink
    from services.orchestrator.engine import Orchestrator
    from services.orchestrator.factory import keyword_policy_search

    return Orchestrator(
        fixture_provider,
        policy_search=keyword_policy_search(fixture_provider, require_approved=False, clock=CLOCK),
        chatlog=MemoryChatLogSink(),
        clock=CLOCK,
    )
