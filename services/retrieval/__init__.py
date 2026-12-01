"""retrieval-service: hybrid search over rendered policy documents (Stage 6).

Only chunks of the active `policy_version` are returned.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field


class PolicyHit(BaseModel):
    doc: str
    section: str
    content: str
    decisions: list[str] = Field(default_factory=list)  # e.g. ["D8", "D34"]
    score: float


class SearchResult(BaseModel):
    policy_version: str
    hits: list[PolicyHit]


class PolicySearch(Protocol):
    """`POST /search`."""

    def search(self, query: str, *, top_k: int = 5) -> SearchResult: ...
