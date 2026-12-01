"""Policy chunks and a lexical (BM25) search over them (Stage 6).

A chunk is one `##` section of a rendered template: sections are written to be
short (well under 400 tokens), so section = chunk keeps the `Dxx` metadata of
the `Nguồn` table exact. BM25 runs in memory with no model: it is the lexical
half of the hybrid search and the fallback when embeddings are unavailable.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from services.retrieval import PolicyHit, SearchResult
from services.retrieval.documents import PolicyFacts, PolicyTemplate, render
from shared.text import fold_vietnamese

APPROVED = "approved"
_TOKEN = re.compile(r"\w+")
# Function words that carry no topic in customer questions.
_STOP = frozenset(
    "la va co cua cho minh ban toi em shop a ạ thi khong ko gi nao the nay do duoc bao nhieu "
    "vay nhe nha oi hoi voi mot cac nhung khi neu de tu den o".split()
)


@dataclass(frozen=True)
class PolicyChunk:
    doc: str
    section: str
    content: str
    decisions: tuple[str, ...]
    policy_version: str
    template_hash: str
    status: str
    chunk_index: int


def is_approved(template: PolicyTemplate) -> bool:
    return template.meta.get("status", "").strip().lower().startswith(APPROVED)


def render_chunks(
    templates: list[PolicyTemplate], facts: PolicyFacts, *, require_approved: bool = False
) -> list[PolicyChunk]:
    """Render and split by section. With `require_approved` (production, T4),
    templates whose front matter is not `status: approved` are skipped."""
    chunks: list[PolicyChunk] = []
    for t in templates:
        if require_approved and not is_approved(t):
            continue
        text = render(t, facts)
        parts = re.split(r"^## ", text, flags=re.MULTILINE)[1:]
        for i, part in enumerate(parts):
            heading, _, body = part.partition("\n")
            heading = heading.strip()
            chunks.append(
                PolicyChunk(
                    doc=t.doc,
                    section=heading,
                    content=f"{heading}\n{body.strip()}",
                    decisions=tuple(t.sources.get(heading, [])),
                    policy_version=facts.policy.version,
                    template_hash=t.sha256,
                    status=t.meta.get("status", ""),
                    chunk_index=i,
                )
            )
    return chunks


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(fold_vietnamese(text)) if t not in _STOP]


def _bigrams(tokens: list[str]) -> list[str]:
    return [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]


@dataclass
class Bm25Index:
    """BM25 over unigrams + bigrams (Vietnamese words are often two syllables)."""

    chunks: list[PolicyChunk]
    k1: float = 1.4
    b: float = 0.6
    _docs: list[Counter] = field(default_factory=list, init=False)
    _idf: dict[str, float] = field(default_factory=dict, init=False)
    _avg: float = field(default=1.0, init=False)

    def __post_init__(self) -> None:
        for c in self.chunks:
            # The section heading is indexed twice: it names the topic.
            toks = tokenize(c.section) + tokenize(c.content)
            self._docs.append(Counter(toks + _bigrams(toks)))
        n = len(self._docs)
        df = Counter(term for d in self._docs for term in d)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._avg = sum(sum(d.values()) for d in self._docs) / max(n, 1)

    def scores(self, query: str) -> list[float]:
        toks = tokenize(query)
        terms = toks + _bigrams(toks)
        out = []
        for d in self._docs:
            length = sum(d.values())
            s = 0.0
            for t in terms:
                f = d.get(t, 0)
                if f:
                    s += (
                        self._idf[t]
                        * f
                        * (self.k1 + 1)
                        / (f + self.k1 * (1 - self.b + self.b * length / self._avg))
                    )
            out.append(s)
        return out

    def ranked(self, query: str) -> list[tuple[int, float]]:
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        return sorted(scored, key=lambda x: -x[1])


def to_result(
    chunks: list[PolicyChunk], ranked: list[tuple[int, float]], top_k: int
) -> SearchResult:
    version = chunks[0].policy_version if chunks else ""
    hits = [
        PolicyHit(
            doc=chunks[i].doc,
            section=chunks[i].section,
            content=chunks[i].content,
            decisions=list(chunks[i].decisions),
            score=round(score, 4),
        )
        for i, score in ranked[:top_k]
    ]
    return SearchResult(policy_version=version, hits=hits)


class KeywordPolicySearch:
    """`PolicySearch` with BM25 only: no model, no database."""

    def __init__(self, chunks: list[PolicyChunk]) -> None:
        self.chunks = chunks
        self.index = Bm25Index(chunks)

    def search(self, query: str, *, top_k: int = 5) -> SearchResult:
        return to_result(self.chunks, self.index.ranked(query), top_k)
