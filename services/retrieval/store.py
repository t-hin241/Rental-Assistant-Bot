"""Policy chunks in pgvector (Stage 6, step 4) and hybrid search in SQL.

The chatbot's own Postgres (never the website DB). Queries always bind
parameters. Only chunks of the requested `policy_version` are searched.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from services.retrieval import PolicyHit, SearchResult
from services.retrieval.chunks import PolicyChunk, tokenize

_HYBRID_SQL = """
WITH candidates AS (
    SELECT id, embedding, search_tsv
    FROM policy_chunks
    WHERE policy_version = %(version)s AND embedding_model = %(model)s
),
vec AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> %(qvec)s::vector) AS rnk
    FROM candidates
    ORDER BY embedding <=> %(qvec)s::vector
    LIMIT %(depth)s
),
lex AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank(search_tsv, q) DESC) AS rnk
    FROM candidates, to_tsquery('simple', %(qtext)s) AS q
    WHERE %(qtext)s <> '' AND search_tsv @@ q
    ORDER BY ts_rank(search_tsv, q) DESC
    LIMIT %(depth)s
),
fused AS (
    SELECT id, sum(1.0 / (%(k)s + rnk)) AS score
    FROM (SELECT * FROM vec UNION ALL SELECT * FROM lex) AS ranked
    GROUP BY id
)
SELECT c.doc, c.section, c.content, c.decisions, f.score
FROM fused f JOIN policy_chunks c USING (id)
ORDER BY f.score DESC
LIMIT %(top_k)s
"""


def to_pgvector(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def tsquery_text(query: str) -> str:
    """OR of folded word tokens; tokens are `\\w+` so nothing to escape."""
    return " | ".join(dict.fromkeys(tokenize(query)))


class PgPolicyStore:
    def __init__(self, conninfo: str) -> None:
        import psycopg

        self._connect = lambda: psycopg.connect(conninfo, connect_timeout=3)

    def replace(self, chunks: list[PolicyChunk], vectors: np.ndarray, model: str) -> int:
        """Swap all chunks of (policy_version, model) in one transaction."""
        if not chunks:
            return 0
        version = chunks[0].policy_version
        with self._connect() as conn, conn.transaction():
            conn.execute(
                "DELETE FROM policy_chunks WHERE policy_version = %s AND embedding_model = %s",
                (version, model),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO policy_chunks (doc, section, chunk_index, policy_version,
                        template_hash, decisions, content, search_text, embedding_model, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                    """,
                    [
                        (
                            c.doc,
                            c.section,
                            c.chunk_index,
                            c.policy_version,
                            c.template_hash,
                            list(c.decisions),
                            c.content,
                            " ".join(tokenize(c.content)),
                            model,
                            to_pgvector(v),
                        )
                        for c, v in zip(chunks, vectors, strict=True)
                    ],
                )
        return len(chunks)

    def versions(self) -> list[tuple[str, str, int]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT policy_version, embedding_model, count(*) FROM policy_chunks "
                "GROUP BY 1, 2 ORDER BY 1 DESC"
            ).fetchall()

    def search(
        self,
        query: str,
        query_vec: np.ndarray,
        *,
        version: str,
        model: str,
        top_k: int = 5,
        depth: int = 20,
    ) -> SearchResult:
        params = {
            "version": version,
            "model": model,
            "qvec": to_pgvector(query_vec),
            "qtext": tsquery_text(query),
            "depth": depth,
            "k": 60,
            "top_k": top_k,
        }
        with self._connect() as conn:
            rows = conn.execute(_HYBRID_SQL, params).fetchall()
        return SearchResult(
            policy_version=version,
            hits=[
                PolicyHit(doc=d, section=s, content=c, decisions=list(dec), score=float(sc))
                for d, s, c, dec, sc in rows
            ],
        )
