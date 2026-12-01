"""`make index-policies`: render templates with live policy values, embed, store.

    python -m services.retrieval.index            # uses CATALOG_PROVIDER, DATABASE_URL

Re-run when a template changes (hash) or GET /policies/public returns a new
`version`; the retrieval-service also checks the version periodically.
With POLICY_REQUIRE_APPROVED=true only `status: approved` templates are indexed (T4).
"""

from __future__ import annotations

from services.retrieval.chunks import render_chunks
from services.retrieval.documents import collect_facts, load_templates
from services.retrieval.embedding import CANDIDATES, OnnxEmbedder
from services.retrieval.store import PgPolicyStore
from shared.config import get_settings
from shared.webee.provider import build_catalog_provider


def main() -> int:
    settings = get_settings()
    facts = collect_facts(build_catalog_provider(settings))
    chunks = render_chunks(
        load_templates(), facts, require_approved=settings.policy_require_approved
    )
    if not chunks:
        print("no template to index (none approved?)")
        return 1
    spec = CANDIDATES[settings.retrieval_model]
    vectors = OnnxEmbedder(spec).embed_documents([c.content for c in chunks])
    n = PgPolicyStore(settings.database_url.get_secret_value()).replace(chunks, vectors, spec.name)
    print(f"indexed {n} chunks, policy {facts.policy.version}, model {spec.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
