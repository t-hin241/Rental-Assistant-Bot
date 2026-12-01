"""Build an `Orchestrator` from settings (CLI, gateway, eval, dialog generation)."""

from __future__ import annotations

from services.orchestrator.chatlog import ChatLogSink, PostgresChatLogSink
from services.orchestrator.engine import Orchestrator
from services.orchestrator.session import (
    InMemorySessionStore,
    PostgresSessionStore,
    RedisSessionStore,
)
from services.retrieval import PolicySearch
from services.retrieval.chunks import KeywordPolicySearch, PolicyChunk, render_chunks
from services.retrieval.documents import collect_facts, load_templates
from services.retrieval.live import RefreshingPolicySearch
from shared.clock import Clock, business_today, system_clock
from shared.config import Settings
from shared.webee.provider import CatalogProvider, build_catalog_provider


def policy_chunks(
    provider: CatalogProvider, *, require_approved: bool, clock: Clock = system_clock
) -> list[PolicyChunk]:
    facts = collect_facts(provider, start=business_today(clock))
    return render_chunks(load_templates(), facts, require_approved=require_approved)


def keyword_policy_search(
    provider: CatalogProvider, *, require_approved: bool, clock: Clock = system_clock
) -> KeywordPolicySearch:
    return KeywordPolicySearch(
        policy_chunks(provider, require_approved=require_approved, clock=clock)
    )


def build_policy_search(
    settings: Settings, provider: CatalogProvider, *, clock: Clock = system_clock
) -> PolicySearch:
    """Hybrid (embedding + BM25) when a model is configured, else BM25; re-indexed
    automatically when the website publishes a new policy version."""
    embedder = None
    if settings.retrieval_model != "none":
        from services.retrieval.embedding import CANDIDATES, OnnxEmbedder

        embedder = OnnxEmbedder(CANDIDATES[settings.retrieval_model])

    def build() -> PolicySearch:
        chunks = policy_chunks(
            provider, require_approved=settings.policy_require_approved, clock=clock
        )
        if embedder is None:
            return KeywordPolicySearch(chunks)
        from services.retrieval.hybrid import HybridPolicySearch

        return HybridPolicySearch(chunks, embedder)

    return RefreshingPolicySearch(provider, build)


def build_orchestrator(
    settings: Settings,
    *,
    provider: CatalogProvider | None = None,
    clock: Clock = system_clock,
) -> Orchestrator:
    provider = provider or build_catalog_provider(settings)
    if settings.session_store == "redis":
        sessions = RedisSessionStore.from_url(settings.redis_url)
    elif settings.session_store == "postgres":
        sessions = PostgresSessionStore(settings.database_url.get_secret_value())
    else:
        sessions = InMemorySessionStore()
    chatlog: ChatLogSink | None = None
    if settings.chat_log == "postgres":
        chatlog = PostgresChatLogSink(settings.database_url.get_secret_value())
    return Orchestrator(
        provider,
        policy_search=build_policy_search(settings, provider, clock=clock),
        sessions=sessions,
        chatlog=chatlog,
        clock=clock,
    )
