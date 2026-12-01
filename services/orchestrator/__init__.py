"""orchestrator: per-turn pipeline, router, booking state machine, guardrails (Stage 8).

Talks to the website only through `shared.webee.provider.CatalogProvider` and to
the other services only through their Protocols; never `httpx` directly.
"""
