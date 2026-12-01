"""Policy search that re-indexes itself when the store publishes a new policy.

Stage 6 step 7: the website has no webhook, so the version of
`GET /policies/public` is checked at most every `check_every_s` seconds and
the rendered chunks (and their vectors) are rebuilt when it changes.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from services.retrieval import PolicySearch, SearchResult
from shared.logging import get_logger
from shared.webee.provider import CatalogProvider

log = get_logger(__name__)


class RefreshingPolicySearch:
    def __init__(
        self,
        provider: CatalogProvider,
        build: Callable[[], PolicySearch],
        *,
        check_every_s: float = 600,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._provider = provider
        self._build = build
        self._every = check_every_s
        self._now = now
        self._lock = threading.Lock()
        self._version = provider.public_policy().version
        self._search = build()
        self._checked = now()

    @property
    def version(self) -> str:
        return self._version

    def refresh(self, *, force: bool = False) -> bool:
        """Rebuild if the policy version changed (or `force`). True when rebuilt."""
        with self._lock:
            self._checked = self._now()
            version = self._provider.public_policy().version
            if version == self._version and not force:
                return False
            self._search = self._build()
            log.info("policy index rebuilt", old=self._version, new=version)
            self._version = version
            return True

    def search(self, query: str, *, top_k: int = 5) -> SearchResult:
        if self._now() - self._checked > self._every:
            try:
                self.refresh()
            except Exception as exc:  # keep serving the previous index, but say so
                log.warning("policy version check failed", error=type(exc).__name__)
        return self._search.search(query, top_k=top_k)
