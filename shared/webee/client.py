"""HTTP client for the public `/api/v1` of Webee Rental.

Only `GoApiCatalogProvider` and dev pipelines use this class; orchestrator,
router and guardrails go through `CatalogProvider` (architecture rule).

Retry policy (bounded, only for failures that are safe to repeat):
- `429 request.rate_limited`: wait `Retry-After` (capped) and retry.
- connect error, timeout, `502/503/504`: retry with a short backoff.
GETs and `POST /availability`, `POST /quotes` have no side effects, so both are
retried. Callers that write (dev seeding) pass `retry=False`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx
from pydantic import ValidationError

from shared.webee.caller import current_caller
from shared.webee.errors import (
    RATE_LIMITED,
    WebeeApiError,
    WebeeContractError,
    WebeeRateLimited,
    WebeeUnavailable,
)
from shared.webee.models import ErrorBody

RETRYABLE_STATUS = frozenset({502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 5.0
BACKOFF_SECONDS = 0.5


class WebeeClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 10.0,
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        user_agent: str = "rental-assistant",
        service_key: str | None = None,
        service_key_header: str = "X-Assistant-Key",
        caller_header: str = "X-Assistant-Caller",
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            transport=transport,
            headers={"Accept": "application/json", "User-Agent": user_agent},
        )
        self._max_retries = max_retries
        self._sleep = sleep
        # T2: with the service key the website rate-limits per customer, not per IP.
        self._service_key = service_key
        self._key_header = service_key_header
        self._caller_header = caller_header

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> WebeeClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def cookies(self) -> httpx.Cookies:
        return self._http.cookies

    def get_json(
        self,
        path: str,
        params: Mapping[str, Any] | None = None,
        *,
        request_id: str | None = None,
    ) -> Any:
        clean = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        return self._send("GET", path, params=clean, request_id=request_id, retry=True)

    def post_json(
        self,
        path: str,
        body: Any,
        *,
        request_id: str | None = None,
        retry: bool = True,
    ) -> Any:
        return self._send("POST", path, json=body, request_id=request_id, retry=retry)

    def _send(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
        request_id: str | None,
        retry: bool,
    ) -> Any:
        headers = {"X-Request-ID": request_id} if request_id else {}
        if self._service_key:
            headers[self._key_header] = self._service_key
            caller = current_caller()
            if caller:
                headers[self._caller_header] = caller
        attempts = 1 + (self._max_retries if retry else 0)
        endpoint = f"{method} {path}"
        for attempt in range(1, attempts + 1):
            last = attempt == attempts
            try:
                resp = self._http.request(method, path, params=params, json=json, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if last:
                    raise WebeeUnavailable(f"{endpoint}: {type(exc).__name__}: {exc}") from exc
                self._sleep(BACKOFF_SECONDS * attempt)
                continue

            if resp.status_code == 429 and not last:
                self._sleep(_retry_after(resp) or BACKOFF_SECONDS * attempt)
                continue
            if resp.status_code in RETRYABLE_STATUS and not last:
                self._sleep(BACKOFF_SECONDS * attempt)
                continue
            return _decode(resp, endpoint)
        raise AssertionError("unreachable")  # pragma: no cover


def _retry_after(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return min(float(raw), MAX_RETRY_AFTER_SECONDS)
    except ValueError:
        return None


def _decode(resp: httpx.Response, endpoint: str) -> Any:
    if resp.is_success:
        if resp.status_code == 204 or not resp.content:
            return None
        try:
            return resp.json()
        except ValueError as exc:
            raise WebeeContractError(f"{endpoint}: response is not JSON") from exc

    try:
        body = ErrorBody.model_validate(resp.json())
    except (ValueError, ValidationError) as exc:
        if resp.status_code >= 500:
            raise WebeeUnavailable(f"{endpoint}: HTTP {resp.status_code}") from exc
        raise WebeeContractError(
            f"{endpoint}: HTTP {resp.status_code} without the uniform error body"
        ) from exc

    common = {
        "status": resp.status_code,
        "code": body.error.code,
        "message": body.error.message,
        "fields": list(body.error.fields),
        "request_id": body.request_id,
        "endpoint": endpoint,
    }
    if resp.status_code == 429 or body.error.code == RATE_LIMITED:
        raise WebeeRateLimited(retry_after=_retry_after(resp), **common)
    if resp.status_code >= 500:
        raise WebeeUnavailable(f"{endpoint}: {resp.status_code} {body.error.code}")
    raise WebeeApiError(**common)
