"""Error mapping and bounded retries of WebeeClient (400, 409, 429, 5xx, network)."""

import httpx
import pytest

from shared.webee import errors
from shared.webee.client import MAX_RETRY_AFTER_SECONDS, WebeeClient
from shared.webee.errors import (
    WebeeApiError,
    WebeeContractError,
    WebeeRateLimited,
    WebeeUnavailable,
)


def error_body(code, message="m", fields=None):
    body = {"error": {"code": code, "message": message}, "request_id": "req-1"}
    if fields:
        body["error"]["fields"] = fields
    return body


def make_client(responses, *, max_retries=2):
    """responses: list of httpx.Response or Exception, consumed in order."""
    calls: list[httpx.Request] = []
    sleeps: list[float] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    client = WebeeClient(
        "http://webee.test/api/v1",
        transport=httpx.MockTransport(handler),
        max_retries=max_retries,
        sleep=sleeps.append,
    )
    return client, calls, sleeps


def test_400_maps_code_and_fields():
    body = error_body("validation_failed", fields=[{"field": "pickup_date", "reason": "bad"}])
    client, calls, _ = make_client([httpx.Response(400, json=body)])
    with pytest.raises(WebeeApiError) as info:
        client.post_json("/quotes", {})
    exc = info.value
    assert (exc.status, exc.code, exc.request_id) == (400, "validation_failed", "req-1")
    assert exc.fields[0].field == "pickup_date"
    assert exc.is_validation and not exc.is_conflict
    assert len(calls) == 1  # 4xx is never retried


def test_409_too_many_unpaid_holds():
    client, _, _ = make_client([httpx.Response(409, json=error_body(errors.TOO_MANY_UNPAID_HOLDS))])
    with pytest.raises(WebeeApiError) as info:
        client.post_json("/bookings", {}, retry=False)
    assert info.value.code == errors.TOO_MANY_UNPAID_HOLDS
    assert info.value.is_conflict


def test_429_is_retried_with_capped_retry_after():
    client, calls, sleeps = make_client(
        [
            httpx.Response(
                429, json=error_body(errors.RATE_LIMITED), headers={"Retry-After": "30"}
            ),
            httpx.Response(200, json={"available": True}),
        ]
    )
    assert client.post_json("/availability", {}) == {"available": True}
    assert len(calls) == 2
    assert sleeps == [MAX_RETRY_AFTER_SECONDS]


def test_429_after_all_retries_raises_rate_limited():
    limited = httpx.Response(
        429, json=error_body(errors.RATE_LIMITED), headers={"Retry-After": "2"}
    )
    client, calls, _ = make_client([limited, limited, limited])
    with pytest.raises(WebeeRateLimited) as info:
        client.post_json("/quotes", {})
    assert len(calls) == 3
    assert info.value.retry_after == 2.0
    assert info.value.code == errors.RATE_LIMITED


def test_503_then_success_is_retried():
    client, calls, _ = make_client([httpx.Response(503), httpx.Response(200, json=[])])
    assert client.get_json("/catalog/packages") == []
    assert len(calls) == 2


def test_network_error_becomes_unavailable_after_retries():
    boom = httpx.ConnectError("refused")
    client, calls, _ = make_client([boom, boom, boom])
    with pytest.raises(WebeeUnavailable):
        client.get_json("/catalog/packages")
    assert len(calls) == 3


def test_retry_false_does_not_retry_writes():
    client, calls, _ = make_client([httpx.Response(503)])
    with pytest.raises(WebeeUnavailable):
        client.post_json("/bookings", {}, retry=False)
    assert len(calls) == 1


def test_4xx_without_uniform_body_is_contract_error():
    client, _, _ = make_client([httpx.Response(404, text="<html>nginx</html>")])
    with pytest.raises(WebeeContractError):
        client.get_json("/catalog/offerings/ITEM/x")


def test_request_id_and_params_are_sent():
    client, calls, _ = make_client([httpx.Response(200, json={"items": []})])
    client.get_json("/catalog/offerings", {"q": "luffy", "size": None, "page": 1}, request_id="r-9")
    sent = calls[0]
    assert sent.headers["X-Request-ID"] == "r-9"
    assert dict(sent.url.params) == {"q": "luffy", "page": "1"}
    assert sent.url.path == "/api/v1/catalog/offerings"


def test_service_key_and_caller_headers_only_when_configured():
    from shared.webee.caller import acting_for, caller_ref

    seen = []

    def handler(request):
        seen.append(dict(request.headers))
        return httpx.Response(200, json={"available": True})

    with_key = WebeeClient(
        "http://webee.test/api/v1", transport=httpx.MockTransport(handler), service_key="svc-secret"
    )
    with acting_for(caller_ref("hmac-user-1", "session-1")):
        with_key.post_json("/availability", {})
    with acting_for(caller_ref(None, "session-guest-1")):
        with_key.post_json("/quotes", {})
    WebeeClient("http://webee.test/api/v1", transport=httpx.MockTransport(handler)).post_json(
        "/quotes", {}
    )
    assert seen[0]["x-assistant-key"] == "svc-secret"
    assert seen[0]["x-assistant-caller"] == "u:hmac-user-1"
    guest = seen[1]["x-assistant-caller"]
    assert guest.startswith("g:") and "session-guest-1" not in guest  # hashed, not the raw id
    assert "x-assistant-key" not in seen[2] and "x-assistant-caller" not in seen[2]
