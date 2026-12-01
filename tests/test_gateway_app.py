"""Gateway contract: auth, errors in the website format, limits, SSE (Stage 10)."""

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from services.gateway.app import create_app
from services.orchestrator.engine import Orchestrator
from services.orchestrator.factory import keyword_policy_search
from shared.config import Settings
from tests.test_orchestrator import CLOCK

KEYS = "key-old-123,key-new-456"


@pytest.fixture
def client(fixture_provider):
    bot = Orchestrator(
        fixture_provider,
        policy_search=keyword_policy_search(fixture_provider, require_approved=False, clock=CLOCK),
        clock=CLOCK,
    )
    settings = Settings(
        assistant_api_key=SecretStr(KEYS),
        rate_limit_per_session=3,
        rate_limit_per_guest_session=2,
    )
    with TestClient(create_app(settings, orchestrator=bot)) as c:
        yield c


def post(client, body, key="key-new-456", **headers):
    return client.post("/v1/chat", json=body, headers={"X-API-Key": key, **headers})


BODY = {"session_id": "sess-12345678", "message": "giá thuê áo choàng phù thủy đen"}


def test_chat_ok_and_request_id_echoed(client):
    res = post(client, BODY, **{"X-Request-ID": "req-from-go-1"})
    assert res.status_code == 200
    assert res.headers["X-Request-ID"] == "req-from-go-1"
    data = res.json()
    assert "350.000đ" in data["reply"] and data["model_version"]


@pytest.mark.parametrize("key", ["", "wrong", "key-old-12"])
def test_bad_key_is_401_in_website_format(client, key):
    res = post(client, BODY, key=key)
    assert res.status_code == 401
    assert res.json()["error"]["code"] == "assistant.unauthorized"
    assert "request_id" in res.json()


def test_both_rotated_keys_work(client):
    assert post(client, BODY, key="key-old-123").status_code == 200


def test_unknown_field_and_long_message(client):
    res = post(client, {**BODY, "customer_phone": "0901234567"})
    assert res.status_code == 400 and res.json()["error"]["code"] == "assistant.invalid_request"
    res = post(client, {**BODY, "message": "x" * 1001})
    assert res.json()["error"]["code"] == "assistant.message_too_long"


def test_body_too_large(client):
    res = client.post(
        "/v1/chat",
        content=json.dumps({**BODY, "message": "x" * 20_000}),
        headers={"X-API-Key": "key-new-456", "Content-Type": "application/json"},
    )
    assert res.status_code == 413 and res.json()["error"]["code"] == "assistant.body_too_large"


def test_signed_in_rate_limit_per_session(client):
    body = {**BODY, "message": "chào shop", "user": {"ref": "u-1", "authenticated": True}}
    codes = [post(client, body).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_guests_can_chat_with_a_stricter_limit(client):
    # T7: guests get advice and quotes, limited per session (Go also limits per IP).
    body = {**BODY, "session_id": "guest-sess-01", "message": "chào shop"}
    codes = [post(client, body).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert post(client, {**body, "session_id": "guest-sess-02"}).status_code == 200


def test_stream_emits_deltas_then_done(client):
    res = client.post("/v1/chat/stream", json=BODY, headers={"X-API-Key": "key-new-456"})
    assert res.headers["content-type"].startswith("text/event-stream")
    events = [b for b in res.text.split("\n\n") if b]
    assert events[0].startswith("event: delta") and events[-1].startswith("event: done")
    done = json.loads(events[-1].split("data: ", 1)[1])
    text = "".join(json.loads(e.split("data: ", 1)[1])["text"] for e in events[:-1])
    assert text == done["reply"]


def test_health_endpoints_are_minimal(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json() == {"status": "ready"}


def test_openapi_lists_the_contract(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/v1/chat", "/v1/chat/stream", "/healthz", "/readyz"} <= set(paths)


def test_bad_json_and_unknown_path_use_the_error_format(client):
    res = client.post(
        "/v1/chat",
        content=bytes([0xFF, 0xFE]) + b" not json",
        headers={"X-API-Key": "key-new-456", "Content-Type": "application/json"},
    )
    assert res.status_code == 400 and res.json()["error"]["code"].startswith("assistant.")
    res = client.get("/v1/nope")
    assert res.status_code == 404 and res.json()["error"]["code"] == "assistant.not_found"
