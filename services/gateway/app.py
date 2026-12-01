"""chat-gateway (Stage 10): the only HTTP entry point the Go backend calls.

    uvicorn services.gateway.app:app --host 0.0.0.0 --port 8000

- `X-API-Key`: constant-time compare; several keys (comma separated in
  ASSISTANT_API_KEY) so keys can be rotated without downtime.
- Errors follow the website: `{ error: { code, message, fields }, request_id }`
  with stable codes (`assistant.*`).
- Body size, message length, unknown fields: refused before any work.
- Rate limit per `session_id` and per `user.ref` (in-process token buckets).
- The whole turn has a timeout shorter than the Go handler's
  (gateway < Go < nginx).
- `/healthz`, `/readyz` return the minimum.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from services.gateway.schemas import ChatRequest, ChatResponse
from services.orchestrator.engine import Orchestrator
from services.orchestrator.factory import build_orchestrator
from shared.config import Settings, get_settings
from shared.logging import configure_logging, get_logger

MAX_BODY_BYTES = 16 * 1024
log = get_logger(__name__)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, fields: list | None = None) -> None:
        self.status, self.code, self.message, self.fields = status, code, message, fields or []


@dataclass
class TokenBucket:
    """`rate` requests per `per` seconds, bursting to `rate`."""

    rate: int
    per: float
    buckets: dict[str, tuple[float, float]] = field(default_factory=dict)

    def allow(self, key: str, now: float) -> bool:
        tokens, last = self.buckets.get(key, (float(self.rate), now))
        tokens = min(self.rate, tokens + (now - last) * self.rate / self.per)
        if tokens < 1:
            self.buckets[key] = (tokens, now)
            return False
        self.buckets[key] = (tokens - 1, now)
        if len(self.buckets) > 50_000:  # bound memory: drop the oldest half
            for k in sorted(self.buckets, key=lambda k: self.buckets[k][1])[:25_000]:
                self.buckets.pop(k, None)
        return True


def error_body(code: str, message: str, request_id: str, fields: list | None = None) -> dict:
    err: dict = {"code": code, "message": message}
    if fields:
        err["fields"] = fields
    return {"error": err, "request_id": request_id}


def create_app(
    settings: Settings | None = None, orchestrator: Orchestrator | None = None
) -> FastAPI:
    settings = settings or get_settings()
    keys = [
        k.strip() for k in settings.assistant_api_key.get_secret_value().split(",") if k.strip()
    ]
    per_session = TokenBucket(settings.rate_limit_per_session, 60)
    per_user = TokenBucket(settings.rate_limit_per_user, 60)
    per_guest = TokenBucket(settings.rate_limit_per_guest_session, 60)  # T7
    state: dict = {"bot": orchestrator}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level)
        if state["bot"] is None:
            state["bot"] = await run_in_threadpool(build_orchestrator, settings)
        yield

    app = FastAPI(title="rental-assistant gateway", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = rid[:64]
        structlog.contextvars.bind_contextvars(request_id=request.state.request_id)
        try:
            length = int(request.headers.get("content-length") or 0)
        except ValueError:
            length = MAX_BODY_BYTES + 1
        if length > MAX_BODY_BYTES:
            return JSONResponse(
                error_body("assistant.body_too_large", "request body too large", rid), 413
            )
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        structlog.contextvars.clear_contextvars()
        return response

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        rid = request.state.request_id
        return JSONResponse(error_body(exc.code, exc.message, rid, exc.fields), exc.status)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        # Undecodable body, unknown path, wrong method: same error format as the rest.
        codes = {
            400: "assistant.invalid_request",
            404: "assistant.not_found",
            405: "assistant.method_not_allowed",
        }
        code = codes.get(exc.status_code, "assistant.error")
        rid = getattr(request.state, "request_id", "")
        return JSONResponse(error_body(code, str(exc.detail), rid), exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        fields = [
            {"field": ".".join(str(p) for p in e["loc"][1:]), "reason": e["type"]}
            for e in exc.errors()
        ]
        too_long = any(f["field"] == "message" and "too_long" in f["reason"] for f in fields)
        code = "assistant.message_too_long" if too_long else "assistant.invalid_request"
        return JSONResponse(
            error_body(code, "request validation failed", request.state.request_id, fields), 400
        )

    def authorize(request: Request) -> None:
        given = request.headers.get("X-API-Key", "")
        ok = False
        for key in keys:  # compare with every key, constant time each
            ok |= hmac.compare_digest(given.encode(), key.encode())
        if not keys or not ok:
            raise ApiError(401, "assistant.unauthorized", "invalid API key")

    def limit(req: ChatRequest) -> None:
        now = time.monotonic()
        signed_in = req.user.authenticated and bool(req.user.ref)
        if signed_in:
            allowed = per_session.allow(req.session_id, now) and per_user.allow(req.user.ref, now)
        else:  # guest (T7): advice and quotes only, stricter limit; Go also limits per IP
            allowed = per_guest.allow(req.session_id, now)
        if not allowed:
            raise ApiError(429, "assistant.rate_limited", "too many messages, try again later")

    async def run_turn(req: ChatRequest, request: Request) -> ChatResponse:
        bot: Orchestrator | None = state["bot"]
        if bot is None:
            raise ApiError(503, "assistant.unavailable", "assistant is starting")
        try:
            return await asyncio.wait_for(
                run_in_threadpool(bot.handle, req, request_id=request.state.request_id),
                timeout=settings.gateway_timeout_seconds,
            )
        except TimeoutError as exc:
            raise ApiError(504, "assistant.timeout", "the assistant took too long") from exc

    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest, request: Request) -> ChatResponse:
        authorize(request)
        limit(req)
        return await run_turn(req, request)

    @app.post("/v1/chat/stream")
    async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
        """SSE: `delta` events with reply text, then one `done` event with the full
        ChatResponse (cards, booking_prefill...). Template replies are ready at once;
        the event shape stays the same when an LLM streams tokens."""
        authorize(request)
        limit(req)
        res = await run_turn(req, request)

        async def events() -> AsyncIterator[str]:
            words = res.reply.split(" ")
            for i in range(0, len(words), 8):
                chunk = " ".join(words[i : i + 8]) + (" " if i + 8 < len(words) else "")
                yield f"event: delta\ndata: {json.dumps({'text': chunk}, ensure_ascii=False)}\n\n"
            yield f"event: done\ndata: {res.model_dump_json()}\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/admin/reindex")
    async def reindex(request: Request) -> dict:
        authorize(request)
        bot: Orchestrator | None = state["bot"]
        search = getattr(bot, "policy_search", None)
        if search is None or not hasattr(search, "refresh"):
            raise ApiError(409, "assistant.reindex_unavailable", "no refreshable policy index")
        rebuilt = await run_in_threadpool(search.refresh, force=True)
        return {"rebuilt": rebuilt, "policy_version": search.version}

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        ready = state["bot"] is not None
        return JSONResponse({"status": "ready" if ready else "starting"}, 200 if ready else 503)

    return app


app = create_app()
