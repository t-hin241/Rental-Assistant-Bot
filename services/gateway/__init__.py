"""chat-gateway: the only entry point the Go backend calls (`POST /v1/chat`).

Stage 10 adds the FastAPI app (X-API-Key auth, rate limit, SSE). For now this
package only holds the request/response contract in `schemas.py`.
"""
