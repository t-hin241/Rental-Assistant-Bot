"""Write api/openapi.yaml from the gateway's Pydantic models (Stage 10).

    python scripts/export_openapi.py          # write
    python scripts/export_openapi.py --check  # fail if the committed file is stale (CI)

The file is JSON, which is valid YAML 1.2, so no YAML dependency is needed.
It is the contract handed to the Go side; regenerate it with every schema change.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
OUT = REPO_ROOT / "api" / "openapi.yaml"

ERROR_SCHEMA = {
    "type": "object",
    "required": ["error", "request_id"],
    "properties": {
        "error": {
            "type": "object",
            "required": ["code", "message"],
            "properties": {
                "code": {
                    "type": "string",
                    "enum": [
                        "assistant.unauthorized",
                        "assistant.invalid_request",
                        "assistant.message_too_long",
                        "assistant.body_too_large",
                        "assistant.rate_limited",
                        "assistant.timeout",
                        "assistant.unavailable",
                        "assistant.reindex_unavailable",
                    ],
                },
                "message": {"type": "string"},
                "fields": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"field": {"type": "string"}, "reason": {"type": "string"}},
                    },
                },
            },
        },
        "request_id": {"type": "string"},
    },
}


def build() -> dict:
    from pydantic import SecretStr

    from services.gateway.app import create_app
    from shared.config import Settings

    app = create_app(Settings(assistant_api_key=SecretStr("unused")), orchestrator=None)
    spec = app.openapi()
    spec["info"]["description"] = (
        "Chat API of the Webee Rental assistant, called only by the Go backend. "
        "Auth: X-API-Key. Money: {amount: int VND, currency: VND}. Business dates "
        "YYYY-MM-DD in Asia/Ho_Chi_Minh; instants RFC 3339 UTC. Errors: "
        "{error: {code, message, fields}, request_id}."
    )
    spec.setdefault("components", {}).setdefault("schemas", {})["AssistantError"] = ERROR_SCHEMA
    spec["components"]["securitySchemes"] = {
        "ApiKey": {"type": "apiKey", "in": "header", "name": "X-API-Key"}
    }
    error_ref = {
        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/AssistantError"}}}
    }
    for path in ("/v1/chat", "/v1/chat/stream", "/v1/admin/reindex"):
        op = spec["paths"][path]["post"]
        op["security"] = [{"ApiKey": []}]
        op.setdefault("parameters", []).append(
            {
                "name": "X-Request-ID",
                "in": "header",
                "required": False,
                "schema": {"type": "string"},
            }
        )
        responses = op["responses"]
        responses.pop("422", None)  # validation errors are 400 in the website format
        for status, text in (
            ("400", "Invalid request or message too long"),
            ("401", "Missing or wrong X-API-Key"),
            ("413", "Body too large"),
            ("429", "Rate limited per session_id / user.ref"),
            ("503", "Assistant unavailable"),
            ("504", "Turn timed out"),
        ):
            responses[status] = {"description": text, **error_ref}
    stream = spec["paths"]["/v1/chat/stream"]["post"]
    stream["responses"]["200"] = {
        "description": (
            "SSE: `event: delta` {text} chunks, then one `event: done` with ChatResponse"
        ),
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
    }
    return spec


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = json.dumps(build(), indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if current != text:
            print("api/openapi.yaml is stale: run python scripts/export_openapi.py")
            return 1
        print("api/openapi.yaml is up to date")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
