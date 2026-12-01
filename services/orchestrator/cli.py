"""Chat with the assistant in a terminal (Stage 8 deliverable).

    python -m services.orchestrator.cli                    # CATALOG_PROVIDER from .env
    CATALOG_PROVIDER=go_api python -m services.orchestrator.cli --trace

Type `/reset` for a new session, `/quit` to leave. `--trace` prints the tool
calls of each turn.
"""

from __future__ import annotations

import argparse
import json
import uuid

from services.gateway.schemas import ChatRequest
from services.orchestrator.factory import build_orchestrator
from shared.config import get_settings
from shared.logging import configure_logging


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", action="store_true")
    args = p.parse_args(argv)
    settings = get_settings()
    configure_logging("WARNING")
    bot = build_orchestrator(settings)
    session = uuid.uuid4().hex
    print(f"[{settings.catalog_provider.value}] gõ /quit để thoát, /reset để bắt đầu lại")
    while True:
        try:
            text = input("bạn> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if text == "/quit":
            return 0
        if text == "/reset":
            session = uuid.uuid4().hex
            continue
        res = bot.handle(ChatRequest(session_id=session, message=text))
        if args.trace and bot.last_turn:
            for name, call_args, result in bot.last_turn.calls:
                short = json.dumps(result, ensure_ascii=False)[:160]
                print(f"  · {name}({json.dumps(call_args, ensure_ascii=False)}) -> {short}")
        print(f"bot [{res.intent}]> {res.reply}")
        if res.booking_prefill:
            print("  [thẻ booking_prefill]", res.booking_prefill.input.to_wire())


if __name__ == "__main__":
    raise SystemExit(main())
