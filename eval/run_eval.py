"""System evaluation (Stage 9): `make eval` / `make eval-quick`.

    python -m eval.run_eval            # full
    python -m eval.run_eval --quick    # e2e subset + NLU, for every small change

Runs on CPU with what is deployed today (rule-based NLU, template replies, BM25
or hybrid policy search). E2E conversations use the synthetic fixtures and a
fixed clock so results are reproducible without the website. Writes
eval/reports/eval_<date>.{json,md} and eval/reports/latest.md, and lists every
metric that dropped compared with the previous JSON report.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from services.gateway.schemas import ChatRequest
from services.nlu.rules import classify
from services.orchestrator.chatlog import MemoryChatLogSink
from services.orchestrator.engine import Orchestrator
from services.orchestrator.factory import keyword_policy_search
from services.orchestrator.guardrails import check_numbers
from shared.clock import fixed_clock
from shared.config import REPO_ROOT
from shared.webee.models import BookingInput
from shared.webee.provider import FixtureCatalogProvider

E2E = REPO_ROOT / "eval" / "e2e" / "conversations.jsonl"
REPORTS = REPO_ROOT / "eval" / "reports"
SYNTHETIC = REPO_ROOT / "data" / "fixtures" / "synthetic"
CLOCK = fixed_clock(datetime(2026, 11, 30, 3, 0, tzinfo=UTC))
TARGETS = {  # Stage 9
    "intent_macro_f1_handwritten": 0.90,
    "tool_call_accuracy": 0.90,
    "invented_number_rate": 0.0,
    "booking_prefill_valid_rate": 0.95,
    "booking_completion_rate": 0.85,
    "latency_p95_ms_no_llm": 1000,
}
LOWER_IS_BETTER = {"invented_number_rate", "latency_p95_ms_no_llm", "mixed_up_amounts_rate"}


def macro_f1(gold: list[str], pred: list[str]) -> float:
    labels = sorted(set(gold))
    f1s = []
    for label in labels:
        tp = sum(g == p == label for g, p in zip(gold, pred, strict=True))
        fp = sum(p == label != g for g, p in zip(gold, pred, strict=True))
        fn = sum(g == label != p for g, p in zip(gold, pred, strict=True))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return round(sum(f1s) / len(f1s), 3)


def eval_nlu(path: Path) -> dict:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    gold = [r["intent"] for r in rows]
    pred = [classify(r["text"])[0].value for r in rows]
    acc = sum(g == p for g, p in zip(gold, pred, strict=True)) / len(rows)
    confusions = Counter((g, p) for g, p in zip(gold, pred, strict=True) if g != p)
    return {
        "n": len(rows),
        "accuracy": round(acc, 3),
        "macro_f1": macro_f1(gold, pred),
        "top_confusions": [f"{g} -> {p}: {n}" for (g, p), n in confusions.most_common(5)],
    }


def mixed_up(reply: str, results: list[dict]) -> bool:
    """A reservation amount named as security deposit, or vice versa, or a total
    called "giá thuê" (answer guardrails)."""
    from shared.money import format_vnd

    for r in results:
        if not isinstance(r, dict) or "reservation_deposit" not in r:
            continue
        res = format_vnd(r["reservation_deposit"]["amount"])
        sec = format_vnd(r["security_total"]["amount"])
        total = format_vnd(r["due_before_handover"]["amount"])
        if (
            f"bảo đảm: {res}" in reply
            or f"giữ lịch {sec}" in reply
            or f"giá thuê {total}" in reply.lower()
        ):
            return True
    return False


def eval_e2e(conversations: list[dict], provider) -> dict:
    bot = Orchestrator(
        provider,
        policy_search=keyword_policy_search(provider, require_approved=False, clock=CLOCK),
        chatlog=MemoryChatLogSink(),
        clock=CLOCK,
    )
    turns = passed = tool_ok = tool_total = invented = mixed = llm_turns = 0
    prefills = prefill_valid = 0
    bookings = bookings_done = 0
    latencies: list[float] = []
    failures: list[str] = []
    by_tag: dict[str, list[bool]] = defaultdict(list)
    for conv in conversations:
        session = f"eval-{conv['id']}"
        conv_ok = True
        got_prefill = False
        for i, turn in enumerate(conv["turns"]):
            expect = turn.get("expect", {})
            t0 = time.perf_counter()
            res = bot.handle(
                ChatRequest(
                    session_id=session,
                    message=turn["user"],
                    event=conv.get("event") if i == 0 else None,
                )
            )
            latencies.append((time.perf_counter() - t0) * 1000)
            trace = bot.last_turn
            names = [n for n, _, _ in trace.calls]
            turns += 1
            llm_turns += trace.used_llm
            if (
                not check_numbers(res.reply, trace.results, trace.message).ok
                or bot.chatlog.rows[-1].guardrail_blocked
            ):
                invented += 1
            mixed += mixed_up(res.reply, trace.results)
            problems = []
            if "intent" in expect and res.intent != expect["intent"]:
                problems.append(f"intent {res.intent} != {expect['intent']}")
            if "tools" in expect:
                tool_total += 1
                if all(t in names for t in expect["tools"]):
                    tool_ok += 1
                else:
                    problems.append(f"tools {names} missing {expect['tools']}")
            for t in expect.get("not_tools", []):
                if t in names:
                    problems.append(f"unexpected tool {t}")
            for s in expect.get("contains", []):
                if s not in res.reply:
                    problems.append(f"missing '{s}'")
            for s in expect.get("not_contains", []):
                if s in res.reply:
                    problems.append(f"contains '{s}'")
            if "prefill" in expect and (res.booking_prefill is not None) != expect["prefill"]:
                problems.append(f"prefill {res.booking_prefill is not None}")
            if res.booking_prefill is not None:
                got_prefill = True
                prefills += 1
                try:  # the website must accept the prefilled input: re-quote it
                    provider.quote(BookingInput.model_validate(res.booking_prefill.input.to_wire()))
                    prefill_valid += 1
                except Exception as exc:  # noqa: BLE001 - counted as invalid
                    problems.append(f"prefill rejected: {type(exc).__name__}")
            if problems:
                conv_ok = False
                failures.append(f"{conv['id']}#{i}: " + "; ".join(problems))
        passed += conv_ok
        for tag in conv.get("tags", []):
            by_tag[tag].append(conv_ok)
        if conv.get("booking"):
            bookings += 1
            bookings_done += got_prefill
    latencies.sort()
    return {
        "conversations": len(conversations),
        "conversations_passed": passed,
        "turns": turns,
        "tool_call_accuracy": round(tool_ok / tool_total, 3) if tool_total else None,
        "invented_number_rate": round(invented / turns, 4),
        "mixed_up_amounts_rate": round(mixed / turns, 4),
        "booking_prefill_valid_rate": round(prefill_valid / prefills, 3) if prefills else None,
        "booking_completion_rate": round(bookings_done / bookings, 3) if bookings else None,
        "no_llm_turn_rate": round(1 - llm_turns / turns, 3),
        "latency_p50_ms_no_llm": round(statistics.median(latencies), 1),
        "latency_p95_ms_no_llm": round(latencies[int(len(latencies) * 0.95)], 1),
        "pass_rate_by_tag": {t: round(sum(v) / len(v), 2) for t, v in sorted(by_tag.items())},
        "failures": failures,
    }


def flatten(report: dict) -> dict[str, float]:
    out = {}
    for section in ("nlu_handwritten", "nlu_generated", "e2e"):
        for k, v in report.get(section, {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"{section}.{k}"] = v
    return out


def regressions(current: dict, previous: dict | None) -> list[str]:
    if not previous:
        return []
    cur, prev = flatten(current), flatten(previous)
    out = []
    for key, value in cur.items():
        if key not in prev or key.endswith(("turns", "conversations", ".n")) or "latency" in key:
            continue
        worse = value > prev[key] if key.split(".")[-1] in LOWER_IS_BETTER else value < prev[key]
        if worse:
            out.append(f"{key}: {prev[key]} -> {value}")
    return out


def to_markdown(report: dict) -> str:
    e = report["e2e"]
    hw, gen = report["nlu_handwritten"], report.get("nlu_generated", {})
    rows = [
        ("Intent macro-F1 (test viết tay)", hw["macro_f1"], "≥ 0.90"),
        ("Intent accuracy (test viết tay)", hw["accuracy"], ""),
        ("Intent macro-F1 (test sinh từ template)", gen.get("macro_f1", "-"), ""),
        ("Tool-call accuracy (e2e)", e["tool_call_accuracy"], "≥ 0.90"),
        ("Tỉ lệ bịa số liệu", e["invented_number_rate"], "0%"),
        ("Tỉ lệ nhầm tiền bảo đảm / giữ lịch / giá thuê", e["mixed_up_amounts_rate"], "0%"),
        (
            "booking_prefill hợp lệ (POST /quotes chấp nhận)",
            e["booking_prefill_valid_rate"],
            "≥ 0.95",
        ),
        ("Hoàn thành kịch bản đặt thuê (tới prefill)", e["booking_completion_rate"], "≥ 0.85"),
        ("Lượt không gọi LLM", e["no_llm_turn_rate"], ""),
        ("Độ trễ p95, lượt không LLM (ms)", e["latency_p95_ms_no_llm"], "< 1000"),
        ("Hội thoại e2e đạt", f"{e['conversations_passed']}/{e['conversations']}", ""),
    ]
    lines = [
        f"# Eval {report['created_at'][:10]} ({'quick' if report['quick'] else 'full'})",
        "",
        f"Model: `{report['model_version']}`. Chưa có: Slot F1 và size (cần model Stage 4/5), "
        "Recall@3 xem `retrieval_*.md`, TTFT (chưa có LLM), chấm tay chất lượng.",
        "",
        "| Metric | Giá trị | Mục tiêu |",
        "|---|---|---|",
        *[f"| {a} | {b} | {c} |" for a, b, c in rows],
        "",
        "## Lỗi e2e",
        *([f"- {f}" for f in e["failures"]] or ["- (không có)"]),
        "",
        "## Nhầm lẫn intent (test viết tay)",
        *[f"- {c}" for c in hw["top_confusions"]],
        "",
        "## Tụt so với lần trước",
        *([f"- {r}" for r in report["regressions"]] or ["- (không có)"]),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true")
    args = p.parse_args(argv)
    conversations = [
        json.loads(x) for x in E2E.read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    if args.quick:
        conversations = conversations[:30]
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "quick": args.quick,
        "model_version": Orchestrator.__module__ and "rental-assistant@0.1.0+rules",
        "nlu_handwritten": eval_nlu(REPO_ROOT / "data" / "nlu" / "handwritten_test.jsonl"),
        "e2e": eval_e2e(conversations, FixtureCatalogProvider(SYNTHETIC)),
    }
    generated = REPO_ROOT / "data" / "processed" / "nlu_test.jsonl"
    if generated.is_file() and not args.quick:
        report["nlu_generated"] = eval_nlu(generated)
    REPORTS.mkdir(parents=True, exist_ok=True)
    previous = sorted(REPORTS.glob("eval_*.json"))
    report["regressions"] = regressions(
        report, json.loads(previous[-1].read_text()) if previous else None
    )
    stamp = report["created_at"][:19].replace(":", "")
    (REPORTS / f"eval_{stamp}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = to_markdown(report)
    (REPORTS / "latest.md").write_text(md, encoding="utf-8")
    print(md)
    return 1 if report["regressions"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
