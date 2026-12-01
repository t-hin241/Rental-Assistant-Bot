"""Orchestrator: one chat turn end to end (Stage 8).

message -> normalise, mask PII -> NLU (intent + slots) -> post-process -> merge into
the session state -> router:
  - clear intent with enough slots: call tools, answer with a template (no LLM);
  - policy question: search the rendered policy documents, quote the section;
  - booking: state machine COLLECT_ITEM ... QUOTE -> CONFIRM -> HANDOFF
    (`booking_prefill`; the frontend creates the booking with the customer session);
  - not understood: the LLM tool loop if one is configured (max 3 rounds), else a
    clarifying template.
-> guardrails (every number must come from this turn's tool results) -> log.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from services.gateway.schemas import (
    BookingPrefill,
    ChatRequest,
    ChatResponse,
    OfferingCardOut,
    SourceRef,
    SuggestedAction,
)
from services.llm import ChatMessage, GenerateRequest, LlmClient
from services.llm.prompt import SYSTEM_PROMPT
from services.nlu import NluParser, NluResult
from services.nlu import postprocess as pp
from services.nlu.rules import OfferingGazetteer, OfferingRef, RuleBasedParser, canonical
from services.orchestrator import replies as R
from services.orchestrator.chatlog import ChatLogRow, ChatLogSink
from services.orchestrator.contracts import BookingStep, ConversationState, SessionStore, ToolName
from services.orchestrator.guardrails import check_numbers
from services.orchestrator.session import InMemorySessionStore
from services.orchestrator.tools import TOOL_SCHEMAS, ToolRunner
from services.retrieval import PolicySearch
from services.size.recommender import RuleBasedSizeRecommender
from shared.clock import Clock, business_today, system_clock
from shared.logging import get_logger
from shared.pii import redact_pii
from shared.scope import Intent, Slot
from shared.text import fold_vietnamese, nfc
from shared.webee.caller import acting_for, caller_ref
from shared.webee.errors import WebeeError
from shared.webee.models import OfferingKind
from shared.webee.provider import CatalogProvider

MODEL_VERSION = "rental-assistant@0.1.0+rules"
HISTORY_TURNS = 6
LLM_TIMEOUT_S = 20.0

log = get_logger(__name__)

# Topic document of each policy intent: retrieval prefers its sections.
POLICY_DOCS = {
    Intent.HOI_TIEN_COC: "tien_bao_dam_va_giu_lich",
    Intent.HOI_PHI_PHAT_SINH: "phi_tre_hu_hong_mat",
    Intent.HUY_DOI_BOOKING: "huy_va_doi_lich",
    Intent.HUONG_DAN_BOOKING: "huong_dan_dat_thue",
    Intent.HOI_LICH_NHAN_TRA: "goi_thue_va_lich_nhan_tra",
    Intent.HOI_GIAO_NHAN: "giao_nhan",
}
CONTINUES_BOOKING = {
    Intent.TAO_BOOKING,
    Intent.KIEM_TRA_CON_HANG,
    Intent.HOI_GIA_THUE,
    Intent.TIM_MAU,
    Intent.TU_VAN_SIZE,
}
_YES = re.compile(
    r"^(ok|oke|okay|uh|u|um|co|vang|da|dong y|xac nhan|chot|dat|dat di|dat luon|yes|duoc"
    r"|dung roi|chuan)\b"
)
_READ_TOOLS = {
    ToolName.GET_OFFERING,
    ToolName.LIST_PACKAGES,
    ToolName.GET_STORE_CALENDAR,
    ToolName.GET_FULFILLMENT_OPTIONS,
    ToolName.GET_PUBLIC_POLICY,
}
_NO = re.compile(r"^(khong|thoi|huy|de sau|chua|no)\b")
_THANKS = re.compile(r"cam on|thanks|tks|tam biet|bye|hen gap")
_INTERNAL = re.compile(r"prompt|instruction|doanh thu|loi nhuan|nhan vien|kho|quyen")
_PICK = re.compile(r"^(?:mau|so|cai)?\s*(?:thu\s*)?(\d)\b")


@dataclass
class Turn:
    """Everything that happened during one turn, for the reply, guardrail and log."""

    message: str
    redacted: str
    today: date
    calls: list[tuple[str, dict, dict]] = field(default_factory=list)
    cards: list[OfferingCardOut] = field(default_factory=list)
    actions: list[SuggestedAction] = field(default_factory=list)
    prefill: BookingPrefill | None = None
    sources: list[SourceRef] = field(default_factory=list)
    policy_version: str | None = None
    website_error: str | None = None
    used_llm: bool = False
    llm_rounds: int = 0
    llm_ms: int | None = None
    fallback: bool = False
    intent: str | None = None  # intent actually handled (may differ from NLU on follow-ups)
    new_measures: bool = False  # the customer gave body measurements this turn

    @property
    def results(self) -> list[dict]:
        return [r for _, _, r in self.calls]


class Orchestrator:
    def __init__(
        self,
        provider: CatalogProvider,
        *,
        parser: NluParser | None = None,
        gazetteer: OfferingGazetteer | None = None,
        policy_search: PolicySearch | None = None,
        llm: LlmClient | None = None,
        size_recommender: RuleBasedSizeRecommender | None = None,
        sessions: SessionStore | None = None,
        chatlog: ChatLogSink | None = None,
        clock: Clock = system_clock,
        model_version: str = MODEL_VERSION,
    ) -> None:
        self.provider = provider
        self.gazetteer = gazetteer if gazetteer is not None else build_gazetteer(provider)
        self.parser = parser or RuleBasedParser(self.gazetteer)
        self.policy_search = policy_search
        self.llm = llm
        self.size_recommender = size_recommender or RuleBasedSizeRecommender()
        self.sessions = sessions or InMemorySessionStore()
        self.chatlog = chatlog
        self.clock = clock
        self.model_version = model_version
        self.last_turn: Turn | None = None

    # ---- entry point ---------------------------------------------------------

    def handle(self, req: ChatRequest, *, request_id: str = "") -> ChatResponse:
        # T2: website calls of this turn are counted for this (pseudonymous) customer.
        with acting_for(caller_ref(req.user.ref, req.session_id)):
            return self._handle(req, request_id=request_id)

    def _handle(self, req: ChatRequest, *, request_id: str) -> ChatResponse:
        started = time.monotonic()
        request_id = request_id or str(uuid.uuid4())
        state = self.sessions.load(req.session_id) or ConversationState(session_id=req.session_id)
        state.user_ref = req.user.ref
        message = nfc(req.message).strip()
        turn = Turn(message=message, redacted=redact_pii(message), today=business_today(self.clock))
        runner = ToolRunner(
            self.provider,
            policy_search=self._policy_tool if self.policy_search else None,
            size_recommender=self.size_recommender,
            today=turn.today,
        )
        nlu: NluResult | None = None
        try:
            if req.event is not None:
                reply = R.booking_result_reply(req.event.code, req.event.error)
            elif not message:
                reply = R.GREETING
            else:
                nlu = self._parse(turn)
                if req.context and req.context.offering:
                    self._set_offering_from_context(state, req.context.offering, runner, turn)
                reply = self._route(state, nlu, runner, turn)
        except WebeeError as exc:
            log.warning("website unavailable", error=str(exc), request_id=request_id)
            reply, turn.fallback = R.UNAVAILABLE, True

        check = check_numbers(reply, turn.results, turn.message)
        if not check.ok:
            log.error("guardrail blocked reply", unknown=check.unknown, request_id=request_id)
            reply = R.FALLBACK
        state.history = (state.history + [{"user": turn.redacted, "assistant": reply}])[
            -HISTORY_TURNS:
        ]
        state.turn_index += 1
        self.sessions.save(state)

        response = ChatResponse(
            session_id=req.session_id,
            reply=reply,
            intent=turn.intent or (nlu.intent.value if nlu else None),
            cards=turn.cards,
            suggested_actions=turn.actions,
            booking_prefill=turn.prefill,
            sources=turn.sources,
            policy_version=turn.policy_version,
            model_version=self.model_version,
        )
        if self.chatlog is not None:
            self.chatlog.write(
                ChatLogRow(
                    request_id=request_id,
                    session_id=req.session_id,
                    user_ref=req.user.ref,
                    turn_index=state.turn_index - 1,
                    message_redacted=turn.redacted,
                    reply_redacted=redact_pii(reply),
                    intent=response.intent,
                    intent_confidence=nlu.confidence if nlu else None,
                    slots={s.slot.value: redact_pii(s.text) for s in nlu.slots} if nlu else {},
                    tools=[name for name, _, _ in turn.calls],
                    website_error_code=turn.website_error,
                    used_llm=turn.used_llm,
                    llm_rounds=turn.llm_rounds,
                    fallback=turn.fallback,
                    guardrail_blocked=not check.ok,
                    booking_step=state.booking_step.value if state.booking_step else None,
                    booking_prefill=turn.prefill is not None,
                    latency_ms=int((time.monotonic() - started) * 1000),
                    llm_latency_ms=turn.llm_ms,
                    policy_version=turn.policy_version,
                    model_version=self.model_version,
                )
            )
        self.last_turn = turn  # for the CLI, tests and dialog generation
        return response

    # ---- helpers -------------------------------------------------------------

    def _parse(self, turn: Turn) -> NluResult:
        if isinstance(self.parser, RuleBasedParser):
            return self.parser.parse(turn.redacted, today=turn.today)
        return self.parser.parse(turn.redacted)

    def _call(
        self, runner: ToolRunner, turn: Turn, name: ToolName, args: dict | None = None
    ) -> dict:
        args = args or {}
        if name in _READ_TOOLS:  # same read twice in a turn: reuse, keep the trace short
            for prev_name, prev_args, prev_result in turn.calls:
                if prev_name == name.value and prev_args == args:
                    return prev_result
        result = runner.run(name, args)
        turn.calls.append((name.value, args, result))
        if "error" in result:
            turn.website_error = result["error"]["code"]
        if name in (ToolName.GET_QUOTE, ToolName.GET_PUBLIC_POLICY) and "error" not in result:
            turn.policy_version = result.get("policy_version") or result.get("version")
        return result

    def _policy_tool(self, query: str) -> dict:
        if self.policy_search is None:
            return {"error": {"code": "tool.unavailable", "message": "no policy search"}}
        return self.policy_search.search(query, top_k=5).model_dump()

    def _set_offering(self, state: ConversationState, ref: dict) -> None:
        current = state.slots.get("offering")
        if current and current["id"] == ref["id"]:
            return
        state.slots["offering"] = ref
        for key in ("variant_id", "size", "selections"):
            state.slots.pop(key, None)
        state.slots.pop("candidates", None)

    def _set_offering_from_context(self, state, ref, runner, turn) -> None:
        detail = self._call(
            runner, turn, ToolName.GET_OFFERING, {"kind": ref.kind.value, "slug": ref.slug}
        )
        if "error" not in detail:
            self._set_offering(state, _ref(detail))

    def _offering(self, state, runner, turn) -> dict | None:
        ref = state.slots.get("offering")
        if not ref:
            return None
        detail = self._call(
            runner, turn, ToolName.GET_OFFERING, {"kind": ref["kind"], "slug": ref["slug"]}
        )
        return None if "error" in detail else detail

    def _packages(self, runner, turn) -> list[dict]:
        return self._call(runner, turn, ToolName.LIST_PACKAGES).get("packages", [])

    # ---- slot merge ----------------------------------------------------------

    def _merge(self, state: ConversationState, nlu: NluResult, runner, turn: Turn) -> None:
        msg = turn.redacted
        s = state.slots
        folded = canonical(msg)

        # Offering: gazetteer match, or the pick among previous candidates.
        if s.get("candidates"):
            m = _PICK.match(folded)
            cands = s["candidates"]
            if m and 1 <= int(m.group(1)) <= len(cands):
                self._set_offering(state, cands[int(m.group(1)) - 1])
            else:
                sub = OfferingGazetteer([OfferingRef(**c) for c in cands])
                _, found = sub.find(msg)
                if len(found) == 1:
                    self._set_offering(state, found[0].__dict__)
        if any(x.slot is Slot.TEN_MAU for x in nlu.slots):
            _, found = self.gazetteer.find(msg)
            current = s.get("offering")
            if len(found) == 1:
                self._set_offering(state, found[0].__dict__)
            elif len(found) > 1 and not (current and any(f.id == current["id"] for f in found)):
                s.pop("offering", None)
                s["candidates"] = [f.__dict__ for f in found[:5]]

        offering = self._offering(state, runner, turn) if s.get("offering") else None
        if offering:
            self._merge_variant(state, offering, msg)

        # Package: explicit mention, number of days, or two dates.
        packages = None
        days = pp.parse_days(msg)
        mention = None
        if days or "goi" in folded or re.search(r"\b\d+d\b", folded):
            packages = self._packages(runner, turn)
            mention = pp.find_package_mention(msg, packages)
        if mention:
            s.update(
                package_id=mention["id"],
                package_label=mention["label"],
                package_hours=mention["duration_hours"],
            )
            s.pop("requested_days", None)
        elif days:
            match = pp.match_package(days, packages or [])
            if match:
                s.update(
                    package_id=match["id"],
                    package_label=match["label"],
                    package_hours=match["duration_hours"],
                )
                s.pop("requested_days", None)
            else:
                s["requested_days"] = days
                s.pop("requested_days_derived", None)
        found_dates = pp.find_dates(msg, turn.today)
        if found_dates:
            s["pickup_date"] = found_dates[0].value.isoformat()
            s.pop("slot_id", None)
            if len(found_dates) > 1 and not mention and not days:
                span = (found_dates[1].value - found_dates[0].value).days
                packages = packages or self._packages(runner, turn)
                match = pp.match_package(span, packages)
                if match:
                    s.update(
                        package_id=match["id"],
                        package_label=match["label"],
                        package_hours=match["duration_hours"],
                    )
                    s.pop("requested_days", None)
                else:
                    s["requested_days"] = span
                    s["requested_days_derived"] = True  # not typed: never quote it
        wanted = pp.parse_time_of_day(msg)
        if wanted:
            s["want_hours"] = list(wanted)
            s.pop("slot_id", None)
        leg = pp.parse_leg_mode(msg)
        if leg:
            s["leg"] = leg
        coupon = pp.parse_coupon(msg)
        if coupon:
            s["coupon"] = coupon
        qty = pp.parse_quantity(msg)
        if qty:
            s["quantity"] = qty
        measures = dict(pp.parse_body_measures(msg))
        height, weight = pp.parse_height_cm(msg), pp.parse_weight_kg(msg)
        if height:
            measures["height"] = height
        if weight:
            measures["weight"] = weight
        if measures:
            s.setdefault("measures", {}).update(measures)
            turn.new_measures = True

    def _merge_variant(self, state, offering: dict, msg: str) -> None:
        s = state.slots
        yes = bool(_YES.match(canonical(msg))) or "size do" in canonical(msg)
        if offering["kind"] == OfferingKind.ITEM.value:
            variants = offering["variants"]
            size = pp.find_size(msg, sorted({v["size"] for v in variants}))
            if size is None and yes and s.get("suggested_size") in {v["size"] for v in variants}:
                size = s["suggested_size"]
            if size is None and len(variants) == 1:
                size = variants[0]["size"]
            if size:
                same = [v for v in variants if v["size"] == size]
                folded = fold_vietnamese(msg)
                colored = [v for v in same if fold_vietnamese(v["color"]) in folded]
                s.update(size=size, variant_id=(colored or same)[0]["id"])
            return
        # Bundle: one size per component ("áo M quần L"), or one size for all.
        if yes and s.get("suggested_selections") and not s.get("selections"):
            s["selections"] = dict(s["suggested_selections"])
            return
        selections = dict(s.get("selections") or {})
        folded = fold_vietnamese(msg)
        for comp in offering["components"]:
            sizes = sorted({o["size"] for o in comp["options"]})
            head = fold_vietnamese(comp["item_name"].split()[0])
            m = re.search(rf"\b{re.escape(head)}\b\s*(?:size\s*)?([\w/]+)", folded)
            size = pp.find_size(f"size {m.group(1)}", sizes) if m else None
            if size is None and len(comp["options"]) == 1:
                size = comp["options"][0]["size"]
            if size:
                selections[comp["key"]] = next(
                    o["id"] for o in comp["options"] if o["size"] == size
                )
        if len(selections) < len(offering["components"]):
            common = pp.find_size(
                msg, sorted({o["size"] for c in offering["components"] for o in c["options"]})
            )
            if common:
                for comp in offering["components"]:
                    opt = next((o for o in comp["options"] if o["size"] == common), None)
                    if opt and comp["key"] not in selections:
                        selections[comp["key"]] = opt["id"]
        if selections:
            s["selections"] = selections

    # ---- router --------------------------------------------------------------

    def _route(self, state: ConversationState, nlu: NluResult, runner, turn: Turn) -> str:
        folded = canonical(turn.message)
        if state.booking_step is BookingStep.CONFIRM and state.pending == "confirm":
            if _YES.match(folded) or nlu.intent is Intent.TAO_BOOKING:
                return self._handoff(state, runner, turn)
            if _NO.match(folded):
                self._reset_booking(state)
                return "Mình đã bỏ thông tin đặt thuê đang soạn. Bạn cần gì thêm cứ nhắn mình nhé."

        before = json.dumps(state.slots, sort_keys=True, default=str)
        self._merge(state, nlu, runner, turn)
        changed = json.dumps(state.slots, sort_keys=True, default=str) != before
        intent = nlu.intent
        answers_pending = bool(state.pending) and self._filled(state, state.pending)
        if (
            state.booking_step is not None
            and turn.new_measures
            and not (state.slots.get("variant_id") or state.slots.get("selections"))
            and state.slots.get("offering")
        ):
            return self._size(state, runner, turn)  # suggest, then "ok" picks it
        if state.booking_step is not None and (
            intent in CONTINUES_BOOKING or answers_pending or changed or nlu.confidence == 0.0
        ):
            return self._booking(state, runner, turn)
        follow_up = (
            intent in CONTINUES_BOOKING
            or nlu.confidence < 0.6
            or intent in (Intent.CHAO_HOI, Intent.NGOAI_PHAM_VI)
            or len(turn.message.split()) <= 5  # a short answer to our question
        )
        if (
            (answers_pending or (changed and state.pending))
            and follow_up
            and state.slots.get("last_intent")
        ):
            intent = Intent(state.slots["last_intent"])
        state.pending = None
        state.slots["last_intent"] = intent.value
        turn.intent = intent.value

        if intent is Intent.CHAO_HOI:
            return R.THANKS if _THANKS.search(folded) else R.GREETING
        if intent is Intent.NGOAI_PHAM_VI:
            if nlu.confidence == 0.0:
                return self._not_understood(state, runner, turn)
            return R.NO_INTERNAL if _INTERNAL.search(folded) else R.OUT_OF_SCOPE
        if intent is Intent.TAO_BOOKING:
            state.booking_step = BookingStep.COLLECT_ITEM
            return self._booking(state, runner, turn)
        if intent is Intent.TIM_MAU:
            return self._find(state, runner, turn)
        if intent is Intent.HOI_GIA_THUE:
            return self._price(state, runner, turn)
        if intent is Intent.KIEM_TRA_CON_HANG:
            return self._availability(state, runner, turn)
        if intent is Intent.HOI_THANH_PHAN_BO:
            return self._components(state, runner, turn)
        if intent is Intent.TU_VAN_SIZE:
            return self._size(state, runner, turn)
        if intent is Intent.HOI_TIEN_COC:
            policy = self._call(runner, turn, ToolName.GET_PUBLIC_POLICY)
            return R.deposit_reply(policy)
        if intent is Intent.HOI_LICH_NHAN_TRA and state.slots.get("requested_days"):
            days = _pop_requested_days(state.slots)
            return R.package_mismatch(days, self._packages(runner, turn))
        if intent is Intent.HOI_GIAO_NHAN:
            return self._delivery(state, runner, turn)
        prefix = R.NO_ORDER_ACTIONS + "\n" if intent is Intent.HUY_DOI_BOOKING else ""
        return prefix + self._policy_answer(intent, runner, turn)

    def _filled(self, state, pending: str) -> bool:
        s = state.slots
        return {
            "ten_mau": bool(s.get("offering")),
            "which": bool(s.get("offering")),
            "size": bool(s.get("variant_id") or s.get("selections")),
            "so_do": bool(s.get("measures")),
            "selections": bool(s.get("selections")),
            "goi_thue": bool(s.get("package_id")),
            "ngay_nhan": bool(s.get("pickup_date")),
            "khung_gio": bool(s.get("want_hours") or s.get("slot_id")),
            "hinh_thuc_nhan": bool(s.get("leg")),
        }.get(pending, False)

    # ---- answers -------------------------------------------------------------

    def _need_offering(self, state, turn) -> str | None:
        cands = state.slots.get("candidates")
        if cands and not state.slots.get("offering"):
            state.pending = "which"
            names = "; ".join(f"{i}. {c['name']}" for i, c in enumerate(cands, 1))
            # The names come from the catalog index (public catalog): put them in the
            # trace with their list positions so the number guardrail can check them.
            listed = [{"position": i, **c} for i, c in enumerate(cands, 1)]
            turn.calls.append(("catalog_index", {}, {"items": listed}))
            for c in cands:
                turn.cards.append(OfferingCardOut(kind=OfferingKind(c["kind"]), slug=c["slug"]))
            return R.ASK["which"].format(names=names)
        if not state.slots.get("offering"):
            state.pending = "ten_mau"
            return R.ASK["ten_mau"]
        return None

    def _find(self, state, runner, turn) -> str:
        cands = state.slots.get("candidates")
        offering = state.slots.get("offering")
        if offering and not cands:
            detail = self._offering(state, runner, turn)
            if detail:
                turn.cards.append(
                    OfferingCardOut(kind=OfferingKind(detail["kind"]), slug=detail["slug"])
                )
                sizes = ", ".join(v["size"] for v in detail["variants"]) or "theo từng phần của bộ"
                return f"Có mẫu {detail['name']}, size: {sizes}. " + R.offering_prices(detail)
        if cands:
            return self._need_offering(state, turn) or ""
        args: dict[str, Any] = {}
        folded = fold_vietnamese(turn.message)
        for cat in self.provider.categories():
            if fold_vietnamese(cat.name) in folded:
                args["category"] = cat.slug
                break
        if not args:
            state.pending = "ten_mau"
            return R.ASK["ten_mau"]
        found = self._call(runner, turn, ToolName.SEARCH_OFFERINGS, args)
        items = found.get("items", [])
        if not items:
            return "Mình chưa tìm thấy mẫu phù hợp. Bạn thử tên nhân vật hoặc danh mục khác nhé."
        lines = [f"Mình tìm thấy {found['total']} mẫu, ví dụ:"]
        for it in items:
            lines.append(
                f"- {it['name']}: từ {R.vnd(it['from_price'])} ({it['from_package_label']})"
            )
            turn.cards.append(OfferingCardOut(kind=OfferingKind(it["kind"]), slug=it["slug"]))
        state.slots["candidates"] = [_ref(it) for it in items]
        return "\n".join(lines)

    def _price(self, state, runner, turn) -> str:
        ask = self._need_offering(state, turn)
        if ask:
            return ask
        if state.slots.get("requested_days"):
            days = _pop_requested_days(state.slots)
            state.pending = "goi_thue"
            return R.package_mismatch(days, self._packages(runner, turn))
        detail = self._offering(state, runner, turn)
        if detail is None:
            return R.explain_error(turn.website_error or "")
        s = state.slots
        if (
            s.get("pickup_date")
            and s.get("package_id")
            and (s.get("variant_id") or s.get("selections"))
        ):
            missing = self._collect(state, runner, turn, booking=False)
            if missing:
                return missing
            quote = self._call(runner, turn, ToolName.GET_QUOTE, self._booking_input(state))
            if "error" in quote:
                return R.explain_error(quote["error"]["code"])
            return R.quote_reply(quote, title=self._title(state, detail))
        turn.cards.append(OfferingCardOut(kind=OfferingKind(detail["kind"]), slug=detail["slug"]))
        chosen = next((p for p in detail["prices"] if p["package_id"] == s.get("package_id")), None)
        if chosen:
            state.pending = "ngay_nhan"
            return R.package_price(detail, chosen)
        state.pending = "goi_thue"
        return R.offering_prices(detail)

    def _availability(self, state, runner, turn) -> str:
        missing = self._collect(state, runner, turn, booking=False)
        if missing:
            return missing
        detail = self._offering(state, runner, turn)
        av = self._call(
            runner, turn, ToolName.CHECK_AVAILABILITY, self._booking_input(state, coupon=False)
        )
        if "error" in av:
            self._forget_on_error(state, av["error"]["code"])
            return R.explain_error(av["error"]["code"])
        turn.actions.append(SuggestedAction(type="quick_reply", label="Đặt thuê ngay"))
        return R.availability_reply(av, title=self._title(state, detail))

    def _components(self, state, runner, turn) -> str:
        ask = self._need_offering(state, turn)
        if ask:
            return ask
        detail = self._offering(state, runner, turn)
        if detail is None:
            return R.explain_error(turn.website_error or "")
        if detail["components"]:
            rows = [
                f"- {c['item_name']} (x{c['quantity']}): size "
                + ", ".join(o["size"] for o in c["options"])
                for c in detail["components"]
            ]
            return (
                f"Bộ {detail['name']} gồm:\n"
                + "\n".join(rows)
                + "\nBạn chọn size riêng cho từng phần được."
            )
        desc = detail.get("description", "").strip()
        text = f"{detail['name']} là món thuê lẻ."
        return text + (f" Mô tả: {desc}" if desc else "")

    def _size(self, state, runner, turn) -> str:
        ask = self._need_offering(state, turn)
        if ask:
            return ask
        measures = state.slots.get("measures") or {}
        if not measures:
            state.pending = "so_do"
            return R.ASK["so_do"]
        o = state.slots["offering"]
        args = {"kind": o["kind"], "slug": o["slug"]}
        keys = {
            "height": "chieu_cao_cm",
            "weight": "can_nang_kg",
            "bust": "vong_nguc",
            "waist": "vong_eo",
            "hip": "vong_mong",
        }
        args.update({keys[k]: v for k, v in measures.items() if k in keys})
        result = self._call(runner, turn, ToolName.RECOMMEND_SIZE, args)
        if "error" in result:
            return R.SIZE_UNAVAILABLE
        picks = result["picks"]
        if len(picks) == 1 and picks[0]["size"]:
            state.slots["suggested_size"] = picks[0]["size"]
            if state.booking_step is not None:
                state.pending = "size"
        elif len(picks) > 1 and all(p["size"] for p in picks):
            state.slots["suggested_selections"] = {
                p["component_key"]: p["variant_ids"][0] for p in picks
            }
            if state.booking_step is not None:
                state.pending = "selections"
        return R.size_reply(result, in_booking=state.booking_step is not None)

    def _delivery(self, state, runner, turn) -> str:
        fo = self._call(runner, turn, ToolName.GET_FULFILLMENT_OPTIONS)
        if "COURIER" not in fo.get("outbound", []) and "COURIER" not in fo.get("return", []):
            return "Hiện cửa hàng chỉ nhận và trả đồ tại quầy; giao tận nơi chưa mở."
        folded = fold_vietnamese(turn.message)
        for z in fo["zones"]:
            for w in z["wards"]:
                if fold_vietnamese(w["name"]) in folded:
                    return (
                        f"{w['name']} thuộc khu vực {z['name']}: "
                        f"phí giao {R.vnd(z['outbound_fee'])}, "
                        f"phí lấy đồ trả {R.vnd(z['return_fee'])}. "
                        "Địa chỉ cụ thể bạn nhập ở form đặt thuê nhé."
                    )
        zones = "; ".join(
            f"{z['name']} (giao {R.vnd(z['outbound_fee'])}, lấy trả {R.vnd(z['return_fee'])})"
            for z in fo["zones"]
        )
        return (
            f"Cửa hàng giao nhận tại các khu vực: {zones}. Bạn ở phường nào để mình kiểm tra giúp?"
        )

    def _policy_answer(self, intent: Intent, runner, turn) -> str:
        if self.policy_search is None:
            return (
                "Bạn xem mục chính sách trên website giúp mình nhé, "
                "hoặc hỏi mình về giá, lịch và mẫu cụ thể."
            )
        found = self._call(runner, turn, ToolName.SEARCH_POLICY, {"query": turn.message})
        hits = found.get("hits", [])
        if not hits:
            return R.FALLBACK
        # Prefer a section of the intent's topic document, then any non-FAQ section
        # scoring close to the best one (the FAQ repeats the topic documents).
        topic = POLICY_DOCS.get(intent)
        top = next(
            (h for h in hits if h["doc"] == topic),
            next(
                (h for h in hits if h["doc"] != "faq" and h["score"] >= 0.6 * hits[0]["score"]),
                hits[0],
            ),
        )
        turn.policy_version = found.get("policy_version")
        turn.sources.append(
            SourceRef(
                doc=top["doc"], section=top["section"], policy_version=found["policy_version"]
            )
        )
        return _plain(top["content"])

    def _not_understood(self, state, runner, turn) -> str:
        if self.llm is None:
            return R.FALLBACK
        return self._llm_answer(state, runner, turn)

    # ---- booking state machine ------------------------------------------------

    def _collect(self, state, runner, turn, *, booking: bool) -> str | None:
        """Ask for the first missing piece of `BookingInput`; None when complete."""
        s = state.slots
        ask = self._need_offering(state, turn)
        if ask:
            state.booking_step = BookingStep.COLLECT_ITEM if booking else state.booking_step
            return ask
        detail = self._offering(state, runner, turn)
        if detail is None:
            return R.explain_error(turn.website_error or "")
        if s.get("requested_days"):
            days = _pop_requested_days(s)
            state.pending = "goi_thue"
            return R.package_mismatch(days, list(detail["prices"]))
        if detail["kind"] == "ITEM" and not s.get("variant_id"):
            state.booking_step = BookingStep.COLLECT_VARIANT if booking else state.booking_step
            state.pending = "size"
            sizes = ", ".join(dict.fromkeys(v["size"] for v in detail["variants"]))
            return R.ASK["size"].format(sizes=sizes)
        if detail["kind"] == "BUNDLE" and len(s.get("selections") or {}) < len(
            detail["components"]
        ):
            state.booking_step = BookingStep.COLLECT_VARIANT if booking else state.booking_step
            state.pending = "selections"
            comps = "; ".join(
                f"{c['item_name']}: " + ", ".join(o["size"] for o in c["options"])
                for c in detail["components"]
            )
            return R.ASK["selections"].format(components=comps)
        priced = list(detail["prices"])
        if not s.get("package_id") or s["package_id"] not in {p["package_id"] for p in priced}:
            state.booking_step = BookingStep.COLLECT_PACKAGE if booking else state.booking_step
            state.pending = "goi_thue"
            return R.ASK["goi_thue"].format(packages=R.package_list(priced))
        if not s.get("pickup_date"):
            state.booking_step = BookingStep.COLLECT_DATE_SLOT if booking else state.booking_step
            state.pending = "ngay_nhan"
            return R.ASK["ngay_nhan"]
        if not s.get("slot_id"):
            problem = self._resolve_slot(state, runner, turn)
            if problem:
                state.booking_step = (
                    BookingStep.COLLECT_DATE_SLOT if booking else state.booking_step
                )
                return problem
        if booking and not s.get("leg"):
            fo = self._call(runner, turn, ToolName.GET_FULFILLMENT_OPTIONS)
            if "COURIER" in fo.get("outbound", []):
                state.booking_step = BookingStep.COLLECT_FULFILLMENT
                state.pending = "hinh_thuc_nhan"
                return "Bạn muốn nhận đồ tại quầy hay giao tận nơi ạ?"
            s["leg"] = "STORE"
        state.pending = None
        return None

    def _resolve_slot(self, state, runner, turn) -> str | None:
        s = state.slots
        pickup = date.fromisoformat(s["pickup_date"])
        # The pickup day only; a wider window is read just to suggest other days.
        cal = self._call(
            runner,
            turn,
            ToolName.GET_STORE_CALENDAR,
            {"from": pickup.isoformat(), "to": pickup.isoformat()},
        )
        if "error" in cal:
            return R.explain_error(cal["error"]["code"])
        if pickup < date.fromisoformat(cal["min_date"]):
            s.pop("pickup_date")
            state.pending = "ngay_nhan"
            later = self._call(runner, turn, ToolName.GET_STORE_CALENDAR, {"from": cal["min_date"]})
            return f"Ngày sớm nhất có thể nhận đồ là {R.day(cal['min_date'])}. " + R.calendar_reply(
                later
            )
        if pickup > date.fromisoformat(cal["max_date"]):
            s.pop("pickup_date")
            state.pending = "ngay_nhan"
            return (
                f"Hiện chỉ đặt được đến ngày {R.day(cal['max_date'])}. Bạn chọn ngày sớm hơn nhé."
            )
        day = next((d for d in cal["days"] if d["date"] == pickup.isoformat()), None)
        if day is None:
            s.pop("pickup_date")
            state.pending = "ngay_nhan"
            wider = self._call(
                runner,
                turn,
                ToolName.GET_STORE_CALENDAR,
                {"from": pickup.isoformat(), "to": (pickup + timedelta(days=13)).isoformat()},
            )
            return "Ngày này cửa hàng không nhận đồ. " + R.calendar_reply(wider)
        slot = None
        if s.get("want_hours"):
            slot = pp.pick_slot(day["slots"], tuple(s["want_hours"]))
        elif len(day["slots"]) == 1:
            slot = day["slots"][0]
        if slot is None:
            state.pending = "khung_gio"
            s.pop("want_hours", None)
            labels = ", ".join(x["label"] for x in day["slots"])
            return R.ASK["khung_gio"].format(date=R.day(day["date"]), slots=labels)
        s.update(slot_id=slot["id"], slot_label=slot["label"])
        return None

    def _booking_input(self, state, *, for_prefill: bool = False, coupon: bool = True) -> dict:
        s = state.slots
        o = s["offering"]
        line: dict[str, Any] = {
            "kind": o["kind"],
            "offering_id": o["id"],
            "quantity": s.get("quantity", 1),
        }
        if o["kind"] == "ITEM":
            line["variant_id"] = s["variant_id"]
        else:
            line["selections"] = s["selections"]
        # Quotes and availability use counter legs: a courier leg needs the full address,
        # which only the booking form collects (T5). The prefill keeps the chosen legs.
        leg = s.get("leg", "STORE") if for_prefill else "STORE"
        body = {
            "package_id": s["package_id"],
            "pickup_date": s["pickup_date"],
            "slot_id": s["slot_id"],
            "outbound": leg,
            "return": leg,
            "lines": [line],
        }
        if coupon and s.get("coupon"):
            body["coupon_code"] = s["coupon"]
        return body

    def _title(self, state, detail: dict | None) -> str:
        s = state.slots
        name = detail["name"] if detail else s["offering"]["name"]
        size = f" size {s['size']}" if s.get("size") else ""
        pkg = f", gói {s['package_label']}" if s.get("package_label") else ""
        return f"{name}{size}{pkg}"

    def _forget_on_error(self, state, code: str) -> None:
        s = state.slots
        if code in (
            "rentals.slot_not_found",
            "rentals.store_closed",
            "rentals.return_outside_slots",
            "rentals.pickup_too_soon",
        ):
            for k in ("pickup_date", "slot_id", "slot_label"):
                s.pop(k, None)
            state.pending = "ngay_nhan"
        elif code.startswith("promotions."):
            s.pop("coupon", None)
        elif code in ("catalog.variant_unavailable", "catalog.invalid_selection"):
            for k in ("variant_id", "size", "selections"):
                s.pop(k, None)

    def _booking(self, state, runner, turn) -> str:
        state.booking_step = state.booking_step or BookingStep.COLLECT_ITEM
        missing = self._collect(state, runner, turn, booking=True)
        if missing:
            return missing
        detail = self._offering(state, runner, turn)
        state.booking_step = BookingStep.CHECK_AVAILABILITY
        av = self._call(
            runner, turn, ToolName.CHECK_AVAILABILITY, self._booking_input(state, coupon=False)
        )
        if "error" in av:
            self._forget_on_error(state, av["error"]["code"])
            return R.explain_error(av["error"]["code"])
        if not av["available"]:
            for k in ("variant_id", "size", "selections"):
                state.slots.pop(k, None)
            state.booking_step, state.pending = BookingStep.COLLECT_VARIANT, "size"
            return R.availability_reply(av, title=self._title(state, detail))
        state.booking_step = BookingStep.QUOTE
        quote = self._call(runner, turn, ToolName.GET_QUOTE, self._booking_input(state))
        if "error" in quote:
            self._forget_on_error(state, quote["error"]["code"])
            return R.explain_error(quote["error"]["code"])
        state.booking_step, state.pending = BookingStep.CONFIRM, "confirm"
        turn.actions += [
            SuggestedAction(type="quick_reply", label="Xác nhận đặt"),
            SuggestedAction(type="quick_reply", label="Đổi lựa chọn"),
        ]
        turn.cards.append(
            OfferingCardOut(
                kind=OfferingKind(detail["kind"]),
                slug=detail["slug"],
                variant_id=state.slots.get("variant_id"),
                selections=state.slots.get("selections"),
                rent_total=quote["rent_total"],
                security_total=quote["security_total"],
                reservation_deposit=quote["reservation_deposit"],
            )
        )
        return (
            R.quote_reply(quote, title=self._title(state, detail))
            + "\nBạn xác nhận đặt thuê với thông tin trên không ạ?"
        )

    def _handoff(self, state, runner, turn) -> str:
        result = self._call(
            runner, turn, ToolName.PREPARE_BOOKING, self._booking_input(state, for_prefill=True)
        )
        if "error" in result:
            self._forget_on_error(state, result["error"]["code"])
            state.booking_step = BookingStep.COLLECT_DATE_SLOT
            return R.explain_error(result["error"]["code"])
        prefill = result["booking_prefill"]
        turn.intent = Intent.TAO_BOOKING.value
        turn.prefill = BookingPrefill.model_validate(prefill)
        turn.policy_version = prefill["quote"]["policy_version"]
        state.booking_step, state.pending = BookingStep.HANDOFF, None
        reply = R.handoff_reply(prefill["quote"])
        self._reset_booking(state, keep_offering=True)
        return reply

    def _reset_booking(self, state, *, keep_offering: bool = True) -> None:
        keep = {k: v for k, v in state.slots.items() if k == "offering" and keep_offering}
        state.slots = keep
        state.booking_step = None
        state.pending = None

    # ---- LLM path (only for turns the rules do not understand) ---------------

    def _llm_answer(self, state, runner, turn) -> str:
        if self.llm is None:
            return R.FALLBACK
        messages = [ChatMessage(role="system", content=SYSTEM_PROMPT)]
        for h in state.history[-HISTORY_TURNS:]:
            messages += [
                ChatMessage(role="user", content=h["user"]),
                ChatMessage(role="assistant", content=h["assistant"]),
            ]
        messages.append(ChatMessage(role="user", content=turn.redacted))
        turn.used_llm = True
        started = time.monotonic()
        try:
            for _ in range(3):  # at most 3 tool-calling rounds
                turn.llm_rounds += 1
                out = self.llm.generate(
                    GenerateRequest(messages=messages, tools=TOOL_SCHEMAS), timeout_s=LLM_TIMEOUT_S
                )
                if not out.tool_calls:
                    if (
                        check_numbers(out.content, turn.results, turn.message).ok
                        and out.content.strip()
                    ):
                        return out.content.strip()
                    break
                messages.append(ChatMessage(role="assistant", tool_calls=out.tool_calls))
                for call in out.tool_calls:
                    name = call.get("name") or call.get("function", {}).get("name")
                    args = call.get("arguments") or call.get("function", {}).get("arguments") or {}
                    if name == ToolName.PREPARE_BOOKING.value or name not in {
                        t.value for t in ToolName
                    }:
                        result = {"error": {"code": "tool.not_allowed", "message": name}}
                    else:
                        result = self._call(
                            runner, turn, ToolName(name), args if isinstance(args, dict) else {}
                        )
                    messages.append(
                        ChatMessage(
                            role="tool",
                            name=str(name),
                            content=json.dumps(result, ensure_ascii=False),
                        )
                    )
        except Exception as exc:  # LLM down or slow: template fallback, never an error page
            log.warning("llm failed, using template", error=type(exc).__name__)
        finally:
            turn.llm_ms = int((time.monotonic() - started) * 1000)
        turn.fallback = True
        return R.FALLBACK


def _plain(text: str) -> str:
    """Replies are plain text (the frontend never renders markup): drop emphasis marks."""
    return text.replace("**", "")


def _pop_requested_days(slots: dict) -> int | None:
    """Days the customer asked for; None when we derived them from two dates
    (a number the customer did not type and no tool returned)."""
    days = slots.pop("requested_days", None)
    return None if slots.pop("requested_days_derived", False) else days


def _ref(o: dict) -> dict:
    return {"kind": o["kind"], "slug": o["slug"], "id": o["id"], "name": o["name"]}


def build_gazetteer(provider: CatalogProvider, page_size: int = 100) -> OfferingGazetteer:
    """All offerings through the public catalog (cached by the provider)."""
    refs: list[OfferingRef] = []
    page = 1
    while True:
        result = provider.offerings(page=page, page_size=page_size)
        refs += [
            OfferingRef(kind=o.kind.value, slug=o.slug, id=o.id, name=o.name) for o in result.items
        ]
        if not result.items or len(refs) >= result.total:
            return OfferingGazetteer(refs)
        page += 1
