"""Tools (Stage 7, step 3): JSON schemas for the LLM and their execution.

Website tools go through `CatalogProvider` (public endpoints only). Results are
trimmed to what an answer needs, so dialogs stay short (Stage 3.2, step 4) and
every number the assistant may say is present in the tool result of the turn.
`prepare_booking` never calls `POST /bookings`: it returns a `booking_prefill`
card that the frontend submits with the customer's own session.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Protocol

from pydantic import ValidationError

from services.orchestrator.contracts import ToolName
from services.size import SizeRequest
from services.size.recommender import RuleBasedSizeRecommender
from shared.clock import business_today
from shared.webee.errors import WebeeApiError
from shared.webee.models import (
    BookingInput,
    LegMode,
    OfferingDetail,
    OfferingKind,
    Quote,
)
from shared.webee.provider import CatalogProvider, calendar_window

MAX_SEARCH_RESULTS = 5
MAX_CALENDAR_DAYS_SHOWN = 7  # enough to answer; keeps prompts short

_BOOKING_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "package_id": {"type": "string"},
        "pickup_date": {"type": "string", "description": "YYYY-MM-DD, Asia/Ho_Chi_Minh"},
        "slot_id": {"type": "string", "description": "id from get_store_calendar"},
        "outbound": {"type": "string", "enum": ["STORE", "COURIER"]},
        "return": {"type": "string", "enum": ["STORE", "COURIER"]},
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["ITEM", "BUNDLE"]},
                    "offering_id": {"type": "string"},
                    "variant_id": {"type": "string", "description": "ITEM only"},
                    "selections": {
                        "type": "object",
                        "description": "BUNDLE only: component key -> variant id",
                        "additionalProperties": {"type": "string"},
                    },
                    "quantity": {"type": "integer", "minimum": 1},
                },
                "required": ["kind", "offering_id", "quantity"],
            },
        },
        "coupon_code": {"type": "string"},
    },
    "required": ["package_id", "pickup_date", "slot_id", "lines"],
}


def _fn(name: ToolName, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name.value,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _fn(
        ToolName.SEARCH_OFFERINGS,
        "Tìm mẫu trong catalog (không phân biệt dấu).",
        {
            "q": {"type": "string"},
            "category": {"type": "string", "description": "slug danh mục"},
            "kind": {"type": "string", "enum": ["ITEM", "BUNDLE"]},
            "size": {"type": "string"},
            "color": {"type": "string"},
        },
        [],
    ),
    _fn(
        ToolName.GET_OFFERING,
        "Chi tiết một mẫu: size còn cho thuê, giá theo gói, thành phần bộ, tiền bảo đảm.",
        {"kind": {"type": "string", "enum": ["ITEM", "BUNDLE"]}, "slug": {"type": "string"}},
        ["kind", "slug"],
    ),
    _fn(ToolName.LIST_PACKAGES, "Các gói thuê đang bán.", {}, []),
    _fn(
        ToolName.GET_STORE_CALENDAR,
        "Ngày mở cửa và khung giờ nhận/trả (tối đa 62 ngày).",
        {
            "from": {"type": "string", "description": "YYYY-MM-DD"},
            "to": {"type": "string", "description": "YYYY-MM-DD"},
            "outbound": {"type": "string", "enum": ["STORE", "COURIER"]},
        },
        [],
    ),
    _fn(ToolName.GET_FULFILLMENT_OPTIONS, "Hình thức nhận/trả, khu vực giao và phí.", {}, []),
    _fn(
        ToolName.CHECK_AVAILABILITY,
        "Kiểm tra còn hàng (chỉ để tham khảo đến khi đặt đơn).",
        _BOOKING_INPUT_SCHEMA["properties"],
        _BOOKING_INPUT_SCHEMA["required"],
    ),
    _fn(
        ToolName.GET_QUOTE,
        "Báo giá đủ các khoản: tiền thuê, giảm giá, tiền bảo đảm, tiền giữ lịch, phí giao nhận.",
        _BOOKING_INPUT_SCHEMA["properties"],
        _BOOKING_INPUT_SCHEMA["required"],
    ),
    _fn(ToolName.GET_PUBLIC_POLICY, "Các con số chính sách đang áp dụng.", {}, []),
    _fn(
        ToolName.SEARCH_POLICY,
        "Tìm đoạn tài liệu chính sách liên quan.",
        {"query": {"type": "string"}},
        ["query"],
    ),
    _fn(
        ToolName.RECOMMEND_SIZE,
        "Gợi ý size từ số đo (tham khảo, không phải cam kết còn hàng).",
        {
            "kind": {"type": "string", "enum": ["ITEM", "BUNDLE"]},
            "slug": {"type": "string"},
            "chieu_cao_cm": {"type": "integer"},
            "can_nang_kg": {"type": "integer"},
            "vong_nguc": {"type": "integer"},
            "vong_eo": {"type": "integer"},
            "vong_mong": {"type": "integer"},
        },
        ["kind", "slug"],
    ),
    _fn(
        ToolName.PREPARE_BOOKING,
        "Chuẩn bị thẻ đặt thuê cho khách tự xác nhận trên website (không tạo đơn).",
        _BOOKING_INPUT_SCHEMA["properties"],
        _BOOKING_INPUT_SCHEMA["required"],
    ),
]


class PolicySearchFn(Protocol):
    def __call__(self, query: str) -> dict: ...


def money(m) -> dict:
    return {"amount": m.amount, "currency": m.currency}


def compact_offering(o: OfferingDetail) -> dict:
    return {
        "kind": o.kind.value,
        "id": o.id,
        "slug": o.slug,
        "name": o.name,
        "description": o.description[:160],
        "variants": [{"id": v.id, "size": v.size, "color": v.color} for v in o.active_variants()],
        "components": [
            {
                "key": c.key,
                "item_name": c.item_name,
                "quantity": c.quantity,
                "options": [
                    {"id": v.id, "size": v.size, "color": v.color}
                    for v in c.options
                    if v.status.value == "ACTIVE"
                ],
            }
            for c in o.components
        ],
        "prices": [
            {
                "package_id": p.package.id,
                "label": p.package.label,
                "duration_hours": p.package.duration_hours,
                "price": money(p.price),
            }
            for p in o.prices
        ],
        "security_deposit": money(o.security_deposit),
    }


def compact_quote(q: Quote) -> dict:
    keep = (
        "rent_total discount_total reservation_deposit security_total delivery_outbound_fee "
        "delivery_return_fee due_to_confirm due_before_handover refundable_total"
    ).split()
    out: dict[str, Any] = {k: money(getattr(q, k)) for k in keep}
    out.update(
        {
            "lines": [{"label": ln.label, "quantity": ln.quantity} for ln in q.lines],
            "pickup_at": q.pickup_at.isoformat().replace("+00:00", "Z"),
            "due_at": q.due_at.isoformat().replace("+00:00", "Z"),
            "reservation_treatment": q.reservation_treatment.value
            if q.reservation_treatment
            else None,
            "hold_minutes": q.hold_minutes,
            "policy_version": q.policy_version,
        }
    )
    return out


class ToolRunner:
    """Executes tool calls and returns trimmed, JSON-ready results.

    Website refusals come back as `{"error": {"code", "message"}}` so the model
    or the router can explain them; network failures raise (template fallback).
    """

    def __init__(
        self,
        provider: CatalogProvider,
        *,
        policy_search: PolicySearchFn | None = None,
        size_recommender: RuleBasedSizeRecommender | None = None,
        today: date | None = None,
    ) -> None:
        self.provider = provider
        self.policy_search = policy_search
        self.size_recommender = size_recommender
        self.today = today

    def run(self, name: ToolName | str, args: dict[str, Any] | None = None) -> dict:
        name = ToolName(name)
        args = dict(args or {})
        try:
            return getattr(self, f"_{name.value}")(args)
        except WebeeApiError as exc:
            return {"error": {"code": exc.code, "message": exc.message}}
        except (ValidationError, ValueError, KeyError) as exc:
            return {"error": {"code": "tool.invalid_arguments", "message": str(exc)[:300]}}

    def _search_offerings(self, a: dict) -> dict:
        kind = OfferingKind(a["kind"]) if a.get("kind") else None
        page = self.provider.offerings(
            q=a.get("q"),
            category=a.get("category"),
            kind=kind,
            size=a.get("size"),
            color=a.get("color"),
            page_size=MAX_SEARCH_RESULTS,
        )
        return {
            "total": page.total,
            "items": [
                {
                    "kind": o.kind.value,
                    "id": o.id,
                    "slug": o.slug,
                    "name": o.name,
                    "from_price": money(o.from_price),
                    "from_package_label": o.from_package_label,
                    "sizes": o.sizes,
                }
                for o in page.items
            ],
        }

    def _get_offering(self, a: dict) -> dict:
        return compact_offering(self.provider.offering(OfferingKind(a["kind"]), a["slug"]))

    def _list_packages(self, a: dict) -> dict:
        return {
            "packages": [
                {"id": p.id, "code": p.code, "label": p.label, "duration_hours": p.duration_hours}
                for p in self.provider.packages()
                if p.status.value == "ACTIVE"
            ]
        }

    def _get_store_calendar(self, a: dict) -> dict:
        start = date.fromisoformat(a["from"]) if a.get("from") else (self.today or business_today())
        default_from, default_to = calendar_window(start, 14)
        end = date.fromisoformat(a["to"]) if a.get("to") else default_to
        outbound = LegMode(a["outbound"]) if a.get("outbound") else None
        cal = self.provider.store_calendar(from_=default_from, to=end, outbound=outbound)
        open_days = [d for d in cal.days if d.open and d.slots][:MAX_CALENDAR_DAYS_SHOWN]
        return {
            "min_date": cal.min_date.isoformat(),
            "max_date": cal.max_date.isoformat(),
            "days": [
                {
                    "date": d.date.isoformat(),
                    "slots": [{"id": s.id, "label": s.label} for s in d.slots],
                }
                for d in open_days
            ],
            "closed": [d.date.isoformat() for d in cal.days if not d.open],
        }

    def _get_fulfillment_options(self, a: dict) -> dict:
        f = self.provider.fulfillment_options()
        return {
            "outbound": [m.value for m in f.outbound],
            "return": [m.value for m in f.return_],
            "zones": [
                {
                    "name": z.name,
                    "wards": [{"code": w.code, "name": w.name} for w in z.wards],
                    "outbound_fee": money(z.outbound_fee),
                    "return_fee": money(z.return_fee),
                    "redelivery_fee": money(z.redelivery_fee),
                }
                for z in f.zones
            ],
        }

    def _check_availability(self, a: dict) -> dict:
        av = self.provider.check_availability(BookingInput.model_validate(a))
        return {
            "available": av.available,
            "shortages": [s.model_dump() for s in av.shortages],
            "pickup_at": av.pickup_at.isoformat().replace("+00:00", "Z"),
            "due_at": av.due_at.isoformat().replace("+00:00", "Z"),
        }

    def _get_quote(self, a: dict) -> dict:
        return compact_quote(self.provider.quote(BookingInput.model_validate(a)))

    def _get_public_policy(self, a: dict) -> dict:
        return self.provider.public_policy().model_dump(mode="json")

    def _search_policy(self, a: dict) -> dict:
        if self.policy_search is None:
            return {
                "error": {"code": "tool.unavailable", "message": "policy search is not configured"}
            }
        return self.policy_search(a["query"])

    def _recommend_size(self, a: dict) -> dict:
        if self.size_recommender is None:
            return {"error": {"code": "tool.unavailable", "message": "size charts not loaded"}}
        req = SizeRequest.model_validate(a)
        offering = self.provider.offering(req.kind, req.slug)
        result = self.size_recommender.recommend_for(offering, req)
        return {"offering_name": offering.name, **result.model_dump(mode="json")}

    def _prepare_booking(self, a: dict) -> dict:
        booking = BookingInput.model_validate(a)
        quote = self.provider.quote(booking)
        return {
            "booking_prefill": {
                "input": booking.to_wire(),
                "quote": quote.model_dump(mode="json"),
            }
        }
