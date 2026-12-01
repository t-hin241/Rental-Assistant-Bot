import pytest
from pydantic import ValidationError

from services.gateway.schemas import MAX_MESSAGE_CHARS, ChatRequest, ChatResponse
from services.orchestrator.contracts import BookingStep, ToolName


def test_chat_request_from_plan_example():
    req = ChatRequest.model_validate(
        {
            "session_id": "c0a8b1c2d3",
            "message": "bộ Luffy nhận sáng 20/12 thuê 3 ngày được không",
            "user": {"ref": "5f1c", "authenticated": True},
            "context": {"offering": {"kind": "BUNDLE", "slug": "bo-luffy-wano"}},
            "event": None,
            "locale": "vi-VN",
        }
    )
    assert req.context.offering.slug == "bo-luffy-wano"


@pytest.mark.parametrize(
    "patch",
    [
        {"customer_email": "a@b.c"},  # unknown field: refused like the website does
        {"message": "x" * (MAX_MESSAGE_CHARS + 1)},
        {"user": {"ref": "r", "phone": "0901234567"}},
        {"locale": "en-US"},
    ],
)
def test_chat_request_is_strict(patch):
    with pytest.raises(ValidationError):
        ChatRequest.model_validate({"session_id": "c0a8b1c2d3", "message": "hi", **patch})


def test_chat_response_defaults():
    res = ChatResponse(
        session_id="c0a8b1c2d3", reply="Chào bạn", model_version="rental-assistant@0.1.0"
    )
    assert res.cards == [] and res.booking_prefill is None


def test_booking_flow_ends_with_handoff():
    assert list(BookingStep)[-1] is BookingStep.HANDOFF
    assert ToolName.PREPARE_BOOKING.value == "prepare_booking"
