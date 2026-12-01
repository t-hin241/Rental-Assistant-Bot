import pytest

from shared.logging import _scrub
from shared.pii import CARD_MASK, EMAIL_MASK, PHONE_MASK, redact_pii


@pytest.mark.parametrize(
    "phone",
    ["0901234567", "090 123 4567", "090.123.4567", "+84901234567", "84 90 123 4567"],
)
def test_masks_vietnamese_phone_numbers(phone):
    assert redact_pii(f"sđt mình là {phone} nhé") == f"sđt mình là {PHONE_MASK} nhé"


def test_masks_email_and_valid_card():
    text = "mail a.b+c@example.com, thẻ 4111 1111 1111 1111"
    assert redact_pii(text) == f"mail {EMAIL_MASK}, thẻ {CARD_MASK}"


@pytest.mark.parametrize(
    "safe",
    [
        "bộ này 450000 hay 450.000đ vậy",
        "nhận 20/12 trả 23/12",
        "mình cao 162 nặng 48kg",
        "mã đơn BK-7K2M9Q4X",
        "1234 5678 9012 3456",  # 16 digits failing Luhn: not a card
    ],
)
def test_keeps_non_pii_numbers(safe):
    assert redact_pii(safe) == safe


def test_log_scrub_hides_secrets_and_pii():
    event = {
        "event": "chat",
        "api_key": "k-123",
        "Authorization": "Bearer x",
        "message": "gọi 0901234567",
        "intent": "hoi_gia_thue",
    }
    out = _scrub(None, "info", dict(event))
    assert out["api_key"] == "[REDACTED]" and out["Authorization"] == "[REDACTED]"
    assert out["message"] == f"gọi {PHONE_MASK}"
    assert out["intent"] == "hoi_gia_thue"
