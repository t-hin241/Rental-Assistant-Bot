from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from shared.clock import business_today, fixed_clock
from shared.money import format_money, format_vnd
from shared.webee.models import Money


@pytest.mark.parametrize(
    ("amount", "text"),
    [(0, "0đ"), (500, "500đ"), (450000, "450.000đ"), (1250000, "1.250.000đ"), (-1500, "-1.500đ")],
)
def test_format_vnd(amount, text):
    assert format_vnd(amount) == text


@pytest.mark.parametrize("bad", [450000.0, True, "450000"])
def test_format_vnd_rejects_non_int(bad):
    with pytest.raises(TypeError):
        format_vnd(bad)


def test_money_is_strict_int_vnd():
    assert format_money(Money(amount=135000, currency="VND")) == "135.000đ"
    with pytest.raises(ValidationError):
        Money.model_validate({"amount": 135000.5, "currency": "VND"})
    with pytest.raises(ValidationError):
        Money.model_validate({"amount": "135000", "currency": "VND"})
    with pytest.raises(ValidationError):
        Money.model_validate({"amount": 135000, "currency": "USD"})


@pytest.mark.parametrize(
    ("utc", "expected"),
    [
        # 16:59Z is 23:59 in Ho Chi Minh: still the same business day.
        (datetime(2026, 12, 19, 16, 59, tzinfo=UTC), date(2026, 12, 19)),
        # 17:00Z is midnight in Ho Chi Minh: next business day although UTC date is unchanged.
        (datetime(2026, 12, 19, 17, 0, tzinfo=UTC), date(2026, 12, 20)),
        # Crossing the year.
        (datetime(2026, 12, 31, 17, 30, tzinfo=UTC), date(2027, 1, 1)),
    ],
)
def test_business_today_uses_ho_chi_minh(utc, expected):
    assert business_today(fixed_clock(utc)) == expected


def test_fixed_clock_needs_aware_datetime():
    with pytest.raises(ValueError):
        fixed_clock(datetime(2026, 12, 20, 9, 0))  # noqa: DTZ001 - naive on purpose
