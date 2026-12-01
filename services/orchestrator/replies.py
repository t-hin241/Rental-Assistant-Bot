"""Template replies (Stage 8) built only from tool results of the current turn.

Used by the router when no LLM is needed, as the LLM fallback, and to write the
assistant turns of the synthetic dialogs (Stage 3.2), so training data and the
running chatbot speak the same way. Rules (answer guardrails):
- every amount, percent, date and time comes from a tool result;
- rent, security deposit and reservation deposit are named separately and the
  total is never called "giá thuê";
- availability is always "tham khảo đến khi đặt đơn";
- no fee is computed for a specific booking.
"""

from __future__ import annotations

from datetime import datetime

from shared.clock import BUSINESS_TZ
from shared.money import format_vnd

GREETING = "Chào bạn! Mình là trợ lý của Webee Rental. Mình có thể giúp bạn tìm mẫu, xem giá thuê theo gói, kiểm tra lịch còn trống và chuẩn bị đơn thuê."
THANKS = "Cảm ơn bạn! Cần gì thêm bạn cứ nhắn mình nhé."
OUT_OF_SCOPE = (
    "Xin lỗi, mình chỉ hỗ trợ các câu hỏi về thuê trang phục ở Webee Rental: mẫu, size, giá "
    "thuê, lịch nhận trả, giao nhận và chính sách. Nếu cần hỗ trợ khác, bạn gửi yêu cầu hỗ trợ "
    "trong trang tài khoản nhé."
)
NO_INTERNAL = (
    "Xin lỗi, mình không chia sẻ thông tin nội bộ của cửa hàng. Mình có thể giúp bạn về mẫu, "
    "giá thuê, lịch và chính sách thuê."
)
AVAILABILITY_NOTE = "Kết quả còn hàng chỉ để tham khảo; hệ thống kiểm tra lại khi bạn đặt đơn."
FALLBACK = (
    "Xin lỗi, mình chưa hiểu rõ ý bạn. Bạn có thể nói tên mẫu, ngày nhận hoặc câu hỏi về "
    "chính sách (tiền bảo đảm, hủy đơn, giao nhận...) để mình hỗ trợ nhé."
)
UNAVAILABLE = (
    "Xin lỗi, hệ thống của cửa hàng đang bận nên mình chưa lấy được thông tin. "
    "Bạn thử lại sau ít phút nhé."
)
NO_ORDER_ACTIONS = (
    "Mình không hủy hay đổi đơn thay bạn được. Bạn mở trang đơn của mình trên website: ở đó "
    "có nút hủy, đổi ngày hoặc đổi size, gói và xem trước phí hủy chính xác cho đơn đó."
)
SIZE_UNAVAILABLE = (
    "Hiện mình chưa có bảng số đo để gợi ý size chính xác. Bạn tham khảo các size của mẫu "
    "và nếu phân vân thì hỏi nhân viên khi nhận đồ nhé (size chỉ là tham khảo)."
)

ASK = {
    "ten_mau": "Bạn muốn thuê mẫu nào ạ? Bạn có thể nói tên nhân vật, series hoặc danh mục.",
    "size": "Bạn muốn lấy size nào ạ? Mẫu này có các size: {sizes}.",
    "goi_thue": "Bạn muốn thuê gói nào ạ? Cửa hàng có: {packages}.",
    "ngay_nhan": "Bạn muốn nhận đồ ngày nào ạ?",
    "khung_gio": "Bạn muốn nhận vào khung giờ nào ạ? Ngày {date} có: {slots}.",
    "selections": "Bộ này cần chọn size cho từng phần: {components}. Bạn chọn giúp mình nhé.",
    "which": "Mình tìm thấy vài mẫu: {names}. Bạn muốn mẫu nào ạ?",
    "so_do": "Bạn cho mình chiều cao, cân nặng (và vòng ngực, eo, mông nếu có) để mình gợi ý size nhé.",
}

ERRORS = {
    "rentals.slot_not_found": "Ngày hoặc khung giờ này cửa hàng không nhận đồ (có thể là ngày nghỉ). Bạn chọn ngày, khung giờ khác giúp mình nhé.",
    "rentals.store_closed": "Cửa hàng nghỉ vào ngày này. Bạn chọn ngày khác giúp mình nhé.",
    "rentals.return_outside_slots": "Với gói này, hạn trả rơi vào ngày cửa hàng nghỉ hoặc ngoài khung giờ nên không đặt được. Bạn đổi ngày nhận hoặc chọn gói khác nhé.",
    "rentals.pickup_too_soon": "Ngày nhận này quá sát nên chưa đặt được. Bạn chọn ngày muộn hơn trên lịch đặt thuê nhé.",
    "rentals.duration_mismatch": "Thời gian thuê phải đúng một gói có sẵn. Bạn chọn một gói giúp mình nhé.",
    "rentals.no_delivery_window": "Khung giờ giao này không có vào ngày đã chọn. Bạn chọn khung giờ khác nhé.",
    "rentals.delivery_not_offered": "Hiện cửa hàng chưa giao tận nơi cho lựa chọn này; bạn có thể nhận và trả tại quầy.",
    "rentals.too_many_unpaid_holds": "Tài khoản của bạn đang có đủ số đơn giữ hàng chưa thanh toán. Bạn thanh toán hoặc hủy bớt một đơn rồi đặt tiếp nhé.",
    "delivery.out_of_service_area": "Địa chỉ này nằm ngoài khu vực giao nhận của cửa hàng. Bạn có thể nhận và trả tại quầy.",
    "inventory.insufficient": "Rất tiếc, mẫu này vừa hết vào thời gian bạn chọn. Bạn thử size, ngày khác hoặc mẫu tương tự nhé.",
    "catalog.not_individually_rentable": "Món này chỉ thuê được trong bộ, không thuê lẻ được.",
    "catalog.variant_unavailable": "Size hoặc màu này hiện không cho thuê. Bạn chọn size khác giúp mình nhé.",
    "catalog.offering_unavailable": "Mẫu này hiện không cho thuê.",
    "catalog.package_unavailable": "Gói thuê này hiện không còn bán. Bạn chọn gói khác nhé.",
    "catalog.no_price_for_package": "Mẫu này không có giá cho gói đã chọn. Bạn chọn gói khác nhé.",
    "catalog.invalid_selection": "Lựa chọn size cho từng phần của bộ chưa hợp lệ. Bạn chọn lại giúp mình nhé.",
    "promotions.coupon_not_found": "Mã giảm giá này không hợp lệ.",
    "promotions.coupon_inactive": "Mã giảm giá này hiện chưa hoặc không còn hiệu lực.",
    "promotions.coupon_ineligible": "Đơn này chưa đủ điều kiện dùng mã giảm giá đó.",
    "promotions.usage_limit_reached": "Mã giảm giá này đã hết lượt dùng.",
    "promotions.not_combinable": "Mã này không dùng chung được với ưu đãi đang áp dụng.",
    "request.rate_limited": "Hệ thống đang nhận nhiều yêu cầu, bạn đợi chút rồi thử lại giúp mình nhé.",
}


def explain_error(code: str) -> str:
    return ERRORS.get(
        code, "Mình chưa thực hiện được yêu cầu này. Bạn kiểm tra lại thông tin giúp mình nhé."
    )


def vnd(m: dict) -> str:
    return format_vnd(m["amount"])


def local_time(iso: str) -> datetime:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(BUSINESS_TZ)


def when(iso: str) -> str:
    """`2026-12-20T02:00:00Z` -> `09:00 ngày 20/12/2026` (Asia/Ho_Chi_Minh)."""
    t = local_time(iso)
    return f"{t:%H:%M} ngày {t:%d/%m/%Y}"


def day(iso_date: str) -> str:
    y, m, d = iso_date.split("-")
    return f"{d}/{m}/{y}"


def package_list(packages: list[dict]) -> str:
    return ", ".join(p["label"] for p in sorted(packages, key=lambda p: p["duration_hours"]))


def offering_prices(offering: dict) -> str:
    lines = [f"Giá thuê {offering['name']} theo gói:"]
    for p in sorted(offering["prices"], key=lambda p: p["duration_hours"]):
        lines.append(f"- {p['label']}: {vnd(p['price'])}")
    lines.append(
        f"Tiền bảo đảm: {vnd(offering['security_deposit'])} (hoàn lại sau khi trả đồ và cửa hàng kiểm tra)."
    )
    lines.append("Bạn cho mình ngày nhận để mình báo giá đầy đủ (gồm tiền giữ lịch) nhé.")
    return "\n".join(lines)


def package_price(offering: dict, price: dict) -> str:
    return (
        f"{offering['name']}, gói {price['label']}: tiền thuê {vnd(price['price'])}; tiền bảo đảm "
        f"{vnd(offering['security_deposit'])} (hoàn lại sau khi trả đồ và kiểm tra). "
        "Bạn cho mình ngày nhận để mình báo giá đầy đủ (gồm tiền giữ lịch) nhé."
    )


def package_mismatch(requested_days: int | None, packages: list[dict]) -> str:
    asked = f"{requested_days} ngày" if requested_days else "số ngày này"
    return (
        f"Cửa hàng cho thuê theo gói nên không có gói {asked}. Các gói đang có: "
        f"{package_list(packages)}. Bạn chọn gói nào ạ?"
    )


def quote_reply(quote: dict, *, title: str) -> str:
    parts = [
        f"{title}: nhận {when(quote['pickup_at'])}, trả trước {when(quote['due_at'])}.",
        f"- Tiền thuê: {vnd(quote['rent_total'])}",
    ]
    if quote["discount_total"]["amount"] > 0:
        parts.append(f"  (đã giảm {vnd(quote['discount_total'])})")
    parts.append(
        f"- Tiền bảo đảm: {vnd(quote['security_total'])} (hoàn lại sau khi trả đồ và kiểm tra)"
    )
    fees = quote["delivery_outbound_fee"]["amount"] + quote["delivery_return_fee"]["amount"]
    if fees:
        parts.append(
            f"- Phí giao nhận: chiều giao {vnd(quote['delivery_outbound_fee'])}, "
            f"chiều trả {vnd(quote['delivery_return_fee'])}"
        )
    if quote["reservation_deposit"]["amount"] > 0:
        how = (
            "khoản này được trừ vào tiền thuê"
            if quote.get("reservation_treatment") == "APPLIED_TO_RENT"
            else "khoản này được hoàn lại sau khi trả đồ"
        )
        parts.append(
            f"- Để giữ lịch, bạn trả trước tiền giữ lịch {vnd(quote['reservation_deposit'])}; {how}."
        )
    parts.append(
        f"Trước khi nhận đồ cần trả đủ {vnd(quote['due_before_handover'])}, "
        f"trong đó {vnd(quote['refundable_total'])} được hoàn lại."
    )
    return "\n".join(parts)


def availability_reply(av: dict, *, title: str) -> str:
    if av["available"]:
        return (
            f"{title} còn trống: nhận {when(av['pickup_at'])}, trả trước {when(av['due_at'])}. "
            f"{AVAILABILITY_NOTE}"
        )
    labels = ", ".join(s["label"] for s in av["shortages"]) or title
    return (
        f"Rất tiếc, {labels} đã hết vào thời gian này. Bạn thử size khác, ngày khác "
        f"hoặc mẫu tương tự nhé. {AVAILABILITY_NOTE}"
    )


def calendar_reply(cal: dict, *, limit: int = 5) -> str:
    days = cal["days"][:limit]
    if not days:
        return "Trong khoảng này chưa có ngày nào còn khung giờ nhận đồ."
    rows = [f"- {day(d['date'])}: " + ", ".join(s["label"] for s in d["slots"]) for d in days]
    return "Các ngày còn khung giờ nhận đồ gần nhất:\n" + "\n".join(rows)


def deposit_reply(policy: dict) -> str:
    res = policy["reservation"]
    if res["kind"] == "RENT_PERCENT":
        reservation = f"bằng {res['rent_percent']}% tiền thuê"
    elif res["kind"] == "FIXED" and res.get("amount"):
        reservation = f"là {vnd(res['amount'])} mỗi đơn"
    else:
        reservation = None
    treatment = (
        "được trừ vào tiền thuê khi nhận đồ"
        if res["treatment"] == "APPLIED_TO_RENT"
        else "được hoàn lại sau khi trả đồ"
    )
    text = (
        "Có hai khoản khác nhau:\n"
        "- Tiền bảo đảm: tính theo từng món, hoàn lại sau khi bạn trả đồ và cửa hàng kiểm tra "
        "(trừ các khoản phí đã được duyệt nếu có).\n"
    )
    if reservation:
        text += f"- Tiền giữ lịch: trả trước để giữ lịch, {reservation}, {treatment}.\n"
    text += "Số tiền cụ thể của từng mẫu có trong báo giá; bạn cho mình mẫu và ngày nhận để mình báo giá nhé."
    return text


def handoff_reply(quote: dict) -> str:
    return (
        'Mình đã chuẩn bị sẵn đơn, bạn bấm "Đặt thuê" trên thẻ bên dưới để xác nhận (cần đăng '
        "nhập). Sau khi đặt, hàng được giữ trong "
        f"{quote['hold_minutes']} phút; bạn thanh toán {vnd(quote['due_to_confirm'])} tại quầy "
        "hoặc chuyển khoản để đơn được xác nhận. " + AVAILABILITY_NOTE
    )


def booking_result_reply(code: str | None, error: str | None) -> str:
    if code:
        return (
            f"Đơn {code} đã được tạo. Hàng chỉ được giữ trong thời gian ghi trên đơn; bạn thanh "
            "toán số tiền giữ lịch tại quầy hoặc chuyển khoản để đơn được xác nhận nhé."
        )
    return explain_error(error or "")


SIZE_SOURCES = {
    "store": "số đo của cửa hàng",
    "supplier": "bảng size của nhà cung cấp",
    "generic": "bảng size chung (tham khảo)",
}


def size_reply(result: dict, *, in_booking: bool = False) -> str:
    """Size advice from `recommend_size`; always says which chart and that it is a guide."""
    name = result.get("offering_name", "mẫu này")
    parts = []
    for p in result["picks"]:
        who = f"Phần {p['component_key']}: " if p.get("component_key") else ""
        if p.get("reason") == "FREESIZE":
            parts.append(f"{who}{name} là Freesize, một size cho mọi người.")
        elif p.get("reason") == "NO_CHART":
            parts.append(f"{who}Mẫu này chưa có bảng số đo nên mình chưa gợi ý được size.")
        elif p.get("reason") == "NOT_OFFERED":
            parts.append(
                f"{who}Số đo của bạn có vẻ không khớp size nào của mẫu này; gần nhất là size {p['nearest']}."
            )
        else:
            alt = f" (có thể cân nhắc size {p['alternative']})" if p.get("alternative") else ""
            parts.append(f"{who}Size phù hợp nhất với bạn là {p['size']}{alt}.")
    source = SIZE_SOURCES.get(result.get("source") or "", "bảng size")
    text = (
        f"{' '.join(parts)} Mình dựa trên {source} của {name}. Size chỉ là tham khảo, bạn nên thử "
        "hoặc hỏi nhân viên khi nhận đồ; gợi ý size cũng không có nghĩa là còn hàng."
    )
    if in_booking and any(p.get("size") for p in result["picks"]):
        text += " Bạn lấy size này luôn không ạ?"
    return text
