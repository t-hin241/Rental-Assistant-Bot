---
doc: goi_thue_va_lich_nhan_tra
title: Gói thuê và lịch nhận, trả đồ
status: draft, chờ chủ sản phẩm duyệt (T4)
---

## Gói thuê

- Cửa hàng cho thuê theo gói có thời lượng chính xác tính bằng giờ. Các gói đang có: {{packages.list}}.
- Hạn trả bằng giờ nhận cộng đúng thời lượng của gói. Ví dụ, nhận vào khung giờ buổi sáng thì hạn trả cũng là khung giờ buổi sáng, đúng số ngày của gói sau đó.
- Không thuê lẻ số ngày nằm ngoài các gói. Nếu số ngày bạn cần không trùng gói nào, bạn chọn một trong các gói có sẵn; hệ thống không tự làm tròn sang gói khác.

## Khung giờ nhận và trả

- Bạn chọn ngày nhận và một khung giờ tại quầy. Các khung giờ hiện có: {{store.slots}}.
- Nhận và trả dùng chung các khung giờ này. Hạn trả phải rơi đúng vào một khung giờ của ngày cửa hàng mở cửa; nếu không, hệ thống sẽ không cho chọn tổ hợp đó và bạn cần đổi ngày nhận hoặc gói thuê.

## Ngày nghỉ

- Cửa hàng nghỉ vào các ngày lễ cố định hằng năm và một số ngày nghỉ riêng (ví dụ dịp Tết). Ngày nghỉ thì không nhận, không trả và không giao hay lấy đồ, kể cả khi hạn trả rơi vào ngày đó.
- Lịch đặt thuê chỉ hiển thị những ngày và khung giờ còn đặt được.

## Đặt trước bao lâu

- Lịch đặt thuê chỉ cho chọn các ngày nằm trong khoảng được phép đặt trước: không quá sát giờ nhận và không quá xa. Ngày sớm nhất và xa nhất bạn chọn được hiển thị ngay trên lịch.

## Giữ hàng cho đơn mới

- Khi bạn đặt đơn, hàng được giữ trong {{hold_minutes}} phút. Trong thời gian này, hãy thanh toán số tiền ở mục "cần trả để giữ lịch" để đơn được xác nhận. Quá thời gian mà chưa thanh toán thì đơn hết hiệu lực và hàng được nhả cho khách khác.
- Mỗi tài khoản có tối đa {{max_unpaid_holds}} đơn đang giữ hàng mà chưa thanh toán đồng nào. Muốn đặt thêm, bạn thanh toán hoặc hủy bớt một đơn đang giữ.

## Nguồn

| Mục | Quyết định |
|---|---|
| Gói thuê | D2 |
| Khung giờ nhận và trả | D7 |
| Ngày nghỉ | D25 |
| Đặt trước bao lâu | D7 |
| Giữ hàng cho đơn mới | D4, D35 |
