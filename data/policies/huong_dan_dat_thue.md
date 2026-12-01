---
doc: huong_dan_dat_thue
title: Hướng dẫn đặt thuê
status: draft, chờ chủ sản phẩm duyệt (T4)
---

## Các bước đặt thuê

- **Đăng nhập** vào tài khoản. Bạn xem mẫu và báo giá mà không cần đăng nhập, nhưng cần đăng nhập để đặt đơn.
- **Chọn mẫu**: thuê nguyên bộ hoặc từng món lẻ. Một số món chỉ thuê được trong bộ.
- **Chọn size**: với bộ, bạn chọn size cho từng phần (ví dụ áo một size, quần một size khác).
- **Chọn gói thuê, ngày nhận và khung giờ**, rồi chọn cách nhận và trả (tại quầy hoặc giao tận nơi nếu khu vực của bạn có phục vụ).
- **Xem báo giá**: báo giá ghi riêng tiền thuê, giảm giá, tiền bảo đảm, tiền giữ lịch, phí giao nhận, số cần trả để giữ lịch và số cần trả trước khi nhận đồ.
- **Đặt đơn**: hàng được giữ trong {{hold_minutes}} phút. Thanh toán số tiền giữ lịch trong thời gian này để đơn được xác nhận.
- **Nhận đồ**: trả đủ số tiền cần trả trước khi nhận đồ, kiểm tra đồ cùng nhân viên.
- **Trả đồ**: cửa hàng kiểm tra và hoàn tiền bảo đảm sau khi trừ các khoản phí đã duyệt (nếu có).

## Thanh toán

- Hiện chưa có thanh toán trực tuyến. Bạn thanh toán tại quầy hoặc chuyển khoản; nhân viên ghi nhận khoản thanh toán vào đơn.
- Mỗi tài khoản có tối đa {{max_unpaid_holds}} đơn đang giữ hàng mà chưa thanh toán đồng nào.

## Còn hàng và báo giá

- Kết quả còn hàng trong lúc tư vấn chỉ để tham khảo. Hệ thống kiểm tra lại tồn kho và giá khi bạn đặt đơn, nên đơn vẫn có thể không đặt được nếu mẫu vừa hết.
- Chỉ đồ đã sẵn sàng (đã kiểm tra, vệ sinh xong) mới được tính là còn hàng.

## Mã giảm giá

- Mỗi đơn dùng tối đa một mã giảm giá. Giảm giá chỉ áp vào tiền thuê, không giảm tiền bảo đảm hay các khoản phí.
- Các chương trình không kết hợp được với nhau sẽ không tự cộng dồn; nếu mã không áp dụng được, hệ thống báo lý do khi tính giá.

## Nguồn

| Mục | Quyết định |
|---|---|
| Các bước đặt thuê | D2, D3, D4, D5, D7 |
| Thanh toán | D4, D35 |
| Còn hàng và báo giá | D33 |
| Mã giảm giá | D11, D12 |
