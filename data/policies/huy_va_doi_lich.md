---
doc: huy_va_doi_lich
title: Hủy đơn, đổi ngày và đổi size, gói, bộ
status: draft, chờ chủ sản phẩm duyệt (T4)
---

## Phí hủy

- Phí hủy tính trên tiền thuê (không tính trên tiền bảo đảm), theo thời gian báo trước đến ngày nhận:

{{cancellation.tiers}}

- Thời gian báo trước được tính đến **ngày nhận sớm nhất mà đơn từng có**. Vì vậy, dời ngày nhận ra xa hơn không làm giảm phí hủy sau này.
- Nếu quá {{cancellation.no_show_after_hours}} giờ sau giờ nhận mà bạn không đến và không báo, đơn được xem là không đến nhận và phí là {{cancellation.no_show_fee_percent}}% tiền thuê.
- Bạn tự hủy đơn trên trang đơn của mình được cho đến trước mốc không đến nhận nói trên. Trang đơn có phần xem trước phí hủy chính xác cho đơn đó.

## Trường hợp hủy không mất phí

- Đơn chưa từng được xác nhận và chưa trả đồng nào.
- Đơn hết hạn giữ hàng, hoặc bị hủy vì thanh toán thất bại trước khi được giữ lịch.
- Cửa hàng chủ động hủy đơn.

## Tiền được hoàn khi hủy

- Tiền giữ lịch bù phí hủy trước, sau đó đến tiền thuê đã trả; phần dư được hoàn lại. Tiền bảo đảm luôn được hoàn đủ.
- Nếu phí hủy lớn hơn số đã trả, phần chênh được ghi nợ và nhân viên sẽ liên hệ; hệ thống không tự thu.

## Đổi ngày nhận

- Đổi ngày nhận không mất phí, nhưng không làm giảm phí hủy về sau.
- Bạn tự đổi ngày trên trang đơn được đến trước giờ nhận {{reschedule_cutoff_hours}} giờ; sau mốc đó, hãy liên hệ cửa hàng.
- Đổi ngày chỉ thành công khi ngày mới còn hàng sẵn sàng; nếu không, đơn giữ nguyên lịch cũ.

## Đổi size, gói hoặc bộ trước khi nhận

- Trước khi nhận đồ, bạn có thể đổi size (sang size khác của cùng mẫu), đổi lựa chọn trong bộ hoặc sang bộ khác, hoặc đổi gói thuê. Khi đổi gói, giờ nhận giữ nguyên và mọi món trong đơn được tính lại theo gói mới.
- Bạn tự đổi online được đến trước giờ nhận {{modification_cutoff_hours}} giờ, và số lần tự đổi size online có giới hạn; các trường hợp khác gửi yêu cầu để nhân viên xử lý.
- Không thu phí đổi size. Món không thay đổi giữ nguyên giá đã đặt; món thay đổi tính theo giá hiện tại. Nếu tổng tiền thuê và tiền bảo đảm tăng, bạn thanh toán phần tăng trước khi thay đổi được xác nhận; nếu giảm, phần đã trả dư được hoàn lại.
- Tiền giữ lịch giữ nguyên khi đổi; phí hủy sau khi đổi tính trên tiền thuê mới.

## Sau khi đã nhận đồ

- Sau khi nhận đồ, đơn chỉ có thể gia hạn, do nhân viên thực hiện. Trả sớm không được hoàn tiền cho thời gian chưa dùng.
- Trợ lý không hủy hay đổi đơn thay bạn: các thao tác này làm trên trang đơn của bạn.

## Nguồn

| Mục | Quyết định |
|---|---|
| Phí hủy | D8, D34 |
| Trường hợp hủy không mất phí | D16, D17, D26 |
| Tiền được hoàn khi hủy | D5, D8 |
| Đổi ngày nhận | D14, D33, D34 |
| Đổi size, gói hoặc bộ trước khi nhận | D10, D14 |
| Sau khi đã nhận đồ | D10, D14, T8 |
