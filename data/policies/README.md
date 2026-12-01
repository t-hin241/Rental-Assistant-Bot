# Tài liệu chính sách cho RAG

Mỗi file `*.md` là **template** viết cho khách, một chủ đề một file (Stage 2, bước 6). Tất cả đang là **bản nháp chờ chủ sản phẩm duyệt (T4)**: chưa được dùng để trả lời khách thật.

## Quy tắc

- **Không viết số cứng.** Mọi giá trị chính sách là placeholder `{{...}}`, điền lúc index từ `GET /policies/public`, `GET /store/calendar`, `GET /store/fulfillment-options`, `GET /catalog/packages`. Danh sách placeholder hợp lệ: `RENDERERS` trong `pipelines/policy_docs.py`. Test chặn chữ số trong phần chữ.
- Front matter bắt buộc: `doc`, `title`, `status`.
- Mỗi mục `##` phải có một dòng trong bảng `## Nguồn` cuối file, ghi mã quyết định `Dxx` của website (hoặc `Tx` của plan). Bảng này không vào văn bản render, mà thành metadata của chunk ở Stage 6.
- Không đưa vào: quyền nhân viên, quy trình nội bộ, ngưỡng duyệt phí, doanh thu, thuế.

## Kiểm tra và render

```bash
python -m pipelines.policy_docs check     # kiểm tra tĩnh + render thử bằng CatalogProvider đang cấu hình
python -m pipelines.policy_docs render    # ghi data/interim/policies/<policy_version>/
```

## Điểm chính sách chưa có trong `GET /policies/public`

Các giá trị sau có trong `config/policy.yaml` của website nhưng API công khai không trả, nên tài liệu chỉ nói định tính (không ghi số), và trợ lý hướng khách xem lịch đặt thuê hoặc trang đơn:

- `booking.min_lead_time`, `booking.max_advance` (khoảng được đặt trước): lịch đặt thuê đã thể hiện qua `min_date`/`max_date`.
- `modification.self_service_size_changes` (số lần tự đổi size online).
- `delivery.complaint_window`: website cũng chưa có chức năng khiếu nại sau khi nhận (API_CONTRACT §3, D20).
- Tỉ lệ tiền thuê cửa hàng giữ lại khi kết thúc đơn giao không thành do lỗi khách (D42).

Nếu cần nói số cụ thể cho các điểm này, website phải công khai chúng trong `GET /policies/public`; đó là đề xuất cho chủ sản phẩm, không làm trong repo này.
