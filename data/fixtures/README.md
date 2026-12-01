# Fixture của API Webee Rental

Layout mà `FixtureCatalogProvider` đọc (`CATALOG_PROVIDER=fixture`, `WEBEE_FIXTURE_DIR=...`):

```
categories.json  packages.json  offerings.json  offerings/{ITEM|BUNDLE}/{slug}.json
store_info.json  calendar.json  calendar_courier.json  fulfillment_options.json  policy_public.json
availability/*.json  quotes/*.json      # {"request": BookingInput, "status": int, "response": ...}
bookings/*.json                         # chỉ để tham khảo mã lỗi của POST /bookings (409)
manifest.json                           # source: synthetic | recorded
```

| Thư mục | Nguồn | Dùng cho |
|---|---|---|
| `synthetic/` | Viết tay theo `web/src/lib/api/types.ts`. Mọi giá trị (giá, tiền bảo đảm, số policy, id) là **giả định demo** | Unit test, CI, phát triển khi chưa bật website. **Không** dùng để sinh dữ liệu train hay câu trả lời mẫu |
| `recorded/` | Response thật của stack website local với catalog demo `data_scrape` (giả định demo, không phải số của cửa hàng). **Không commit**: chứa tên, mô tả, đường dẫn ảnh của shop nguồn (repo public). Tạo lại bằng các lệnh bên dưới | Contract test với dữ liệu thật (`tests/test_contract_recorded.py`, tự skip khi không có), sinh dữ liệu Stage 3, `eval.retrieval_eval` |

Tạo `recorded/` (cần stack website chạy, policy active, catalog demo đã nạp):

```bash
make export-catalog     # data/raw/catalog_<ngày>.json + fixture catalog
make seed-bookings      # tạo đơn thật trên stack local để có ca hết hàng và 409
make record-fixtures    # availability/quote đủ hàng, thiếu hàng, có/không mã giảm giá, lỗi 400
```
