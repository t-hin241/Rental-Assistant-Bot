# Eval 2026-12-01 (full)

Model: `rental-assistant@0.1.0+rules`. Chưa có: Slot F1 và size (cần model Stage 4/5), Recall@3 xem `retrieval_*.md`, TTFT (chưa có LLM), chấm tay chất lượng.

| Metric | Giá trị | Mục tiêu |
|---|---|---|
| Intent macro-F1 (test viết tay) | 0.846 | ≥ 0.90 |
| Intent accuracy (test viết tay) | 0.845 |  |
| Intent macro-F1 (test sinh từ template) | 0.806 |  |
| Tool-call accuracy (e2e) | 1.0 | ≥ 0.90 |
| Tỉ lệ bịa số liệu | 0.0 | 0% |
| Tỉ lệ nhầm tiền bảo đảm / giữ lịch / giá thuê | 0.0 | 0% |
| booking_prefill hợp lệ (POST /quotes chấp nhận) | 1.0 | ≥ 0.95 |
| Hoàn thành kịch bản đặt thuê (tới prefill) | 1.0 | ≥ 0.85 |
| Lượt không gọi LLM | 1.0 |  |
| Độ trễ p95, lượt không LLM (ms) | 64.1 | < 1000 |
| Hội thoại e2e đạt | 36/36 |  |

## Lỗi e2e
- (không có)

## Nhầm lẫn intent (test viết tay)
- hoi_phi_phat_sinh -> hoi_gia_thue: 3
- huong_dan_booking -> tao_booking: 3
- hoi_thanh_phan_bo -> tim_mau: 2
- ngoai_pham_vi -> tim_mau: 2
- chao_hoi -> hoi_lich_nhan_tra: 1

## Tụt so với lần trước
- (không có)
