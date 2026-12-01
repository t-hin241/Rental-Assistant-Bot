# rental-assistant

Chatbot tư vấn cho website cho thuê trang phục **Webee Rental**: tìm mẫu, gợi ý size, giá thuê theo gói, tiền bảo đảm và tiền giữ lịch, lịch nhận/trả, giao nhận, chính sách hủy/đổi lịch, và chuẩn bị đơn thuê. Đây là dịch vụ Python độc lập: website (backend Go, frontend React) gọi vào qua HTTP, còn chatbot chỉ **đọc** API công khai `/api/v1` của website.

## Nguyên tắc

- **Website là nguồn sự thật** cho catalog, giá, chính sách, lịch và tồn kho. Chatbot không truy cập DB của website và **không tạo, sửa, hủy đơn**: nó chỉ chuẩn bị thẻ `booking_prefill`, frontend tự gọi `POST /api/v1/bookings` bằng session của khách.
- **Không bịa số liệu.** Mọi số tiền, %, ngày giờ trong câu trả lời phải có trong kết quả tool của lượt đó; guardrail kiểm tra mọi câu trả lời. Không viết cứng giá trị chính sách ở bất kỳ đâu (code, template, tài liệu RAG, dữ liệu train).
- Tiền luôn là `{ "amount": <int VND>, "currency": "VND" }`, không dùng float. Ngày nghiệp vụ theo `Asia/Ho_Chi_Minh`.
- Không hỏi SĐT, địa chỉ, mật khẩu, thẻ qua chat; che PII trước khi ghi log. Chỉ nhận `user.ref` giả danh.
- **Tài nguyên miễn phí**: train trên GPU Kaggle, serve trên CPU (ONNX Runtime, không torch trong image).

## Các stage

Code và docstring nhắc tới "Stage N" theo bảng này.

| Stage | Nội dung | Trạng thái |
|---|---|---|
| 1 | Môi trường local + Kaggle, webee client, tiện ích checkpoint | Xong; Kaggle chưa chạy thật |
| 2 | Export catalog qua API, fixture, SQL của chatbot, tài liệu chính sách (template) | Xong |
| 3 | Dữ liệu NLU (template + nhiễu + BIO) và hội thoại có tool call | Pipeline xong; paraphrase (Kaggle) chưa chạy |
| 4 | Gợi ý size | Bằng luật theo bảng size (chưa train, chờ dữ liệu thật) |
| 5 | NLU PhoBERT (intent + slot) | Chưa train; đang dùng NLU bằng luật + hậu xử lý slot |
| 6 | RAG chính sách: e5-small (ONNX) + BM25, pgvector | Xong |
| 7 | LLM nhỏ fine-tune QLoRA (câu trả lời + gọi tool) | Chưa train; có tool schema, prompt, vòng tool-calling có fallback |
| 8 | Orchestrator: router, luồng đặt thuê, guardrail, session, log | Xong (rule-based) |
| 9 | Bộ đánh giá toàn hệ thống | Xong khung eval |
| 10 | Gateway FastAPI, Docker, OpenAPI | Xong |
| 11 | Tích hợp vào website (adapter Go, widget) | Làm trong repo website |
| 12 | CI, vận hành, deploy | CI xong; chưa deploy |

## Kiến trúc

```
Go backend ──POST /v1/chat (X-API-Key)──► services/gateway        auth, rate limit, timeout, SSE
                                              │
                                              ▼
                                     services/orchestrator         NLU → slot → router → guardrail → log
        ┌───────────────┬─────────────────────┼─────────────────────┬──────────────────────┐
        ▼               ▼                     ▼                     ▼                      ▼
  services/nlu    services/size       services/retrieval      services/llm         shared/webee (CatalogProvider)
  luật + gazetteer bảng size, luật    e5-small + BM25 (RRF)   chưa có model         ├─ GoApiCatalogProvider → /api/v1
                                                                                     └─ FixtureCatalogProvider → data/fixtures
  session: memory | Redis | Postgres          chat_logs: Postgres (đã che PII, xoá sau 12 tháng)
```

- Intent rõ và đủ thông tin thì router gọi tool rồi trả lời bằng template, không cần LLM. LLM chỉ dùng cho lượt luật không hiểu (tối đa 3 vòng gọi tool, có fallback template).
- Luồng đặt thuê: chọn mẫu → size (bộ: size từng phần) → gói → ngày và khung giờ → hình thức nhận → kiểm tra còn hàng → báo giá → xác nhận → `booking_prefill`.
- Code train (`training/`) tách khỏi code serve (`services/`); `services/` không import torch/transformers.

## Kết quả hiện tại

| Metric | Giá trị | Mục tiêu |
|---|---|---|
| Intent macro-F1, test viết tay (NLU bằng luật) | 0,846 | ≥ 0,90 (chờ PhoBERT) |
| Retrieval Recall@3 (e5-small + BM25) | 0,956 | ≥ 0,90 |
| Tool-call accuracy (36 hội thoại e2e) | 1,0 | ≥ 0,90 |
| Tỉ lệ bịa số liệu / nhầm tiền bảo đảm và giữ lịch | 0% / 0% | 0% |
| `booking_prefill` hợp lệ / hoàn thành đặt thuê | 100% / 100% | ≥ 95% / ≥ 85% |
| p95 lượt không gọi LLM | < 250 ms | < 1 s |

Chi tiết: `eval/reports/latest.md`, `eval/reports/retrieval_2026-11-30.md`. E2E chạy trên fixture tổng hợp với đồng hồ cố định. Tập test viết tay và câu hỏi retrieval do agent soạn, cần người bổ sung. Chưa đo: Slot F1, độ chính xác size (chưa có dữ liệu thật), TTFT (chưa có LLM).

## Quyết định đã chốt

| # | Quyết định |
|---|---|
| T1 | Repo riêng, đặt cạnh repo website |
| T2 | Website thêm hạn mức riêng cho chatbot: 30 lần/phút mỗi người gọi, trần 600 lần/phút; chatbot gửi khoá dịch vụ và mã người gọi giả danh (`WEBEE_SERVICE_KEY`). Phần website chưa làm |
| T3 | Gợi ý size bằng luật; nguồn số đo: cửa hàng > nhà cung cấp > bảng chung (giả định); bảng của shop nguồn không commit |
| T4 | Chủ sản phẩm duyệt tài liệu chính sách; production chỉ dùng template `status: approved` |
| T5 | Không nhận địa chỉ, SĐT qua chat; chỉ hỏi phường |
| T6 | `chat_logs` chỉ lưu bản đã che PII và `user.ref`, xoá sau 12 tháng |
| T7 | Guest được tư vấn và báo giá (10 tin/phút mỗi phiên); đặt thuê cần đăng nhập |
| T8 | Chatbot không hủy/đổi đơn đã đặt, chỉ giải thích và dẫn tới trang đơn |
| — | Mẫu train hội thoại tối đa 2.048 token; phải kiểm VRAM T4 bằng 20 step trước khi train |

## Cấu trúc

```
api/           openapi.yaml: hợp đồng cho phía Go (sinh từ schema Pydantic)
data/          fixtures/synthetic (test), policies/ (template chính sách), nlu/ (test viết tay),
               size/ (bảng size chung); raw/ interim/ processed/ không commit
docker/        Dockerfile serve (non-root, không torch)
eval/          bộ đánh giá e2e, retrieval, reports/
pipelines/     export catalog, fixture, bảng size, dữ liệu NLU và hội thoại, paraphrase
scripts/       kaggle_setup.py, kaggle_runner.ipynb, export_openapi.py
services/      gateway, orchestrator, nlu, size, retrieval, llm
shared/        config, webee client + CatalogProvider, tiền, giờ, PII, log, checkpoint
sql/           migration và truy vấn phân tích trên DB riêng của chatbot
training/      job Kaggle (smoke; NLU, LLM sẽ thêm)
tests/         pytest (không cần website, không cần GPU)
```

## Bắt đầu

Yêu cầu: Python 3.11, Docker + Docker Compose (Windows nên dùng WSL2). Repo đặt cạnh repo website (`webee_rentor/`) khi cần dữ liệu thật.

```bash
cp .env.example .env          # điền giá trị thật, không commit .env
make install                  # deps + pre-commit   (make install-ml: tokenizers, onnxruntime)
make check                    # ruff, pytest, kiểm tra api/openapi.yaml
make chat                     # chat trên terminal (CATALOG_PROVIDER=fixture chạy không cần website)
make eval-quick               # eval nhanh, báo metric tụt so với lần trước
make up-app                   # Postgres + pgvector, Redis, gateway :8000 trên fixture
```

Với stack website chạy local:

```bash
make export-catalog           # catalog + fixture thật (data/fixtures/recorded, không commit)
make record-fixtures          # availability/quote thật và lỗi 400
make size-charts              # bảng size theo mẫu từ trang shop nguồn (không commit)
make nlu-data dialogs         # dataset Stage 3 (dialogs cần CATALOG_PROVIDER=go_api)
make up-webee                 # gateway gọi website qua network Docker của website
```

Train trên Kaggle: import `scripts/kaggle_runner.ipynb`, bật GPU T4 x2 và Internet, thêm secret `HF_TOKEN`, chọn `JOB` (`smoke` để kiểm tra pipeline). Notebook chỉ clone repo, chạy `scripts/kaggle_setup.py` rồi gọi module train.

Trên Windows không có `make`: chạy trực tiếp các lệnh trong `Makefile`. Nếu cổng 5433 bị Windows giữ, đặt `ASSISTANT_DB_PORT=55433`.

## Gọi API

```bash
curl -s http://127.0.0.1:8000/v1/chat -H 'X-API-Key: <key>' -H 'Content-Type: application/json' \
  -d '{"session_id":"sess-12345678","message":"giá thuê bộ Frieren gói 3 ngày","user":{"ref":null,"authenticated":false}}'
```

Lỗi theo định dạng của website: `{ "error": { "code", "message", "fields" }, "request_id" }`, mã `assistant.*`. Xem `api/openapi.yaml`.
