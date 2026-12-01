# Retrieval eval 2026-11-30

Stage 6, bước 6. CPU (máy dev, container `python:3.11-slim`), ONNX Runtime, 90 câu hỏi (`eval/retrieval/questions.jsonl`), 38 chunk (một chunk = một section, render từ `data/fixtures/recorded` với policy `2026-11-02` của stack local). `+bm25` = hybrid, gộp bằng Reciprocal Rank Fusion (k = 60).

`model_ram_mb` là mức tăng RSS đỉnh của process sau khi nạp model và embed corpus (cận trên). `load_s` gồm cả thời gian tải model lần đầu nếu chưa có cache.

## Lần 2 (BM25 đánh trọng số tiêu đề section, cấu hình đang dùng)

| config | recall@3 | recall@5 | mrr | query_ms_p50 | query_ms_p95 | model_ram_mb | load_s |
|---|---|---|---|---|---|---|---|
| bm25 | 0.889 | 0.956 | 0.816 | 0.1 | 0.1 | 1 | 0.0 |
| e5-small-int8 | 0.889 | 0.911 | 0.799 | 6.7 | 11.2 | 698 | 6.1 |
| e5-small-int8+bm25 | 0.933 | 0.978 | 0.87 | 7.3 | 11.1 | 698 | 6.1 |
| e5-small | 0.867 | 0.911 | 0.796 | 12.0 | 18.1 | 1140 | 11.3 |
| **e5-small+bm25** | **0.956** | 0.967 | **0.874** | 11.9 | 17.7 | 1140 | 11.3 |

## Lần 1 (tất cả model, BM25 chưa đánh trọng số tiêu đề)

| config | recall@3 | recall@5 | mrr | query_ms_p50 | query_ms_p95 | model_ram_mb | load_s |
|---|---|---|---|---|---|---|---|
| bm25 | 0.889 | 0.967 | 0.813 | 0.1 | 0.1 | 1 | 0.0 |
| e5-small-int8+bm25 | 0.922 | 0.978 | 0.863 | 6.6 | 10.1 | 716 | 20.3 |
| e5-small+bm25 | 0.944 | 0.967 | 0.871 | 13.6 | 32.8 | 1160 | 40.5 |
| e5-base-int8 | 0.478 | 0.5 | 0.417 | 17.8 | 35.9 | 905 | 46.0 |
| e5-base | 0.878 | 0.9 | 0.822 | 31.3 | 44.0 | 2142 | 87.2 |
| e5-base+bm25 | 0.911 | 0.967 | 0.863 | 31.8 | 44.5 | 2142 | 87.2 |
| bge-m3 | 0.9 | 0.911 | 0.838 | 92.4 | 176.1 | 1973 | 196.9 |
| bge-m3+bm25 | 0.922 | 0.944 | 0.855 | 115.8 | 226.3 | 1973 | 196.9 |

## Lựa chọn

**`e5-small` (fp32) + BM25**: Recall@3 cao nhất (0,956 ≥ mục tiêu 0,90), p95 dưới 20 ms, RAM khoảng 1,1 GB, vừa ngân sách 3–4 GB của profile all-in-one. Giấy phép MIT.

- Không chọn bản INT8 làm mặc định: file `model_qint8_avx512_vnni.onnx` được lượng tử hoá cho AVX512-VNNI; `e5-base-int8` cho kết quả hỏng (0,478) trên CPU này. `e5-small-int8` vẫn tốt (0,933) và tiết kiệm RAM, nhưng phải chạy lại eval trên đúng CPU deploy trước khi dùng.
- `bge-m3` và `e5-base` không tốt hơn mà nặng gấp đôi và chậm hơn nhiều.
- Reranker (`bge-reranker-v2-m3`) chưa thử: kết quả hiện tại đã vượt mục tiêu.

## Giới hạn

- Câu hỏi do agent viết khi đã biết các section: kết quả có thể lạc quan. Cần người viết thêm câu hỏi theo cách khách hỏi thật.
- Tài liệu chính sách vẫn là bản nháp (T4); đổi nội dung thì phải chạy lại.
