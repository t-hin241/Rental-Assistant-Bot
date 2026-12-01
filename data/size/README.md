# Bảng size cho gợi ý size (quyết định T3, 2026-12-01)

Website không lưu số đo theo size, nên số đo là dữ liệu của chatbot. Gợi ý size **dùng luật, chưa train model** (Stage 4 hoãn tới khi có phản hồi thật). Nguồn số đo theo thứ tự ưu tiên:

| Ưu tiên | File | Nguồn | Commit |
|---|---|---|---|
| 1 | `store_size_charts.csv` | Số đo của cửa hàng (nhân viên đo, hoặc bảng nhà cung cấp lưu khi nhập hàng) | Có, khi có |
| 2 | `size_charts.csv` | Bảng size từng mẫu trích từ trang shop nguồn của catalog demo (`pipelines/size_charts.py`) | **Không** (dữ liệu của shop nguồn) |
| 3 | `generic_size_chart.csv` | Bảng size phổ biến của costume châu Á, **giả định** của dự án, không phải số của cửa hàng | Có |

## Định dạng

`store_size_charts.csv` và `size_charts.csv` (một dòng một số đo):

```
offering_id,size,kind,measure,min_cm,max_cm,source
miccostumes-191391,Nữ M,body,bust,87,92,miccostumes
```

- `size`: đúng nhãn size của variant trên website (`Nữ M`, `L/XL`...).
- `kind`: `body` = số đo cơ thể tương ứng size; `garment` = số đo của chính áo quần (chatbot trừ độ dư khi so với cơ thể).
- `measure`: `height`, `weight` (kg), `bust`, `waist`, `hip` (cm).

`generic_size_chart.csv`: `group,size,measure,min,max` với `group` là `women`, `men`, `unisex` (chọn theo tiền tố `Nữ`/`Nam` của size).

## Cửa hàng nhập số đo thế nào (ít tốn công)

- Khi nhập hàng: chép bảng size nhà cung cấp gửi kèm vào `store_size_charts.csv`, `kind = garment` nếu là số đo áo, `body` nếu là số đo người mặc.
- Không có bảng: nhân viên đo **một chiếc mỗi size** (vòng ngực, eo, mông đo phẳng rồi nhân đôi; khoảng 5 phút/size), `kind = garment`.

Mọi câu trả lời gợi ý size đều ghi nguồn số đo và "size tham khảo, nên thử hoặc hỏi nhân viên", và gợi ý size không phải cam kết còn hàng.
