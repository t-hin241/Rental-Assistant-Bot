# Tập test NLU viết tay

`handwritten_test.jsonl`: mỗi dòng `{"intent": ..., "text": ...}`, slot đánh dấu bằng `[giá trị](tên_slot)` (`pipelines/nlu/sample.py:parse_markup`). Đây là **test set sạch**, không qua template (Stage 3.1, bước 5).

- Hiện có khoảng 150 câu, là **bản nháp do agent viết**: mục tiêu của plan là 200–300 câu, nên cần người đọc lại, sửa nhãn và thêm câu theo cách khách thật nhắn.
- Tên mẫu là dạng rút gọn của catalog demo (`data_scrape`); không có giá hay số chính sách nào.
- Không thêm dữ liệu khách thật chưa ẩn danh.
