# Experiment 02 — Shrinkage trong KNN

## 1. Tối ưu
- Tên tối ưu: bật shrinkage trong KNN
- Giai đoạn: C
- Mục tiêu: giảm ảnh hưởng của các cặp có quá ít dữ liệu chung.

## 2. Cách thử
- Giữ nguyên cấu hình baseline.
- Chỉ thêm tham số `shrinkage=10.0`.
- So sánh với cùng tập test.

## 3. Kết quả
- Kết quả trên dữ liệu giả:
  - Precision@10 = 0.0483333333
  - HitRate@10 = 0.4
  - Coverage = 0.9675
- So với baseline, shrinkage không cải thiện ở lần thử này.

## 4. Kết luận
- Với dữ liệu giả hiện tại, shrinkage chưa cho thấy lợi thế rõ ràng.
- Có thể cần thay đổi ngưỡng hoặc dùng dữ liệu thực để đánh giá đúng hơn.
