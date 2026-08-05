# Experiment 01 — So sánh biến thể chuyển khoảng cách sang độ giống

## 1. Tối ưu
- Tên tối ưu: thay đổi transform khoảng cách sang độ giống
- Giai đoạn: B -> C
- Mục tiêu: kiểm tra xem `1/(1+d)`, `exp(-d)` và `-d` có cải thiện chất lượng gợi ý hay không.

## 2. Cách thử
- Dùng dữ liệu giả `make_fake_data`.
- Chia train/validation/test theo thời gian.
- Chạy các cấu hình KNN với cùng `k=20`, `metric='cosine'`, `mode='item_based'`, `norm='none'`.
- Chỉ khác nhau ở `similarity_transform`.

## 3. Kết quả
- Baseline cũ: KNN mặc định với `inverse_plus_one`.
- Kết quả đo trên test:
  - baseline_knn: Precision@10 = 0.0526666667, HitRate@10 = 0.4366666667, Coverage = 0.98
  - knn_exp_neg: Precision@10 = 0.0526666667, HitRate@10 = 0.4366666667, Coverage = 0.98
  - knn_negative: Precision@10 = 0.0526666667, HitRate@10 = 0.4366666667, Coverage = 0.98
  - knn_shrinkage: Precision@10 = 0.0483333333, HitRate@10 = 0.4, Coverage = 0.9675

## 4. Kết luận
- Trong thử nghiệm này, các biến thể `exp(-d)` và `-d` chưa cho thấy cải thiện rõ rệt so với baseline.
- Shrinkage có vẻ làm kết quả hơi xấu hơn trên dữ liệu giả này.
- Kết luận tạm thời: cần thử thêm trên dữ liệu thực hoặc với cấu hình khác trước khi kết luận có nên dùng trong báo cáo chính.
