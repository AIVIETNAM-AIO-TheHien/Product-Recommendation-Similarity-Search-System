# Experiment trên dữ liệu thật — Online Retail

## 1. Tối ưu
- Tên tối ưu: thử KNN baseline và một số biến thể trên dữ liệu thật
- Giai đoạn: B -> C
- Mục tiêu: xem một số biến thể có cải thiện Precision@10 và HitRate@10 so với Popularity hay không.

## 2. Cách thử
- Dùng dữ liệu đã preprocess từ Online Retail.
- Chia train/validation/test theo thời gian.
- So sánh Popularity baseline với KNN mặc định và biến thể `exp(-d)`.

## 3. Kết quả
- Popularity baseline:
  - Precision@10 = 0.0212322042
  - HitRate@10 = 0.1858124693
  - Coverage = 0.0152623211
- KNN mặc định:
  - Precision@10 = 0.0151448208
  - HitRate@10 = 0.1242022582
  - Coverage = 0.5965023847
- KNN với `exp(-d)`:
  - Precision@10 = 0.0151448208
  - HitRate@10 = 0.1242022582
  - Coverage = 0.5965023847

## 4. Kết luận
- Trên dữ liệu thật, KNN chưa vượt qua Popularity về Precision@10/Hitrate@10 trong lần thử này.
- Tuy nhiên, KNN có coverage cao hơn rất nhiều, nghĩa là nó phủ được nhiều sản phẩm hơn.
- Điều này cho thấy trên dữ liệu thực, việc tối ưu còn cần thêm nhiều thử nghiệm khác như cấu hình k, normalization, cold-start, hay dùng trọng số khác.
