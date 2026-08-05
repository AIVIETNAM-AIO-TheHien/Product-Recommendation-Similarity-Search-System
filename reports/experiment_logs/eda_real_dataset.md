# EDA trên dữ liệu thật — Online Retail

## 1. Thống kê tổng quan
- Số người dùng: 4,074
- Số sản phẩm: 3,145
- Số lượt tương tác: 264,510
- Mật độ ma trận: khoảng 2.06%

## 2. Phân phối tương tác
- Trung bình mỗi user có khoảng 64.9 tương tác.
- Trung bình mỗi item có khoảng 84.1 tương tác.
- Có một số user/item cực kỳ hoạt động, cho thấy dữ liệu có long-tail và một vài sản phẩm rất phổ biến.

## 3. Ý nghĩa cho bài toán
- Dữ liệu thật có cấu trúc thưa và có long-tail rõ ràng.
- Đây là môi trường phù hợp để thử KNN, vì các mẫu tương đồng có thể học được từ dữ liệu đã có.
- Baseline Popularity có thể mạnh ở những sản phẩm hot, nhưng KNN có thể mang lại cá nhân hóa tốt hơn.
