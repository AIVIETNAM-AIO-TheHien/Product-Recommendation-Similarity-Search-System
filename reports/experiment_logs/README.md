# Phần tối ưu bổ sung cho báo cáo

Tài liệu này là phần mở rộng cho dự án gốc. Nó không thay thế các file hiện có mà chỉ bổ sung thêm các hướng tối ưu có thể thử và ghi nhận kết quả.

## Mục đích
- Giữ nguyên pipeline cơ bản đã làm được trước đó.
- Tách riêng các biến thể tối ưu theo từng giai đoạn A/B/C/D.
- Tạo một tài liệu tham khảo cho phần báo cáo về cải tiến.

## Cấu trúc đề xuất
- `A/`: tối ưu ở giai đoạn làm sạch dữ liệu.
- `B/`: tối ưu ở giai đoạn đo khoảng cách/độ giống.
- `C/`: tối ưu ở giai đoạn KNN / recommender.
- `D/`: tối ưu ở giai đoạn đánh giá.
- `notes/`: ghi chú kết quả thử, so sánh và kết luận.

## Nguyên tắc
- Không xoá phần cũ đã làm đúng.
- Mỗi tối ưu phải được ghi rõ:
  - mục tiêu,
  - cách triển khai,
  - kết quả thử,
  - có cải thiện hay không.

## Các tối ưu có thể thử
1. Shrinkage trong KNN.
2. Thay đổi hàm chuyển khoảng cách sang độ giống: `1/(1+d)`, `exp(-d)`, `-d`.
3. Thử ngưỡng k-core khác nhau: 5/10/20.
4. Dùng số lần mua làm trọng số thay cho binary interaction.
5. Thêm metric NDCG@k cho đánh giá.
6. Thử mô hình song song như SVD hoặc content-based.
7. Cải thiện cold-start fallback.
