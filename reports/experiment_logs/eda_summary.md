# Tóm tắt EDA cho báo cáo

## 1. Tổng quan dữ liệu
- Dữ liệu giả tạo có cấu trúc nhóm gu rõ ràng.
- Số lượng người dùng và sản phẩm đủ lớn để phân chia train/validation/test theo thời gian.
- Mật độ tương tác đủ cao để KNN có thể học được tín hiệu hữu ích.

## 2. Dấu hiệu quan sát được
- Một số nhóm người dùng có xu hướng tương tác với một nhóm sản phẩm nhất định.
- Điều này làm cho hệ thống item-based KNN hoạt động tốt hơn so với baseline đơn giản.
- Baseline Popularity vẫn có giá trị nhưng không đủ cá nhân hóa.

## 3. Ý nghĩa cho báo cáo
- Sự khác biệt giữa KNN và Popularity cho thấy mô hình có khả năng học được cấu trúc ngầm của dữ liệu.
- Đây là một dấu hiệu tốt cho việc trình bày kết quả trong phần báo cáo chính.
