# KNN Refine Summary

## 1. Best configuration overall

| Setting | Value |
|---|---|
| Model | KNN |
| Mode | item_based |
| Metric | cosine |
| Norm | none |
| k | 5 |
| Shrinkage | 40.0 |
| Similarity transform | inverse_plus_one |
| Precision@10 | 0.0467108493 |
| HitRate@10 | 0.3350515464 |
| Coverage | 0.6537360890 |

## 2. Comparison with Popularity baseline

- Popularity: Precision@10 = 0.0212322042, HitRate@10 = 0.1858124693, Coverage = 0.0152623211
- Best KNN: Precision@10 is more than double baseline, HitRate@10 also cải thiện rõ.

## 3. Item-based vs user-based

- Item-based KNN clearly tốt hơn user-based về Precision@10 và HitRate@10.
- Best user-based config:
  - `k=3`, `shrinkage=10.0`, `norm=none`
  - Precision@10 = 0.01659302896
  - HitRate@10 = 0.13107511046
  - Coverage = 0.79268680445
- User-based model có coverage cao hơn nhưng không đủ tốt về Precision/HitRate.

## 4. Key takeaway

- Trên dữ liệu Online Retail hiện tại, nên chọn **item-based KNN** với:
  - `k=5`, `norm=none`, `shrinkage=40.0`, `metric=cosine`.
- Đây là cấu hình tốt nhất trong sweep narrow hiện tại.

## 5. Next step

- Có thể thử thêm `shrinkage=35` hoặc `shrinkage=50` để xác nhận đường cong tối ưu.
- Hoặc thử `similarity_transform` khác (ví dụ `exp_neg`) trên cấu hình tốt nhất này.
- Nếu cần, tôi có thể tiếp tục mở rộng sang các biến thể `metric` hoặc `norm` mới.
