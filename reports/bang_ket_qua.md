# Kết quả thí nghiệm

Dữ liệu: 300 user x 400 item, 9,702 tương tác.

Dữ liệu được chia theo thời gian thành train/validation/test = 60/20/20. Validation dùng để chọn cấu hình; test chỉ dùng một lần để báo cáo kết quả cuối.

## Cấu hình thắng validation

`{'mode': 'item_based', 'metric': 'cosine', 'norm': 'none', 'k': 5}`

## Kết quả validation

| recommender | precision@10 | recall@10 | hitrate@10 | coverage | n_users_danh_gia | nhom_tn | mode | metric | norm | k | giay |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KNN(item_based, cosine, k=20, norm=none, shrinkage=0.0, transform=inverse_plus_one) | 0.055 | 0.117021 | 0.426667 | 0.98 | 300 | 1_metric_x_scaling | item_based | cosine | none | 20 | 0.08 |
| KNN(item_based, cosine, k=20, norm=mean_center, shrinkage=0.0, transform=inverse_plus_one) | 0.017 | 0.0404881 | 0.17 | 0.8875 | 300 | 1_metric_x_scaling | item_based | cosine | mean_center | 20 | 0.07 |
| KNN(item_based, euclidean, k=20, norm=none, shrinkage=0.0, transform=inverse_plus_one) | 0.05 | 0.104206 | 0.403333 | 0.8725 | 300 | 1_metric_x_scaling | item_based | euclidean | none | 20 | 0.08 |
| KNN(item_based, euclidean, k=20, norm=mean_center, shrinkage=0.0, transform=inverse_plus_one) | 0.0206667 | 0.0481481 | 0.196667 | 0.58 | 300 | 1_metric_x_scaling | item_based | euclidean | mean_center | 20 | 0.08 |
| KNN(item_based, manhattan, k=20, norm=none, shrinkage=0.0, transform=inverse_plus_one) | 0.05 | 0.102615 | 0.38 | 0.845 | 300 | 1_metric_x_scaling | item_based | manhattan | none | 20 | 0.25 |
| KNN(item_based, manhattan, k=20, norm=mean_center, shrinkage=0.0, transform=inverse_plus_one) | 0.028 | 0.0694947 | 0.256667 | 0.4625 | 300 | 1_metric_x_scaling | item_based | manhattan | mean_center | 20 | 0.25 |
| KNN(item_based, cosine, k=5, norm=none, shrinkage=0.0, transform=inverse_plus_one) | 0.0606667 | 0.129106 | 0.46 | 0.9675 | 300 | 2_quet_k | item_based | cosine | none | 5 | 0.08 |
| KNN(item_based, cosine, k=20, norm=none, shrinkage=0.0, transform=inverse_plus_one) | 0.055 | 0.117021 | 0.426667 | 0.98 | 300 | 2_quet_k | item_based | cosine | none | 20 | 0.08 |
| KNN(item_based, cosine, k=50, norm=none, shrinkage=0.0, transform=inverse_plus_one) | 0.0393333 | 0.0813955 | 0.323333 | 0.9825 | 300 | 2_quet_k | item_based | cosine | none | 50 | 0.08 |
| KNN(user_based, cosine, k=20, norm=none, shrinkage=0.0, transform=inverse_plus_one) | 0.0516667 | 0.108184 | 0.396667 | 0.92 | 300 | 3_user_vs_item | user_based | cosine | none | 20 | 0.04 |
| KNN(item_based, cosine, k=20, norm=none, shrinkage=0.0, transform=inverse_plus_one) | 0.055 | 0.117021 | 0.426667 | 0.98 | 300 | 3_user_vs_item | item_based | cosine | none | 20 | 0.08 |

## Kết quả test cuối

| recommender | precision@10 | recall@10 | hitrate@10 | coverage | n_users_danh_gia | giay |
| --- | --- | --- | --- | --- | --- | --- |
| Random (sàn) | 0.00966667 | 0.021377 | 0.0966667 | 1 | 300 | 0.03 |
| Popularity (baseline) | 0.014 | 0.0327857 | 0.116667 | 0.0475 | 300 | 0.01 |
| KNN(item_based, cosine, k=5, norm=none, shrinkage=0.0, transform=inverse_plus_one) | 0.059 | 0.12648 | 0.45 | 0.9675 | 300 | 0.09 |

## Kiểm định thống kê

KNN(item_based, cosine, k=5, norm=none, shrinkage=0.0, transform=inverse_plus_one) cao hơn Popularity (baseline) trung bình 0.0450; khác biệt có ý nghĩa thống kê (p=6.013e-18, d=0.532).

KTC 95% của chênh lệch: (0.03538224373072573, 0.054617756269274266).

## Phân tích lỗi theo lượng dữ liệu user

| nhom | n_users | so_luot_train_min | so_luot_train_max | precision@10 | recall@10 | hitrate@10 |
| --- | --- | --- | --- | --- | --- | --- |
| Nhóm 1 (ít → nhiều) | 75 | 14 | 22 | 0.0373333 | 0.102444 | 0.306667 |
| Nhóm 2 (ít → nhiều) | 75 | 22 | 26 | 0.048 | 0.111238 | 0.4 |
| Nhóm 3 (ít → nhiều) | 75 | 26 | 29 | 0.072 | 0.157397 | 0.506667 |
| Nhóm 4 (ít → nhiều) | 75 | 29 | 42 | 0.0786667 | 0.134841 | 0.586667 |
