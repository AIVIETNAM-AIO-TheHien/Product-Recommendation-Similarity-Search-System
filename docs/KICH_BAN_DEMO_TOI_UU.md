# Kịch bản video demo phần tối ưu

## 1. Phạm vi phần trình bày

Phần này trình bày cách tối ưu siêu tham số cho KNN recommender bằng Optuna,
đồng thời so sánh với lịch grid cũ trên cùng dữ liệu, cùng cách chia thời gian
và cùng ngân sách đánh giá.

Mục tiêu cần nói đúng:

- tối ưu mô hình KNN theo `Precision@10` trên validation;
- không dùng test để chọn tham số;
- so sánh Optuna với grid cũ ở cùng ngân sách 20 cấu hình, tương đương 60 lần
  fit trên ba fold;
- báo cáo cả điểm tốt và giới hạn của mô hình.

Không nên nói “Optuna làm KNN tốt hơn mọi baseline”. Kết quả thật chỉ chứng
minh Optuna cải thiện KNN so với lịch grid cũ. Popularity vẫn có
`Precision@10` cao hơn KNN trên test khóa.

## 2. Cấu trúc thư mục nên show

```text
recsys-baitap/
├── data/
│   ├── raw/                         # dữ liệu Online Retail gốc
│   └── processed/                   # ma trận, timestamp và mapping đã xử lý
├── docs/
│   ├── knn_giaithich.html
│   └── KICH_BAN_DEMO_TOI_UU.md      # kịch bản này
├── notebooks/
├── reports/
│   ├── optuna_real/                 # kết quả Optuna và test khóa
│   │   ├── best_params.json
│   │   ├── cv_trials.csv
│   │   ├── cv_fold_results.csv
│   │   ├── locked_test_marker.json
│   │   ├── test_results.csv
│   │   └── report.md
│   └── grid_vs_optuna_real/         # benchmark grid và Optuna
│       ├── comparison.csv
│       ├── grid_cv_results.csv
│       ├── test_results.csv
│       └── report.md
├── src/
│   ├── data/loader.py               # đọc dữ liệu processed
│   ├── evaluate/
│   │   ├── metrics.py               # Precision, Recall, HitRate, thống kê
│   │   └── temporal_cv.py            # 5 block thời gian và 3 fold mở rộng
│   ├── recommend/knn.py              # mô hình KNN
│   └── similarity/metrics.py         # cosine, euclidean, chuẩn hóa
├── tests/
│   └── test_optuna_temporal_cv.py    # test chống leakage và kiểm tra split
├── run_optuna_cv.py                  # chạy Optuna và test khóa
├── run_legacy_grid_cv.py             # benchmark lịch grid cũ
├── run_experiments.py
├── requirements.txt
└── README.md
```

Các file `__init__.py` rỗng trong `src/` và các thư mục con được giữ lại để
đánh dấu package Python. Không cần show chúng trong video, nhưng không nên xóa.

## 3. Màn hình cần chuẩn bị trước khi quay

Mở sẵn các tab theo thứ tự:

1. `src/evaluate/temporal_cv.py`
2. `run_optuna_cv.py`
3. `reports/optuna_real/best_params.json`
4. `reports/optuna_real/report.md`
5. `reports/grid_vs_optuna_real/report.md`
6. terminal tại thư mục gốc dự án

Không cần quay quá trình chạy đủ 30 trial vì lần chạy thật mất khoảng
5–6 phút. Video nên show lệnh, test chạy trực tiếp và các artifact đã sinh từ
lần chạy đầy đủ.

## 4. Kịch bản nói khoảng 3–4 phút

### Đoạn 1 — Bài toán và nguyên tắc chống leakage, 30–40 giây

**Show:** cây thư mục, sau đó mở `src/evaluate/temporal_cv.py`.

**Nói:**

> Phần của em là tối ưu siêu tham số cho KNN recommender. Em không chia dữ liệu
> ngẫu nhiên vì bài toán recommendation phải mô phỏng đúng thứ tự thời gian.
> Toàn bộ 264.510 tương tác được chia thành 5 block thời gian toàn cục. Những
> tương tác có cùng timestamp, thường thuộc cùng một giỏ hàng, luôn nằm chung
> một block để tránh rò rỉ dữ liệu.
>
> Ba fold dùng để chọn mô hình lần lượt là B1 dự đoán B2, B1 cộng B2 dự đoán B3,
> và B1 đến B3 dự đoán B4. Block B5 được khóa và chỉ mở sau khi Optuna đã chốt
> tham số tốt nhất.

### Đoạn 2 — Không gian tìm kiếm và cách chạy, 40–50 giây

**Show:** `run_optuna_cv.py`, tập trung vào phần tạo cấu hình, objective,
`TPESampler`, khóa test và ghi kết quả.

**Nói:**

> Optuna tối ưu `Precision@10` trung bình trên ba temporal fold. Không gian tìm
> kiếm gồm user-based hoặc item-based, cosine hoặc euclidean, có hoặc không
> chuẩn hóa L2, số láng giềng k và shrinkage. Em dùng `TPESampler` với seed 42
> để kết quả có thể tái lập.
>
> Sau khi hoàn thành toàn bộ trial, chương trình mới lấy best parameters, fit
> trên B1 đến B4 và đánh giá đúng một lần trên B5. File
> `locked_test_marker.json` và cơ chế chặn resume sau khi test đã mở giúp tránh
> việc nhìn test rồi tiếp tục tinh chỉnh.

### Đoạn 3 — Chạy test trực tiếp, 20–30 giây

**Show:** terminal và chạy:

```powershell
$env:PYTHONUTF8 = 1
.\.venv\Scripts\python.exe -m pytest -q
```

**Nói khi lệnh chạy xong:**

> Bộ test kiểm tra việc giữ nguyên timestamp group, thứ tự các block, expanding
> window và các trường hợp lỗi. Hiện toàn bộ project có 26 test đều pass.

Nếu chỉ muốn test riêng phần tối ưu:

```powershell
.\.venv\Scripts\python.exe tests\test_optuna_temporal_cv.py
```

### Đoạn 4 — Kết quả Optuna, 45–60 giây

**Show:** `best_params.json`, sau đó `reports/optuna_real/report.md`.

**Nói:**

> Trên dữ liệu thật gồm 4.074 user, 3.145 item và 264.510 tương tác, cấu hình
> tốt nhất xuất hiện ở trial 16: item-based KNN, khoảng cách euclidean, không
> normalize, k bằng 5 và shrinkage bằng 100.
>
> Mean CV Precision@10 là 0,06495. Trên test khóa, KNN đạt Precision@10 bằng
> 0,03778, Recall@10 bằng 0,02345 và coverage bằng 0,45437.
>
> So với Popularity, KNN thấp hơn 9,8% về Precision@10 nhưng cao hơn 24,8% về
> Recall@10 và phủ catalog rộng gấp khoảng 19,6 lần. Vì vậy kết luận trung thực
> là KNN tạo gợi ý đa dạng và bắt được nhiều item liên quan hơn, nhưng chưa
> thắng baseline phổ biến về độ chính xác ở top 10.

### Đoạn 5 — So sánh Optuna với grid cũ, 45–60 giây

**Show:** `reports/grid_vs_optuna_real/report.md`, phần “Budget-matched result”.

**Nói:**

> Để so sánh công bằng, em lấy 20 lượt Optuna đầu tiên và 20 lượt trong lịch
> grid cũ. Cả hai cùng dùng ba temporal fold, nên mỗi phương pháp có 60 lần
> fit.
>
> Optuna đạt CV Precision@10 cao hơn grid 19,4%. Trên cùng block test, mô hình
> do Optuna chọn có Precision@10 cao hơn 14,6%, Recall@10 cao hơn 8% và
> HitRate@10 cao hơn 12%. Coverage giảm 7%, nên đây vẫn là một trade-off.
>
> Thời gian tìm kiếm của Optuna nhanh hơn khoảng 10,7 lần trong benchmark này,
> chủ yếu vì lịch grid cũ có các cấu hình Manhattan dense rất tốn thời gian.
> Do hai phương pháp không dùng hoàn toàn cùng search space, em chỉ kết luận
> Optuna tốt hơn quy trình grid cũ của repository, không khẳng định đây là ưu
> thế tuyệt đối của thuật toán Optuna trong mọi điều kiện.

### Đoạn 6 — Kết luận, 15–20 giây

**Nói:**

> Tóm lại, phần tối ưu đã có quy trình temporal CV chống leakage, tìm kiếm có
> thể tái lập, test khóa và benchmark cùng ngân sách. Optuna cải thiện rõ KNN
> so với lịch grid cũ, nhưng kết quả test cũng cho thấy Popularity vẫn là
> baseline mạnh. Hướng tiếp theo là tối ưu mục tiêu đa tiêu chí giữa Precision,
> Recall và Coverage, hoặc thử mô hình phù hợp hơn với implicit feedback.

## 5. Lệnh chạy đầy đủ để đưa lên slide hoặc phần mô tả video

Không chạy lại vào `reports/optuna_real` vì test của study này đã được mở và
chương trình chủ động chặn resume. Muốn chạy thí nghiệm mới phải dùng thư mục
output mới.

```powershell
$env:PYTHONUTF8 = 1
.\.venv\Scripts\python.exe run_optuna_cv.py `
  --data data/processed `
  --output reports/optuna_run_moi `
  --n-trials 30 `
  --seed 42 `
  --recommend-k 10
```

Lệnh benchmark grid cũ sau khi study mới đã hoàn tất:

```powershell
.\.venv\Scripts\python.exe run_legacy_grid_cv.py `
  --data data/processed `
  --optuna-dir reports/optuna_run_moi `
  --output reports/grid_vs_optuna_run_moi `
  --recommend-k 10
```

## 6. Những nội dung không nên nói hoặc show

- Không nói “Optuna thắng Popularity”; kết quả không chứng minh điều đó.
- Không gọi benchmark grid sau khi B5 đã mở là một holdout mới hoàn toàn.
- Không nói kết quả offline là chất lượng production hay A/B test.
- Không show hoặc nộp `.venv/`, `.git/`, `__pycache__/` và dữ liệu raw trong ZIP.
- Không cuộn toàn bộ code; chỉ show split thời gian, objective, khóa test và
  các bảng kết quả.
