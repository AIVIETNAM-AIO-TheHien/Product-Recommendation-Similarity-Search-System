# Báo cáo thành viên D — Tuần 1

## Tóm tắt kỹ thuật

Thành viên D đã hoàn thành khung đánh giá recommender trên **fake data**: hai baseline Random/Popularity, chia dữ liệu theo thời gian thành train/validation/test, bốn thước đo Top-N, grid search KNN, paired t-test, khoảng tin cậy 95%, phân tích lỗi theo lượng lịch sử và notebook demo.

Trên fake data cố định `100 user × 150 item`, `seed=42`, cấu hình thắng validation là **user-based KNN, cosine, không chuẩn hóa, k=10**. Khi fit lại bằng train + validation và đánh giá test đúng một lần, KNN đạt **Precision@10 = 0.0613**, cao hơn Popularity `0.0129`; chênh lệch trung bình `0.0484`, KTC 95% `[0.0319; 0.0649]`, `p = 8.661 × 10⁻⁸`, Cohen's `d = 0.603`.

Kết quả này xác nhận code và quy trình đánh giá hoạt động trên dữ liệu giả có cấu trúc. Đây **chưa phải kết luận chất lượng trên Online Retail**; toàn bộ thí nghiệm phải được chạy lại trên dữ liệu processed thật.

---

## 5. Đánh giá *(Thành viên D)*

### 5.1. Thiết kế đánh giá

#### Dữ liệu và cách chia

Fake data được sinh bởi [`src/data/fake_data.py`](../src/data/fake_data.py#L15), gồm:

| Thuộc tính | Giá trị |
|---|---:|
| Số user | 100 |
| Số item | 150 |
| Tổng tương tác | 1.216 |
| Train | 734 |
| Validation | 241 |
| Test | 241 |
| Seed | 42 |
| Ngưỡng “thích” | Rating ≥ 4 |

Dữ liệu được chia **theo thời gian cho từng user**, không chia ngẫu nhiên:

- 60% tương tác cũ nhất → train.
- 20% tiếp theo → validation.
- 20% mới nhất → test.

Hàm chia nằm tại [`train_val_test_split_temporal()`](../src/evaluate/metrics.py#L18) và được kiểm tra trong [`test_baseline.py`](../tests/test_baseline_fakedata/test_baseline.py#L13).

Thiết kế ban đầu 80/20 đã được đổi thành 60/20/20 vì dự án cần validation để chọn `mode`, `metric`, cách chuẩn hóa và `k`. Nếu chỉnh tham số trực tiếp trên test thì kết quả test sẽ bị thiên lệch.

> Chia ngẫu nhiên có thể đưa tương tác tương lai vào train để dự đoán quá khứ, tạo ra kết quả đẹp giả tạo. Chia theo thời gian mô phỏng đúng tình huống triển khai: dùng lịch sử để dự đoán hành vi tiếp theo.

Sau khi chọn cấu hình bằng validation, train và validation được gộp lại để fit lần cuối; test chỉ dùng một lần để báo cáo kết quả cuối. Luồng này được triển khai tại [`run_experiments.py`](../run_experiments.py#L220) và minh họa trong [`demo_fake_recommender.ipynb`](../notebooks/demo_fake_recommender.ipynb).

#### Thước đo

Các thước đo được cài đặt trong [`danh_gia()`](../src/evaluate/metrics.py#L122):

- **Precision@10:** số item gợi ý đúng chia cho 10; đo mức “sạch” của danh sách gợi ý.
- **Recall@10:** số item gợi ý đúng chia cho tổng item user thực sự thích trong tập đánh giá; đo mức bỏ sót.
- **HitRate@10:** tỷ lệ user có ít nhất một gợi ý đúng.
- **Coverage:** tỷ lệ item khác nhau từng được gợi ý trên toàn bộ kho hàng; coverage thấp thể hiện popularity bias.

Tập item user thực sự thích được lấy bởi [`lay_do_thich()`](../src/evaluate/metrics.py#L106). Với fake data, chỉ tương tác có rating từ 4 trở lên được xem là thích. Kiểm tra nhỏ trong [`test_lay_do_thich.py`](../tests/test_baseline_fakedata/test_lay_do_thich.py#L13) xác nhận rating `3` bị loại và rating `4` được giữ.

#### Baseline

Hai baseline nằm trong [`src/recommend/knn.py`](../src/recommend/knn.py):

- [`RandomRecommender`](../src/recommend/knn.py#L100): chọn ngẫu nhiên các item user chưa tương tác; đây là “sàn” kiểm tra lỗi.
- [`PopularityRecommender`](../src/recommend/knn.py#L42): xếp hạng item theo số user từng tương tác, loại các item user đã biết.

[`test_baseline.py`](../tests/test_baseline_fakedata/test_baseline.py#L13) xác nhận cả hai baseline trả được top-10 từ train. [`test_evaluate_baselines.py`](../tests/test_baseline_fakedata/test_evaluate_baselines.py#L18) xác nhận hai baseline chạy được qua cùng một hàm đánh giá.

---

### 5.2. Kết quả chính

#### Cấu hình KNN thắng trên validation

Grid search trong [`run_knn_grid.py`](../tests/test_baseline_fakedata/run_knn_grid.py#L18) thử **48 cấu hình**:

- `mode`: user-based, item-based.
- `metric`: cosine, euclidean, manhattan.
- `norm`: none, mean-center.
- `k`: 5, 10, 20, 40.

Kết quả validation tốt nhất:

| Mode | Metric | Chuẩn hóa | k | Precision@10 | Recall@10 | HitRate@10 | Coverage |
|---|---|---|---:|---:|---:|---:|---:|
| **User-based** | **Cosine** | **Không** | **10** | **0.0553** | **0.3005** | **0.4894** | **0.8200** |

Popularity trên cùng validation đạt Precision@10 `0.0138`. Vì vậy KNN tăng khoảng **300%** so với Popularity, tức Precision của KNN bằng khoảng bốn lần baseline:

```text
(0.0553 / 0.0138 - 1) × 100% ≈ 300%
```

#### Kết quả test cuối

Cấu hình thắng được fit lại trên `train + validation = 975` tương tác và đánh giá trên `241` tương tác test. Có `93` user có ít nhất một item test đạt rating từ 4 trở lên.

| Mô hình | Precision@10 | Recall@10 | HitRate@10 | Coverage |
|---|---:|---:|---:|---:|
| Random | 0.0161 | 0.0878 | 0.1613 | **1.0000** |
| Popularity | 0.0129 | 0.0681 | 0.1183 | 0.1000 |
| **KNN user-based, cosine, k=10** | **0.0613** | **0.2948** | **0.5161** | 0.9133 |

KNN thắng cả Random và Popularity trên Precision, Recall và HitRate. Popularity chỉ chạm 10% kho item, thể hiện popularity bias rõ rệt. Random có Coverage 100% nhưng chất lượng thấp vì độ phủ cao không đồng nghĩa gợi ý đúng.

Một kết quả cần lưu ý là Random có Precision@10 `0.0161`, nhỉnh hơn Popularity `0.0129` trên test giả nhỏ này. Điều đó không làm thay đổi kết luận KNN thắng cả hai baseline, nhưng cho thấy Popularity không phải lúc nào cũng mạnh trên dữ liệu synthetic được chia theo nhóm gu.

#### Đọc kết quả grid search

**Metric thắng — Cosine.**

So sánh công bằng tại user-based, không chuẩn hóa, `k=10`:

| Metric | Precision@10 |
|---|---:|
| **Cosine** | **0.0553** |
| Euclidean | 0.0319 |
| Manhattan | 0.0298 |

Cosine phù hợp nhất với fake data thưa vì nó chú trọng hướng của vector sở thích hơn độ lớn tuyệt đối.

**Chuẩn hóa — mean-center làm kết quả giảm.**

Tại user-based, cosine, `k=10`:

| Chuẩn hóa | Precision@10 | Recall@10 | HitRate@10 | Coverage |
|---|---:|---:|---:|---:|
| **Không chuẩn hóa** | **0.0553** | **0.3005** | **0.4894** | 0.8200 |
| Mean-center | 0.0319 | 0.1729 | 0.2979 | 0.8200 |

Mean-center làm Precision@10 giảm `0.0234`, tương đương giảm khoảng `42.3%` so với không chuẩn hóa.

**k tối ưu — k=10 trong tập giá trị đã thử.**

| k | Precision@10 |
|---:|---:|
| 5 | 0.0543 |
| **10** | **0.0553** |
| 20 | 0.0309 |
| 40 | 0.0181 |

`k=5` gần bằng `k=10` nhưng thấp hơn nhẹ. Khi tăng lên 20–40 láng giềng, nhiều user ít tương đồng được đưa vào phép tính, làm tín hiệu cá nhân bị trung bình hóa.

**User-based thắng Item-based về Precision trong phép so sánh cùng cấu hình.**

Tại cosine, không chuẩn hóa, `k=10`:

| Mode | Precision@10 | Recall@10 | HitRate@10 | Coverage |
|---|---:|---:|---:|---:|
| **User-based** | **0.0553** | **0.3005** | **0.4894** | 0.8200 |
| Item-based | 0.0489 | 0.2332 | 0.3936 | **0.9867** |

User-based có chất lượng chính xác tốt hơn; Item-based phủ kho hàng rộng hơn. Đây là trade-off giữa độ chính xác và độ đa dạng cần kiểm tra lại trên Online Retail.

---

### 5.3. Kiểm định thống kê

Các hàm thống kê nằm tại:

- [`khoang_tin_cay()`](../src/evaluate/metrics.py#L211).
- [`so_sanh_hai_mo_hinh()`](../src/evaluate/metrics.py#L243).
- Test công thức bằng mẫu nhỏ: [`test_statistics.py`](../tests/test_baseline_fakedata/test_statistics.py#L1).
- Test paired t-test trên kết quả recommender: [`test_statistics_models.py`](../tests/test_baseline_fakedata/test_statistics_models.py#L1).

Paired t-test được dùng vì cùng một user được chấm bởi cả hai mô hình. Phép kiểm định so sánh Precision@10 theo từng user, thay vì coi hai nhóm user là độc lập.

| So sánh | Chênh lệch trung bình | KTC 95% | p-value | Cohen's d | Kết luận |
|---|---:|---:|---:|---:|---|
| KNN tốt nhất − Popularity, trên test | **+0.0484** | `[0.0319; 0.0649]` | `8.661 × 10⁻⁸` | `0.603` | KNN cao hơn, khác biệt có ý nghĩa thống kê |
| Có mean-center − Không chuẩn hóa, trên validation | **−0.0234** | `[-0.0352; -0.0116]` | `0.000158` | `−0.406` | Mean-center thấp hơn, khác biệt có ý nghĩa thống kê |

**Diễn giải:**

- KTC 95% của chênh lệch KNN − Popularity hoàn toàn lớn hơn 0, nên dữ liệu test giả cung cấp bằng chứng KNN tốt hơn Popularity về Precision@10.
- `p < 0.05` trả lời rằng khác biệt khó giải thích chỉ bằng dao động ngẫu nhiên trong mẫu này.
- Cohen's `d = 0.603` cho thấy mức chênh lệch KNN − Popularity không chỉ có ý nghĩa thống kê mà còn có kích thước hiệu ứng trung bình.
- Mean-center làm kết quả giảm có ý nghĩa trong cấu hình được kiểm tra. Không nên suy rộng rằng mọi loại chuẩn hóa đều xấu trước khi chạy dữ liệu thật.

---

### 5.4. Phân tích lỗi — hệ thống gợi ý dở cho ai?

Phân tích lỗi được cài đặt tại [`phan_tich_loi()`](../src/evaluate/metrics.py#L336). User được chia thành bốn nhóm gần bằng nhau theo số tương tác trong train + validation.

| Nhóm lịch sử | Số user | Số tương tác train+val | Precision@10 | Recall@10 | HitRate@10 |
|---|---:|---:|---:|---:|---:|
| Nhóm 1 — ít nhất | 24 | 4–9 | **0.0292** | 0.1875 | **0.2917** |
| Nhóm 2 | 23 | 9–10 | 0.0739 | 0.3696 | 0.5652 |
| Nhóm 3 | 23 | 10–11 | 0.0478 | 0.2319 | 0.4348 |
| Nhóm 4 — nhiều nhất | 23 | 11–18 | **0.0957** | 0.3949 | **0.7826** |

**Phát hiện:** nhóm có ít lịch sử nhất chỉ đạt Precision@10 `0.0292`, trong khi nhóm nhiều lịch sử nhất đạt `0.0957`, cao hơn khoảng `3.28` lần. HitRate tăng từ `29.2%` lên `78.3%`. Kết quả phù hợp với cold-start problem: mô hình khó học gu khi user có ít tương tác.

Quan hệ không hoàn toàn tăng đều: nhóm 3 thấp hơn nhóm 2. Vì mỗi nhóm chỉ có 23–24 user và đây là fake data, không nên kết luận số tương tác là nguyên nhân duy nhất quyết định chất lượng.

**Ý nghĩa thực tế:** nếu định nghĩa nhóm rủi ro là 25% user có lịch sử ít nhất, thì `24/93 = 25.8%` user được đánh giá đang thuộc nhóm có chất lượng thấp nhất. Khi triển khai thật, nhóm này nên có chiến lược riêng như Popularity theo phân khúc, onboarding hỏi sở thích hoặc mô hình lai.

---

## Kiểm tra đã thực hiện

Các script dưới đây được chạy lại bằng `.venv` trên mã nguồn hiện tại:

| File kiểm tra | Nội dung | Kết quả |
|---|---|---|
| [`test_baseline.py`](../tests/test_baseline_fakedata/test_baseline.py) | Split và top-10 của Random/Popularity | PASS |
| [`test_lay_do_thich.py`](../tests/test_baseline_fakedata/test_lay_do_thich.py) | Lọc item thích theo rating ≥ 4 | PASS |
| [`test_evaluate_baselines.py`](../tests/test_baseline_fakedata/test_evaluate_baselines.py) | Precision/Recall/HitRate/Coverage của baseline | PASS |
| [`test_knn_validation.py`](../tests/test_baseline_fakedata/test_knn_validation.py) | KNN chạy qua hệ thống đánh giá | PASS; KNN item-based k=20 tăng 215.38% so với Popularity trên validation |
| [`run_knn_grid.py`](../tests/test_baseline_fakedata/run_knn_grid.py) | Grid search 48 cấu hình | PASS; thắng: user-based/cosine/k=10 |
| [`test_statistics.py`](../tests/test_baseline_fakedata/test_statistics.py) | Khoảng tin cậy, paired t-test, Cohen's d bằng mẫu kiểm tra | PASS |
| [`test_statistics_models.py`](../tests/test_baseline_fakedata/test_statistics_models.py) | Paired t-test trên 94 user validation | PASS; `p = 9.291 × 10⁻⁸` |
| [`run_final_fake_test.py`](../tests/test_baseline_fakedata/run_final_fake_test.py) | Fit train+validation và chạy test | PASS về tích hợp |
| [`demo_fake_recommender.ipynb`](../notebooks/demo_fake_recommender.ipynb) | Demo top-to-bottom và gợi ý cho user cụ thể | 8/8 code cell chạy, 0 lỗi |

Lệnh chạy lại các script sau khi chúng được đặt trong thư mục con:

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe .\tests\test_baseline_fakedata\run_knn_grid.py
```

Các test tự thêm root repository vào `sys.path`, nên có thể chạy trực tiếp từ thư mục gốc của dự án.

---

## Giới hạn và điểm cần sửa

1. **Toàn bộ số liệu tuần 1 là fake data.** Chúng chỉ chứng minh pipeline hoạt động và KNN bắt được cấu trúc gu do bộ sinh dữ liệu tạo ra.
2. [`run_experiments.py`](../run_experiments.py#L220) hiện sinh fake data `300 × 400` và dùng grid rút gọn khác. Báo cáo tuần 1 không trộn số liệu đó với cohort `100 × 150`.
3. Grid search thử 48 cấu hình trên cùng validation; chưa hiệu chỉnh cho multiple comparisons. Test riêng được giữ lại giúp giảm selection bias, nhưng kết quả vẫn cần được xác nhận trên dữ liệu thật.
4. `pytest` chưa được cài trong `.venv`; tám script kiểm tra của D đã chạy độc lập và PASS, nhưng chưa có một lệnh pytest duy nhất gom toàn bộ suite.

## Công việc tiếp theo

1. Chạy cùng quy trình trên `data/processed` của Online Retail với `nguong=None`.
2. Chọn cấu hình bằng validation thật, khóa cấu hình rồi đánh giá test đúng một lần.
3. Xuất bảng validation, test cuối, kiểm định thống kê và phân tích cold-start cho báo cáo chính thức.

## Câu hỏi cần trả lời ở tuần tiếp theo

- Cấu hình thắng fake data có còn thắng trên Online Retail không?
- Popularity có mạnh hơn Random trên dữ liệu mua hàng thật không?
- User-based có còn tốt hơn Item-based khi số user và item tăng mạnh không?
- Mean-center giảm chất lượng do đặc điểm fake rating hay do cách chuẩn hóa hiện tại?
- Mức độ cold-start trên Online Retail ảnh hưởng bao nhiêu phần trăm khách hàng?
