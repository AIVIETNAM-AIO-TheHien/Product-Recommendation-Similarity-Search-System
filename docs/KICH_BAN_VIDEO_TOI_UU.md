# Kịch bản video demo — phần tối ưu KNN

## 1. Thông điệp chính

Phần tối ưu không phải là “thử thật nhiều tham số rồi lấy số đẹp nhất”. Quy trình đúng của dự án là:

1. Chia tương tác theo thời gian thành train/validation/test.
2. Học mô hình trên train.
3. So sánh cấu hình trên validation bằng chỉ số chính `Precision@10`.
4. Khóa cấu hình thắng.
5. Fit lại trên train + validation.
6. Chỉ dùng test một lần để đánh giá cuối.

Kết quả sweep/refine hiện có trên Online Retail cho thấy vùng cấu hình triển vọng nhất là:

```text
mode       = item_based
metric     = cosine
norm       = none
k          = 5
shrinkage  = 40
transform  = inverse_plus_one
```

Đây là **kết quả tối ưu thăm dò trên dữ liệu thật**, chưa nên gọi là kết quả test cuối độc lập vì các log hiện tại mô tả nhiều cấu hình được chấm trực tiếp trên test. Muốn có kết luận cuối để nộp, cần chạy lại sweep trên validation rồi test đúng một lần.

## 2. Chuẩn bị màn hình trước khi quay

Mở sẵn các tab theo đúng thứ tự:

1. `run_experiments.py`
2. `src/recommend/knn.py`
3. `reports/experiment_logs/knn_sweep_summary.md`
4. `reports/experiment_logs/knn_refine_summary.md`
5. `reports/experiment_logs/knn_refine_results.csv`
6. `reports/bang_ket_qua.md`
7. Terminal tại thư mục gốc `recsys-baitap`

Không cần mở file Excel thô trong video. Không nên chạy full sweep dữ liệu thật trực tiếp khi quay vì thời gian lâu và kết quả terminal khó theo dõi. Hãy dùng bảng kết quả đã lưu để trình bày, sau đó chạy smoke demo trên dữ liệu giả nếu cần chứng minh pipeline hoạt động.

Nếu máy chưa có môi trường chạy riêng cho repo, tạo lại một virtual environment
cục bộ. Không nên dùng lại `.venv` được chép từ máy của thành viên khác vì đường
dẫn Python bên trong có thể không còn hợp lệ:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Lệnh chuẩn bị trên PowerShell:

```powershell
$env:PYTHONUTF8 = 1
.\.venv\Scripts\python.exe run_experiments.py --fake --quick
```

Lệnh chạy dữ liệu thật sau khi đã chuẩn bị thời gian:

```powershell
$env:PYTHONUTF8 = 1
.\.venv\Scripts\python.exe run_experiments.py --data data/processed --quick
```

Lưu ý: lệnh trên sẽ ghi lại ba file kết quả trong `reports/`. Không chạy ngay trước khi quay nếu muốn giữ nguyên các bảng hiện tại.

## 3. Shot list và lời thoại gợi ý

### Cảnh 1 — Giới thiệu phạm vi, khoảng 20 giây

**Màn hình:** cây thư mục, nhấn vào `run_experiments.py`, `src/recommend/knn.py` và `reports/experiment_logs/`.

**Lời nói:**

> Phần em phụ trách là tối ưu mô hình KNN. Mục tiêu không chỉ là tìm cấu hình có điểm cao, mà còn phải bảo đảm cách chọn tham số không làm rò rỉ dữ liệu test. Em tổ chức phần này thành code chạy thí nghiệm, mô hình nhận tham số và các bảng log để mọi kết quả có thể kiểm tra lại.

### Cảnh 2 — Giải thích quy trình tối ưu, khoảng 35 giây

**Màn hình:** `run_experiments.py`, chỉ vào `train_val_test_split_temporal`, `danh_gia_validation` và `danh_gia_test_cuoi`.

**Lời nói:**

> Dữ liệu được chia theo thời gian theo tỷ lệ 60 phần trăm train, 20 phần trăm validation và 20 phần trăm test. Train dùng để học mô hình, validation dùng để chọn cấu hình theo Precision@10. Sau khi khóa cấu hình tốt nhất, em gộp train với validation để fit lại, rồi mới đánh giá test. Cách chia theo thời gian mô phỏng đúng bài toán dùng hành vi quá khứ để dự đoán tương lai.

### Cảnh 3 — Cho xem các tham số đã tối ưu, khoảng 45 giây

**Màn hình:** `src/recommend/knn.py`, chỉ vào hàm khởi tạo `KNNRecommender`.

**Lời nói:**

> Em khảo sát sáu nhóm tham số. `mode` so sánh user-based với item-based. `metric` so sánh cosine, Euclidean và Manhattan. `norm` kiểm tra các cách chuẩn hóa. `k` là số láng giềng. `shrinkage` giảm độ tin cậy của những cặp chỉ có rất ít tương tác chung. Cuối cùng, `similarity_transform` quy đổi khoảng cách về cùng quy ước số lớn hơn nghĩa là giống hơn. Phần tối ưu hiện tại là staged grid search có kiểm soát, không phải Optuna.

### Cảnh 4 — Vòng sweep rộng, khoảng 35 giây

**Màn hình:** `knn_sweep_summary.md`, sau đó lướt nhanh `knn_sweep_results.csv`.

**Lời nói:**

> Ở vòng đầu, em quét 61 dòng kết quả để xác định vùng tham số tốt. Kết quả cho thấy item-based với cosine, không chuẩn hóa và k nhỏ hoạt động tốt nhất. Với k bằng 5 và shrinkage bằng 20, Precision@10 đạt khoảng 0,0461. Vòng này giúp thu hẹp không gian tìm kiếm thay vì tiếp tục thử dàn trải.

### Cảnh 5 — Vòng refine và kết quả tốt nhất, khoảng 55 giây

**Màn hình:** `knn_refine_summary.md`, giữ màn hình tại bảng “Best configuration overall”.

**Lời nói:**

> Ở vòng tinh chỉnh 25 cấu hình, em tập trung vào k bằng 3, 5, 7 và shrinkage từ 10 đến 40. Cấu hình tốt nhất là item-based, cosine, không chuẩn hóa, k bằng 5 và shrinkage bằng 40. Trên bảng thăm dò Online Retail, Precision@10 đạt 0,0467, Recall@10 đạt 0,0833, HitRate@10 đạt 0,3351 và Coverage đạt 0,6537.
>
> So với Popularity có Precision@10 là 0,0212, cấu hình này tăng đúng 120 phần trăm. HitRate tăng khoảng 80,3 phần trăm. Coverage tăng từ 1,53 phần trăm danh mục lên 65,37 phần trăm, tương đương khoảng 42,8 lần. Điều này có nghĩa là mô hình vừa gợi ý trúng tốt hơn, vừa không chỉ lặp lại một nhóm rất nhỏ các sản phẩm bán chạy.

### Cảnh 6 — Giải thích vì sao chọn cấu hình này, khoảng 35 giây

**Màn hình:** đặt cạnh nhau vài dòng đầu của `knn_refine_results.csv`.

**Lời nói:**

> Em chọn k bằng 5 vì đây là cấu hình cao nhất theo chỉ số chính Precision@10. K bằng 7 có Recall cao hơn một chút nhưng Precision thấp hơn, nên đó là một đánh đổi giữa bắt được nhiều sản phẩm liên quan và giữ top 10 chính xác. Shrinkage bằng 40 tốt hơn vùng 10 đến 30, nhưng mức tăng so với shrinkage 20 không lớn, nên em xem đây là vùng tối ưu cần được xác nhận lại chứ không kết luận tuyệt đối.

### Cảnh 7 — Nói rõ giới hạn để tránh bị hỏi vặn, khoảng 30 giây

**Màn hình:** quay lại phần đầu `run_experiments.py` hoặc mục cảnh báo ở đầu tài liệu này.

**Lời nói:**

> Em tách hai loại bằng chứng. Kết quả trên dữ liệu giả chứng minh pipeline và phép đo chạy đúng, nhưng không đại diện cho chất lượng thực tế. Các bảng Online Retail hiện chứng minh vùng tham số triển vọng, nhưng do lịch sử log có nhiều cấu hình đã được so trên test nên em gọi đây là kết quả thăm dò. Bước nghiệm thu cuối là chạy lại toàn bộ sweep trên validation, khóa cấu hình, rồi chấm test đúng một lần.

### Cảnh 8 — Kết luận, khoảng 20 giây

**Màn hình:** cấu hình tốt nhất và bốn metric.

**Lời nói:**

> Kết luận của phần tối ưu là item-based KNN phù hợp hơn user-based trên dữ liệu này; cosine và k nhỏ cho kết quả tốt nhất; shrinkage giúp kiểm soát các quan hệ ít bằng chứng. Cấu hình ứng viên cuối là item-based, cosine, norm none, k bằng 5 và shrinkage bằng 40. Việc còn lại là xác nhận cấu hình này bằng quy trình validation và locked test sạch.

## 4. Bảng số liệu nên ghim trong video

| Mô hình | Precision@10 | Recall@10 | HitRate@10 | Coverage |
|---|---:|---:|---:|---:|
| Popularity | 0.0212 | 0.0294 | 0.1858 | 0.0153 |
| KNN tốt nhất trong refine | 0.0467 | 0.0833 | 0.3351 | 0.6537 |
| Thay đổi | +120.0% | — | +80.3% | 42.8 lần |

Không nên đọc quá nhiều chữ số thập phân. Khi nói, làm tròn bốn chữ số cho metric và một chữ số cho phần trăm.

## 5. Nếu video rất ngắn — bản nói khoảng 60 giây

> Em phụ trách tối ưu KNN theo quy trình train, validation và test theo thời gian. Em khảo sát mode user-based và item-based, ba metric, các cách chuẩn hóa, số láng giềng k, shrinkage và cách biến đổi similarity. Vòng sweep rộng giúp xác định item-based, cosine và k nhỏ là vùng tốt; vòng refine cho ứng viên tốt nhất là norm none, k bằng 5 và shrinkage bằng 40. Trên bảng thăm dò Online Retail, Precision@10 đạt 0,0467, cao hơn Popularity 120 phần trăm; HitRate tăng khoảng 80,3 phần trăm; Coverage tăng từ 1,53 lên 65,37 phần trăm danh mục. Tuy nhiên em không gọi đây là locked-test cuối vì log cũ đã dùng test cho nhiều cấu hình. Bước cuối là chọn lại hoàn toàn trên validation, khóa cấu hình rồi test đúng một lần.

## 6. Câu hỏi phản biện có thể gặp

### Vì sao dùng `Precision@10` để chọn mô hình?

Vì giao diện trả đúng 10 gợi ý và mục tiêu chính là giữ danh sách top 10 có tỷ lệ sản phẩm liên quan cao. Recall, HitRate và Coverage vẫn được theo dõi như chỉ số phụ để tránh tối ưu một chiều.

### Vì sao item-based tốt hơn user-based?

Trong dữ liệu mua hàng thưa, quan hệ đồng mua giữa sản phẩm ổn định hơn quan hệ giữa toàn bộ lịch sử người dùng. Sweep hiện tại cũng xác nhận điều này: user-based tốt nhất chỉ đạt Precision@10 khoảng 0,0166, thấp hơn cả Popularity 0,0212.

### Vì sao không chuẩn hóa lại tốt hơn?

Online Retail là implicit feedback: ô khác 0 chủ yếu biểu diễn đã có tương tác, không phải thang điểm 1–5. Một số phép chuẩn hóa có thể làm biến dạng tín hiệu nhị phân hoặc tạo giá trị âm không cần thiết. Kết quả sweep cho thấy `norm=none` đứng đầu trong không gian đã thử.

### Shrinkage có ý nghĩa gì?

Cosine có thể đánh giá một cặp sản phẩm rất giống nhau chỉ vì chúng có một vài người mua chung. Shrinkage nhân độ giống với `n_chung / (n_chung + shrinkage)`, nên cặp có ít bằng chứng bị kéo gần về 0.

### Có dùng Optuna hoặc GridSearchCV không?

Không. Đây là staged manual grid search: quét rộng để tìm vùng tốt rồi quét hẹp quanh vùng đó. Không nên nói đã dùng Optuna hoặc GridSearchCV.

### Kết quả dữ liệu thật đã là kết quả cuối chưa?

Chưa hoàn toàn. Các bảng hiện tại có giá trị thăm dò nhưng log mô tả nhiều cấu hình được đo trên test. Kết quả cuối hợp lệ cần chọn cấu hình trên validation và chỉ mở test một lần.

## 7. Những câu không nên nói

- “Đây là kết quả production.”
- “Em đã dùng Optuna.”
- “Đây là test cuối hoàn toàn độc lập.”
- “KNN chắc chắn tốt hơn mọi baseline.”
- “Dữ liệu giả chứng minh mô hình tốt trên dữ liệu thật.”
- “Shrinkage 40 là tối ưu toàn cục.”

Nên thay bằng:

- “Đây là cấu hình tốt nhất trong không gian tham số đã thử.”
- “Kết quả thật hiện là bằng chứng thăm dò.”
- “Pipeline chính đã có cơ chế validation và locked test; bước tiếp theo là chạy lại sạch theo cơ chế đó.”
