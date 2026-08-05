# Cấu trúc thư mục dự án

```text
recsys-baitap/
├── data/
│   ├── raw/
│   │   └── Online Retail.xlsx
│   └── processed/
│       ├── user_item_matrix.npz
│       ├── timestamps.npz
│       ├── mappings.pkl
│       ├── items.csv
│       └── README.md
├── docs/
│   ├── knn_giaithich.html
│   ├── CAU_TRUC_THU_MUC.md
│   └── KICH_BAN_VIDEO_TOI_UU.md
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_similarity_analysis.ipynb
│   └── 03_demo_fake.ipynb
├── reports/
│   ├── experiment_logs/
│   │   ├── knn_sweep_results.csv
│   │   ├── knn_sweep_summary.md
│   │   ├── knn_refine_results.csv
│   │   ├── knn_refine_summary.md
│   │   └── các ghi chép thí nghiệm khác
│   ├── bang_ket_qua.md
│   ├── ket_qua_validation.csv
│   └── ket_qua_thi_nghiem.csv
├── scripts/
│   ├── run_knn_grid.py
│   └── run_final_fake_test.py
├── src/
│   ├── __init__.py
│   ├── analysis/
│   │   ├── __init__.py
│   │   └── segmentation.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── fake_data.py
│   │   └── loader.py
│   ├── evaluate/
│   │   ├── __init__.py
│   │   └── metrics.py
│   ├── recommend/
│   │   ├── __init__.py
│   │   └── knn.py
│   └── similarity/
│       ├── __init__.py
│       └── metrics.py
├── tests/
│   └── các file test cho similarity, KNN, evaluation và segmentation
├── .gitignore
├── HUONG_DAN.md
├── README.md
├── requirements.txt
└── run_experiments.py
```

## Vai trò của từng nhóm

| Nhóm | Vai trò |
|---|---|
| `data/raw/` | Dữ liệu Online Retail gốc. Không đưa file lớn này lên Git. |
| `data/processed/` | Dữ liệu đã làm sạch và chuyển thành ma trận để mô hình sử dụng. |
| `src/data/` | Đọc, làm sạch, tạo dữ liệu giả và nạp dữ liệu đã xử lý. |
| `src/similarity/` | Chuẩn hóa và tính cosine, Euclidean, Manhattan. |
| `src/recommend/` | Các baseline và mô hình KNN user-based/item-based. |
| `src/evaluate/` | Chia thời gian, tính Precision/Recall/HitRate/Coverage và kiểm định thống kê. |
| `src/analysis/` | Phân nhóm người dùng bằng K-Means, là phần phân tích bổ sung. |
| `scripts/` | Các lệnh chạy thí nghiệm nhỏ, quét cấu hình và kiểm tra cuối trên dữ liệu giả. |
| `reports/experiment_logs/` | Bằng chứng của các vòng sweep/refine và ghi chép từng thí nghiệm. |
| `reports/` | Kết quả do pipeline chính xuất ra. |
| `notebooks/` | EDA, phân tích similarity và demo trực quan. |
| `tests/` | Kiểm tra công thức, interface và các trường hợp biên. |
| `run_experiments.py` | Điểm vào chính: train → validation → khóa cấu hình → test. |

## Các file thuộc phần tối ưu

- `run_experiments.py`: định nghĩa không gian cấu hình, chọn cấu hình bằng `Precision@10` trên validation và chỉ sau đó mới đánh giá test.
- `src/recommend/knn.py`: nơi các tham số `mode`, `metric`, `norm`, `k`, `shrinkage` và `similarity_transform` được sử dụng.
- `scripts/run_knn_grid.py`: grid search nhỏ trên dữ liệu giả, phù hợp để minh họa nhanh.
- `reports/experiment_logs/knn_sweep_results.csv`: kết quả vòng quét rộng trên dữ liệu thật.
- `reports/experiment_logs/knn_refine_results.csv`: kết quả vòng tinh chỉnh quanh vùng tham số tốt.
- `reports/experiment_logs/knn_refine_summary.md`: bản tóm tắt dễ trình bày trong video.
- `reports/ket_qua_validation.csv`: bảng dùng để chứng minh cách pipeline chọn cấu hình.
- `reports/ket_qua_thi_nghiem.csv`: kết quả test cuối của lần chạy pipeline gần nhất; hiện là dữ liệu giả.

## Vì sao giữ các file `__init__.py` rỗng?

Sáu file `__init__.py` hiện không chứa code, nhưng chúng đánh dấu `src` và các thư mục con là package Python rõ ràng. Repo đang dùng nhiều import như:

```python
from src.data.loader import load_processed
from src.recommend.knn import KNNRecommender
from src.evaluate.metrics import danh_gia
```

Python mới có thể chạy một số trường hợp không cần `__init__.py` nhờ namespace package, nhưng việc xóa sẽ làm hành vi phụ thuộc vào phiên bản Python, test runner, IDE và cách khởi chạy. Giữ các file này không gây chi phí đáng kể và giúp cấu trúc package ổn định, nên không nên xóa.
