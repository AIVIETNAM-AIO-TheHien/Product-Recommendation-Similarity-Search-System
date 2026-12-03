# AIO Conquer 2026 · Gợi ý sản phẩm bằng KNN

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Optuna](https://img.shields.io/badge/Optuna-B45309)](run_optuna_cv.py)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](streamlit_app.py)

Dự án Module 02 xây dựng hệ thống gợi ý sản phẩm bằng user-based và item-based KNN trên dữ liệu Online Retail. Mô hình được tinh chỉnh bằng Optuna với các fold theo thời gian để tránh dùng giao dịch tương lai khi chọn tham số.

[Xem báo cáo](reports/optuna_real/report.md) · [Xem kết quả test](reports/optuna_real/test_results.csv) · [Chạy nhanh](#chạy-nhanh)

## Kết quả

Kết quả offline trên block thời gian cuối (B5), tách khỏi các fold dùng để tuning:

| Mô hình | Precision@10 | Recall@10 | HitRate@10 | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Random | 0.00842 | 0.00318 | 0.07804 | 0.99746 |
| Popularity | **0.04186** | 0.01879 | **0.29406** | 0.02321 |
| KNN | 0.03778 | **0.02345** | 0.25995 | 0.45437 |

So với Popularity, KNN có Recall@10 cao hơn và gợi ý được nhiều sản phẩm khác nhau hơn, nhưng Precision@10 thấp hơn. Random có coverage cao nhất, song chỉ số xếp hạng thấp nhất. Đây là so sánh offline, không phải kết quả A/B test.

## Chạy nhanh

```bash
git clone https://github.com/AIVIETNAM-AIO-TheHien/Product-Recommendation-Similarity-Search-System.git
cd Product-Recommendation-Similarity-Search-System
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS và Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Dashboard đọc kết quả thí nghiệm đã lưu và không tự chạy lại Optuna. Giữ phiên bản Streamlit và Starlette trong `requirements.txt` để tránh lỗi tương thích.

## Dữ liệu và thiết kế thí nghiệm

- **Dữ liệu:** chuyển giao dịch Online Retail thành tương tác user–item ngầm định. Mỗi cặp lặp lại giữ timestamp sớm nhất.
- **Mô hình:** KNN theo user hoặc item, có nhiều hàm similarity và cơ chế shrinkage. Popularity là baseline và phương án dự phòng khi thiếu lịch sử.
- **Validation:** mở rộng cửa sổ train theo từng fold từ B1 đến B4; chỉ dùng B5 để đọc kết quả cuối. Với thí nghiệm mới, dùng `python run_optuna_cv.py --n-trials 50 --tune-only` nếu đã xem B5.

## Cấu trúc repo

| Vị trí | Nội dung |
| --- | --- |
| [`src/`](src/) | Tiền xử lý, similarity, KNN, temporal CV và phân nhóm người dùng |
| [`run_optuna_cv.py`](run_optuna_cv.py) | Tinh chỉnh hyperparameter bằng Optuna |
| [`reports/`](reports/) | Metrics, tham số, kết quả validation và phân tích lỗi |
| [`streamlit_app.py`](streamlit_app.py) | Dashboard thí nghiệm |
| [`tests/`](tests/) | Kiểm thử pipeline |

[Xem repo nhóm gốc](https://github.com/AIVIETNAM-AIO-tuankietdzvl1/recsys-baitap) · [Đọc README chi tiết trước khi rút gọn](https://github.com/AIVIETNAM-AIO-TheHien/Product-Recommendation-Similarity-Search-System/blob/88fde9045928a5ef4aa2e056056d740212031275/README.md)
