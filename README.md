# Product Recommendation & Similarity Search System
**AIO Conquer 2026 — Module 02**

Bộ khung để team **TỰ VIẾT**. Mọi hàm cốt lõi đều để trống, chỉ có:
- Chữ ký hàm + kiểu dữ liệu vào/ra (để 5 người ghép được với nhau)
- Docstring giải thích **ý tưởng, công thức, và các bẫy**
- Test tự động cho bạn biết code mình đúng hay sai

**Không có đáp án.** Đó là chủ ý.

---

## Vì sao làm kiểu này

Checklist của chương trình hỏi thẳng:
> *"Nếu dùng thư viện hoặc model có sẵn, team có hiểu vai trò của chúng trong pipeline không?"*

Giám khảo sẽ hỏi "vì sao dòng này lại `np.maximum(d2, 0)`?". Code không phải mình viết thì không trả lời được, và hỏng cả buổi thuyết trình.

Ngoài ra tài liệu Module 02 nhấn mạnh: *"Một project tốt cần thể hiện được quy trình có logic... không chỉ trình bày kết quả cuối cùng."* Quy trình là thứ chỉ có khi mình thật sự làm.

---

## Dataset của dự án: **Online Retail** (đã chốt)

Dữ liệu **mua hàng** (implicit feedback): đã mua = "thích", không có điểm sao.
Hệ quả cấu hình: `NGUONG = None` (đã set sẵn trong `run_experiments.py`).

Tải về, giải nén vào `data/raw/`:
- **Online Retail** (UCI, bản gốc 2010–2011): https://archive.ics.uci.edu/static/public/352/online+retail.zip
  → đặt thành `data/raw/Online Retail.xlsx`
- *(tùy chọn, nhiều dữ liệu hơn)* Online Retail II (2009–2011): https://archive.ics.uci.edu/dataset/502/online+retail+ii

`data/raw/` nằm trong `.gitignore` — mỗi người tự tải về máy mình, không push lên git.

---

## Bắt đầu

```bash
pip install -r requirements.txt

python tests/test_metrics.py       # 0/7 pass — đây là điểm xuất phát của B
python -m src.data.fake_data       # dữ liệu giả, chạy được ngay
```

> **Windows — BẮT BUỘC đọc:** console mặc định dùng cp1252, mọi lệnh `print` tiếng Việt sẽ
> crash `UnicodeEncodeError`. Đây KHÔNG phải lỗi code. Set UTF-8 một lần cho cả phiên:
> ```powershell
> $env:PYTHONUTF8 = 1          # PowerShell
> ```
> ```bash
> export PYTHONUTF8=1          # Git Bash / macOS / Linux
> ```
> rồi mới chạy các lệnh python. (Hoặc thêm `PYTHONUTF8=1` trước từng lệnh.)

**Vòng lặp làm việc:** đọc docstring → viết code thay chỗ `raise NotImplementedError` → chạy test → đỏ thì sửa → xanh là xong.

Test so kết quả của bạn với `sklearn`. Xanh hết = công thức bạn viết đúng. Đây là cách bạn tự kiểm tra mà không cần hỏi ai.

---

## Ai làm file nào

| File | Chủ | Số hàm phải viết | Độ khó |
|---|---|---|---|
| `src/data/loader.py` | **A** | 5 | Trung bình — bẩn, nhiều bẫy thực tế |
| `src/similarity/metrics.py` | **B** | 5 | Khó — phần toán nặng nhất |
| `src/recommend/knn.py` | **C** | 4 | Khó — phần lõi của project |
| `src/evaluate/metrics.py` | **D** | 5 | Trung bình — nhiều tư duy thiết kế |
| `src/analysis/segmentation.py` | *(tùy chọn)* | 6 | Trung bình — K-Means |
| `src/data/fake_data.py` | **Lead** | 0 — đã viết sẵn | — |
| `tests/test_metrics.py` | **B** | 0 — đã viết sẵn | — |
| `run_experiments.py` | **Lead** | 0 — đã viết sẵn | — |

`fake_data.py`, test, và `run_experiments.py` cho sẵn vì chúng là **giàn giáo**, không phải bài học. Chúng tồn tại để 4 người còn lại làm được việc.

---

## Thứ tự nên làm

**Ngày 1–2:**
- **D** làm trước: `RandomRecommender` (dễ nhất, làm quen interface) rồi `PopularityRecommender`
- **B** làm `normalize()` trước (dễ), rồi `cosine_similarity()`, rồi `euclidean_distance()` (khó nhất)
- **A** tải dataset, khảo sát, chưa cần code
- **C** đọc kỹ docstring, hiểu công thức trước khi gõ

**Ngày 3–5:**
- **B** xong hết → chạy test xanh → báo C
- **C** làm `fit()` rồi `_diem_item_based()` rồi `recommend()`
- **D** làm `train_test_split_temporal()` rồi `danh_gia()` → test bằng 2 baseline của chính mình
- **A** làm `load_*` → `loc_k_core` → `build_matrix`

**Ngày 6–7:** `python run_experiments.py --fake` phải chạy được từ đầu đến cuối.

**B, C, D không chờ A.** Dùng `fake_data.py`. Đó là lý do file này tồn tại.

---

## Bốn quyết định đã chốt — đọc trước khi code

**1. Chia train/test theo THỜI GIAN, không ngẫu nhiên.**
Ngẫu nhiên = dùng tương lai đoán quá khứ → kết quả đẹp giả tạo → giám khảo hỏi một câu là lộ.

**2. Luôn so với baseline "gợi ý đồ phổ biến nhất".**
Rất nhiều recommender phức tạp thua nó. KNN không hơn baseline → hệ thống chưa có giá trị. Phát hiện điều đó rồi giải thích vì sao = một kết quả nghiên cứu tốt.

**3. C chỉ được gọi `get_similarity()`, không gọi thẳng 3 công thức.**
Euclid/Manhattan: **nhỏ = giống**. Cosine: **lớn = giống**. Dùng lẫn = code chạy bình thường, không báo lỗi, chỉ ra kết quả tệ. Debug loại này mất cả tuần.

**4. Tự viết bằng Numpy, sklearn chỉ để kiểm chứng.**

---

## Cách biết mình làm đúng

```bash
python tests/test_metrics.py       # B: phải 7/7 pass
python run_experiments.py --fake   # cả team: phải chạy hết, KNN phải THẮNG baseline
```

`fake_data.py` sinh dữ liệu **có cấu trúc nhóm gu rõ ràng**, nên KNN **bắt buộc** phải thắng Popularity (khoảng +200% đến +400% Precision@10).

**Nếu chạy `--fake` mà KNN không thắng baseline → code có bug.** Đừng đụng vào dữ liệu thật vội. Trên dữ liệu thật con số sẽ thấp hơn nhiều và khoảng cách hẹp hơn — bình thường — nhưng lúc đó bạn không biết là do dữ liệu khó hay do code sai.

---

## Optuna + temporal CV trên dữ liệu thật

`run_optuna_cv.py` dùng 5 block thời gian toàn cục và giữ mọi tương tác có cùng
timestamp trong một block để không cắt đôi cùng giỏ hàng:

- Fold 1: B1 → B2
- Fold 2: B1+B2 → B3
- Fold 3: B1+B2+B3 → B4
- B5: test khóa, chỉ mở sau khi Optuna đã chốt tham số

Với Euclidean/Manhattan, Optuna còn chọn giữa hai cách đổi khoảng cách thành độ
giống là `inverse_plus_one` và `exp_neg`. Cosine vốn đã là độ tương đồng nên
không tạo thêm một tham số transform dư thừa. Transform `negative` không được
đưa vào search vì KNN hiện chỉ dùng trọng số không âm.

```powershell
$env:PYTHONUTF8 = 1
.\.venv\Scripts\python.exe tests\test_optuna_temporal_cv.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe run_optuna_cv.py `
  --data data/processed `
  --output reports/optuna_real `
  --n-trials 30 `
  --seed 42 `
  --recommend-k 10
```

Kết quả được lưu trong `reports/optuna_real/`:

- `cv_trials.csv`, `cv_fold_results.csv`: toàn bộ trial và từng fold
- `best_params.json`: cấu hình được chọn trước khi mở test
- `locked_test_marker.json`: dấu vết ngăn mở lại test sau khi đã finalize
- `test_results.csv`, `test_knn_segments.csv`: kết quả test khóa
- `statistical_comparison.json`: paired t-test KNN với Popularity
- `report.md`: báo cáo tóm tắt có split, CV, test và giới hạn diễn giải

Study dùng SQLite để có thể tiếp tục nếu tuning bị gián đoạn. `--resume` bị chặn
sau khi `test_results.csv` đã tồn tại, tránh tiếp tục tune sau khi nhìn test.
Khi chạy một thí nghiệm mới, dùng một thư mục `--output` mới.

### So sánh retrospective với legacy grid

Sau khi Optuna đã finalize, có thể chạy đúng 20 lượt cấu hình cũ từ
`bang_cau_hinh(False)` trên cùng ba temporal fold:

```powershell
.\.venv\Scripts\python.exe run_legacy_grid_cv.py `
  --data data/processed `
  --optuna-dir reports/optuna_real `
  --output reports/grid_vs_optuna_real `
  --recommend-k 10
```

So sánh ngân sách bằng nhau dùng 20 lượt × 3 fold = 60 lần fit cho mỗi phương
pháp. Vì B5 đã được mở ở lần Optuna trước, kết quả này phải được gọi là
**retrospective benchmark**, không phải một holdout mới chưa từng quan sát.

---

## Streamlit demo

Dashboard đọc trực tiếp các artifact đã commit và không tự chạy lại Optuna:

```powershell
$env:PYTHONUTF8 = 1
.\.venv\Scripts\python.exe -m pip install --force-reinstall "streamlit==1.60.0" "starlette==1.3.1"
```

Khởi động dashboard:

```powershell
$env:PYTHONUTF8 = 1
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Các màn hình chính:

- **Tổng quan**: dữ liệu, 30 trials, best parameters và quy trình B1-B5.
- **Optuna 30**: filter trial, best-so-far, leaderboard và tải CSV.
- **Đánh giá**: temporal blocks, kết quả test B5 và so sánh Grid Search/Optuna.
- **Lab trực tiếp**: tạo top-N bằng KNN trên B1-B4 và chạy K-Means trên dữ liệu giả.

Phần tạo gợi ý cần đủ bốn file trong `data/processed/`. Nếu thiếu, dashboard
vẫn mở được các trang report và hiển thị cảnh báo thay vì dừng toàn bộ ứng dụng.

---

## Khi bí

1. Đọc lại docstring — bẫy thường được nói trước ở đó
2. In shape ra: `print(X.shape, Y.shape)` — 80% bug là do shape sai
3. Thử trên ma trận 3×4 tự gõ tay, tính tay ra đáp án rồi so
4. Hỏi trong nhóm — và ghi câu hỏi + câu trả lời vào experiment log

**Đừng hỏi AI viết hộ.** Nếu bí quá thì hỏi AI *giải thích khái niệm*, rồi tự gõ lại bằng tay. Khác nhau ở chỗ: một cách thì tuần sau bạn trả lời được câu hỏi của giám khảo, cách kia thì không.

---

## Nộp gì cuối kỳ

- [ ] Repo này, đã điền hết TODO, chạy được từ README
- [ ] `notebooks/01_eda.ipynb` — A
- [ ] `notebooks/02_similarity_analysis.ipynb` — B
- [ ] `notebooks/05_demo.ipynb` — D (kịch bản: 1 người dùng → lịch sử → 10 gợi ý → giải thích)
- [ ] Google Sheet experiment log
- [ ] `reports/MAU_BAO_CAO.md` đã điền đầy đủ
- [ ] Slide: bài toán → dữ liệu → các hướng đã thử → hướng chọn và vì sao → kết quả → nhận xét → bài học
