# HƯỚNG DẪN & PIPELINE — Product Recommendation System
**AIO Conquer 2026 · Module 02 · Dataset: Online Retail (đã chốt)**

> File này do **Tech Lead** giữ. Mỗi thành viên đọc phần của mình + phần "Luật chung".
> Ranh giới file = ranh giới trách nhiệm. Muốn đổi interface → phải qua Lead duyệt.

---

## 📖 Giải thích thuật ngữ — ĐỌC CÁI NÀY TRƯỚC (tiếng Việt dễ hiểu)

> Cả file dùng nhiều từ tiếng Anh chuyên ngành. Tất cả đều được giải thích ở đây kèm ví dụ
> đời thường. Gặp từ lạ ở các phần dưới thì quay lên tra bảng này.

### Về bài toán & dữ liệu

| Thuật ngữ | Nghĩa dễ hiểu |
|---|---|
| **Recommendation / Recommender** | Hệ thống gợi ý. Giống mục "Có thể bạn cũng thích" trên Shopee/Netflix. |
| **Pipeline** | Dây chuyền xử lý. Dữ liệu chạy qua từng công đoạn như trên băng chuyền nhà máy: thô → dọn → tính toán → ra kết quả. |
| **Interface** | Điểm nối / "ổ cắm" giữa 2 người. Miễn phích cắm khớp ổ cắm thì bên trong ai làm gì cũng được. Ở đây là: cùng tên hàm, cùng kiểu dữ liệu vào/ra. |
| **Implicit feedback** (phản hồi ngầm) | Dữ liệu không có điểm sao. Ta chỉ biết "đã mua" chứ không biết "thích mấy điểm". Ngầm hiểu: đã bỏ tiền mua = thích. (Online Retail là loại này.) |
| **Explicit feedback** (phản hồi tường minh) | Có điểm sao rõ ràng (1–5 sao). MovieLens là loại này. |
| **Ma trận thưa** (sparse matrix) | Bảng khổng lồ người × sản phẩm mà **gần hết là ô trống** (đa số người chỉ mua vài món trong hàng ngàn món). Thay vì lưu cả triệu số 0 tốn RAM, ta chỉ lưu ô có dữ liệu. |
| **Mật độ** (density) | % ô có dữ liệu trong bảng đó. ~1% nghĩa là 99% ô trống — rất thưa. |
| **Long-tail** ("đuôi dài") | Vài món siêu bán chạy, còn lại rất nhiều món bán lai rai. Vẽ biểu đồ ra thì giống cái đuôi dài thượt. |
| **EDA** (Exploratory Data Analysis) | Khảo sát dữ liệu: vẽ biểu đồ, đếm, xem thử để hiểu dữ liệu trước khi làm. Như "đi một vòng xem hàng" trước khi mua. |
| **k-core** | Luật lọc: bỏ người mua < 5 món và món có < 5 người mua. Vì quá ít dữ liệu thì không đoán được gu. |

### Về cách đo độ giống nhau (phần của B)

| Thuật ngữ | Nghĩa dễ hiểu |
|---|---|
| **Vector** | Một dãy số mô tả một người/món. Ví dụ một người = [điểm chấm cho món 1, món 2, món 3...]. |
| **Similarity / độ giống** | Hai người/món giống nhau bao nhiêu. |
| **Cosine** | Cách đo giống nhau theo **hướng gu**, bỏ qua "chấm cao hay thấp". Người chấm [5,4,5] và người chấm [2,1,2] → cosine nói "rất giống" (cùng gu, chỉ khác thói quen chấm). |
| **Euclidean** | Khoảng cách "đường chim bay" giữa 2 điểm. **Số nhỏ = giống.** |
| **Manhattan** | Khoảng cách đi "theo ô bàn cờ" (chỉ đi ngang/dọc). Cũng **nhỏ = giống.** |
| **Normalize / chuẩn hóa / scaling** | Đưa các cột về cùng thang đo. Nếu cột "giá" (0–10 triệu) và cột "điểm" (1–5) để nguyên, thì cột giá sẽ "át" cột điểm. Chuẩn hóa để công bằng. |
| **Vectorize** | Viết code tính cả bảng **một phát** bằng phép nhân ma trận, thay vì lặp từng ô rất chậm. Nhanh gấp hàng trăm lần. |
| **Broadcasting** | Mẹo của Numpy: tự "bung" mảng nhỏ ra khớp mảng lớn để cộng/trừ, khỏi lặp tay. |
| **NaN** (Not a Number) | "Không phải số" — thường sinh ra do chia cho 0. Một NaN lọt vào là làm hỏng cả kết quả → phải chặn. |

### Về thuật toán gợi ý (phần của C)

| Thuật ngữ | Nghĩa dễ hiểu |
|---|---|
| **KNN** (k-Nearest Neighbors) | "k láng giềng gần nhất". Nhìn k người/món giống nhất rồi suy ra gợi ý. |
| **user_based** | "Người có gu giống bạn cũng thích..." — tìm người giống bạn, xem họ mua gì. |
| **item_based** | "Ai mua A cũng mua B" — tìm món giống món bạn từng thích. |
| **Cold-start** ("khởi động lạnh") | Người dùng mới, chưa mua gì → không biết gu → không gợi ý cá nhân hóa được. Bài toán kinh điển. |
| **Fallback** ("phương án dự phòng") | Khi không gợi ý cá nhân hóa được (cold-start) thì tạm dùng danh sách bán chạy chung. |
| **Shrinkage** | "Phạt" các cặp có quá ít dữ liệu chung. Hai người chỉ chung 1 món mà cùng thích → chưa chắc cùng gu, có thể là ngẫu nhiên → giảm bớt độ tin. |

### Về đánh giá & thống kê (phần của D)

| Thuật ngữ | Nghĩa dễ hiểu |
|---|---|
| **Baseline** | Mốc chuẩn để so sánh. Ở đây là "gợi ý top bán chạy cho mọi người". Mô hình xịn mà không hơn cái này thì vô dụng. |
| **Popularity bias** | Xu hướng chỉ gợi ý quanh vài món hot, bỏ quên phần còn lại của kho hàng. |
| **Train / Test** | Chia dữ liệu: phần **train** để máy học, phần **test** để chấm điểm (giấu đi, xem máy đoán trúng không). |
| **Temporal split** (chia theo thời gian) | Lấy **quá khứ** để học, **tương lai** để kiểm tra — giống đời thật. Ngược lại (chia ngẫu nhiên) là "dùng tương lai đoán quá khứ" → gian lận, kết quả đẹp giả. |
| **Precision@10** | Trong 10 món gợi ý, bao nhiêu % trúng? → gợi ý có "sạch" không. |
| **Recall@10** | Trong tất cả món người đó thích, ta bắt được bao nhiêu %? → có bỏ sót không. |
| **HitRate@10** | Bao nhiêu % người có **ít nhất 1** gợi ý trúng? → dễ hiểu nhất khi thuyết trình. |
| **Coverage** | Hệ thống gợi ý chạm được bao nhiêu % kho hàng? Thấp = chỉ quanh quẩn vài món hot. |
| **p-value** | Con số trả lời: "chênh lệch này là **THẬT** hay chỉ **may rủi**?" p < 0.05 → coi là thật. |
| **Paired t-test** | Phép kiểm định so **cùng một nhóm người** giữa 2 mô hình (so theo cặp), mạnh hơn so 2 nhóm khác nhau. |
| **Confidence interval** (khoảng tin cậy) | Khoảng dao động của con số. Thay vì nói "0.113" thì nói "0.113 ± 0.004" — báo cáo có cơ sở hơn. |
| **Cohen's d** | Trả lời "chênh lệch có **LỚN** không" (khác với p-value trả lời "có thật không"). Có thể thật nhưng nhỏ đến mức vô nghĩa. |

### Về phân nhóm (phần tùy chọn)

| Thuật ngữ | Nghĩa dễ hiểu |
|---|---|
| **K-Means** | Thuật toán tự chia khách hàng thành k nhóm "gu" giống nhau, không cần dán nhãn trước. |
| **Inertia** | Độ "chặt" của các nhóm — tổng khoảng cách từ mỗi điểm tới tâm nhóm. Nhỏ = nhóm gọn. |
| **Silhouette** | Điểm chấm chất lượng phân nhóm, từ -1 tới 1. Gần 1 = các nhóm tách bạch rõ. |
| **Elbow** ("khuỷu tay") | Cách chọn số nhóm: vẽ biểu đồ rồi tìm chỗ đường cong "gãy" như khuỷu tay. |

### Về file & kỹ thuật

| Thuật ngữ | Nghĩa dễ hiểu |
|---|---|
| **`.npz`** | File lưu ma trận thưa của Numpy/Scipy. |
| **`.pkl`** (pickle) | File lưu object Python (ở đây là các từ điển tra ID). |
| **`.gitignore`** | Danh sách file/thư mục **không** đưa lên git (như dữ liệu 23MB — mỗi người tự tải). |
| **UTF-8** | Bảng mã hỗ trợ tiếng Việt. Windows mặc định dùng mã khác nên phải bật UTF-8 thủ công. |
| **Sparse / dense** | Thưa / đặc. Sparse chỉ lưu ô khác 0 (tiết kiệm); dense lưu hết mọi ô (kể cả số 0). |

---

## Cấu trúc thư mục — ý nghĩa từng phần

Cấu trúc thư mục **phản chiếu đúng pipeline** của một hệ gợi ý: mỗi thư mục là một
*giai đoạn xử lý* hoặc một *loại tài sản*. Nhìn cây thư mục là hiểu luồng chạy.

```
recsys_baitap/
├── data/                  # DỮ LIỆU — tách khỏi code, KHÔNG push lên git
│   ├── raw/               #   dữ liệu THÔ tải về (Online Retail.xlsx). Bẩn, chưa động vào.
│   └── processed/         #   4 file SẠCH A xuất ra (đầu vào cho B/C/D). Rỗng tới khi A làm xong.
│
├── src/                   # MÃ NGUỒN — chia theo GIAI ĐOẠN pipeline, 1 thư mục ≈ 1 người
│   ├── data/              #   [A] nạp + dọn + dựng ma trận  (loader.py, fake_data.py)
│   ├── similarity/        #   [B] công cụ ĐO độ giống nhau  (metrics.py)
│   ├── recommend/         #   [C+D] SINH gợi ý: KNN + 2 baseline  (knn.py)
│   ├── evaluate/          #   [D] CHẤM điểm + thống kê  (metrics.py)
│   └── analysis/          #   [tùy chọn] K-Means phân nhóm user  (segmentation.py)
│
├── tests/                 # KIỂM CHỨNG — test tự động (test_metrics.py so B với sklearn)
├── notebooks/             # KỂ CHUYỆN — EDA + demo (.ipynb) để trình bày, không phải logic lõi
├── reports/               # ĐẦU RA — mẫu báo cáo + bảng kết quả run_experiments.py sinh ra
│
├── run_experiments.py     # NHẠC TRƯỞNG — ráp tất cả module, chạy toàn bộ thí nghiệm
├── requirements.txt       # thư viện cần cài
├── README.md              # giới thiệu + cách bắt đầu
└── HUONG_DAN.md           # file này — pipeline + hướng dẫn từng người
```

**Vì sao chia như vậy — 4 lý do:**

| Nguyên tắc | Ý nghĩa cụ thể trong project |
|---|---|
| **Tách dữ liệu khỏi code** | `data/` không lên git (`.gitignore`) — dữ liệu 23MB không làm nặng repo, mỗi người tự tải. Code nhẹ, sạch. |
| **Tách trách nhiệm** (`src/` chia nhỏ) | `similarity/` không biết gì về "gợi ý", chỉ biết đo 2 vector. Nhờ vậy test được từng phần độc lập, và 1 thư mục = 1 người, không giẫm chân nhau. |
| **Giao tiếp qua interface** | C **chỉ gọi** `get_similarity()` của `similarity/`, không thò tay vào chi tiết bên trong. B đổi cách cài đặt bên trong → C không ảnh hưởng. |
| **Thay thế được từng phần** | Cả 3 recommender trong `recommend/` cùng interface `.fit()/.recommend()` → `evaluate/` chạy với cả 3 mà không sửa gì. Muốn thêm thuật toán mới chỉ cần thêm 1 class cùng interface. |

**Phân biệt 3 cặp dễ nhầm:**
- `data/raw` (thô, chưa dọn) ↔ `data/processed` (sạch, dùng được). A là người biến raw → processed.
- `src/data` (code xử lý) ↔ `data/` (dữ liệu thật). Code trong `src`, dữ liệu trong `data`.
- `src/recommend/metrics`? — **không có.** `metrics.py` xuất hiện 2 lần: `similarity/metrics.py` (đo độ giống, của B) và `evaluate/metrics.py` (đo chất lượng, của D). Cùng tên nhưng khác vai — đừng nhầm.

---

## 0. Luật chung — đọc trước khi gõ dòng code đầu tiên

**Cấu hình đã chốt (Lead set sẵn, đừng đổi):**
- Dataset: **Online Retail** — dữ liệu **mua hàng (implicit)**, không có điểm sao → `NGUONG = None`.
- File thô: `data/raw/Online Retail.xlsx` (đã có sẵn, `.gitignore` loại — mỗi người tự tải về máy).

**Windows — BẮT BUỘC** (nếu không sẽ `UnicodeEncodeError`, không phải lỗi code):
```powershell
$env:PYTHONUTF8 = 1     # PowerShell — set 1 lần cho cả phiên
```
```bash
export PYTHONUTF8=1     # Git Bash / macOS / Linux
```

**Cài môi trường:**
```bash
pip install -r requirements.txt
```

**4 quyết định đã chốt (câu giám khảo sẽ hỏi):**
1. Chia train/test theo **THỜI GIAN**, không ngẫu nhiên.
2. Luôn so với **baseline Popularity**.
3. **C chỉ được gọi `get_similarity()`**, cấm gọi thẳng 3 công thức.
4. Tự viết bằng **Numpy**, sklearn chỉ để kiểm chứng.

---

## 1. Pipeline dữ liệu (luồng chảy qua các module)

```mermaid
flowchart TD
    RAW["data/raw/Online Retail.xlsx<br/>541k dòng, dữ liệu THÔ + BẨN"]

    subgraph GA["Thành viên A · src/data/loader.py"]
        A1["load_online_retail()<br/>đọc .xlsx + dọn rác"]
        A2["loc_k_core()<br/>lọc user + item &lt; 5, LẶP tới ổn định"]
        A3["build_matrix() + build_timestamp_matrix()<br/>ma trận thưa X, T + từ điển ID"]
        A4["prepare()<br/>xuất 4 file"]
        A1 --> A2 --> A3 --> A4
    end

    PROC["data/processed/<br/>user_item_matrix.npz · timestamps.npz<br/>mappings.pkl · items.csv"]

    subgraph GB["Thành viên B · src/similarity/metrics.py"]
        B1["normalize()"]
        B2["euclidean / manhattan / cosine"]
        B3["get_similarity()<br/>đổi hết về 'lớn = giống'"]
        B1 --> B2 --> B3
    end

    subgraph GC["Thành viên C · src/recommend/knn.py"]
        C1["fit()<br/>tính ma trận độ giống S"]
        C2["_diem_user_based / _diem_item_based"]
        C3["recommend()<br/>luôn trả đủ n"]
        C1 --> C2 --> C3
    end

    subgraph GD["Thành viên D · src/evaluate/metrics.py"]
        D0["Random + Popularity baseline"]
        D1["train_test_split_temporal()"]
        D2["danh_gia()<br/>Precision / Recall / HitRate / Coverage"]
        D3["so_sanh_hai_mo_hinh()<br/>paired t-test + Cohen's d"]
        D4["phan_tich_loi()<br/>cold-start theo số"]
    end

    RUN["run_experiments.py<br/>--fake  /  --data data/processed"]
    OUT["reports/<br/>ket_qua_thi_nghiem.csv + bang_ket_qua.md"]

    RAW --> A1
    A4 --> PROC
    PROC --> D1
    B3 --> C1
    C3 --> D2
    D0 --> D2
    D1 --> D2 --> D3
    D2 --> D4
    PROC --> RUN
    RUN --> OUT

    FAKE["src/data/fake_data.py<br/>(dữ liệu GIẢ, cùng format PROC)"]
    FAKE -. thay PROC ở tuần 1 .-> RUN
```

**Đọc sơ đồ:** A biến file thô → 4 file chuẩn (`PROC`). B làm công cụ đo, C dùng công cụ đó để gợi ý, D chấm điểm C so với baseline. `run_experiments.py` ráp tất cả. Đường nét đứt: `fake_data.py` **thay chỗ** `PROC` ở tuần 1 vì **cùng format** → B, C, D không phải chờ A.

---

## 2. Đồ thị phụ thuộc — ai chờ ai

```mermaid
flowchart LR
    subgraph T1["TUẦN 1 — chạy trên fake_data, KHÔNG chờ A"]
        direction TB
        Bw["B: normalize → cosine → euclidean → get_similarity"]
        Cw["C: đọc hiểu công thức, phác thuật toán"]
        Dw["D: 2 baseline + khung đánh giá"]
        Aw["A: tải + khảo sát Online Retail (EDA)"]
    end

    UNLOCK{{"B xong 7/7 test<br/>→ báo C"}}
    KNN["C: viết KNNRecommender"]
    PLUG["D: cắm KNN vào đánh giá"]
    CHECK{{"run_experiments.py --fake<br/>KNN THẮNG baseline?"}}

    Bw --> UNLOCK --> KNN --> PLUG --> CHECK
    Dw --> PLUG
    Cw -. sẵn sàng .-> KNN

    subgraph T2["TUẦN 2 — dữ liệu THẬT"]
        direction TB
        Aout["A xuất 4 file → data/processed/"]
        REAL["đổi --fake thành --data<br/>KHÔNG sửa code"]
        REPORT["phân tích + viết báo cáo"]
        Aout --> REAL --> REPORT
    end

    Aw --> Aout
    CHECK -->|"xanh = code đúng"| REAL
```

**Điểm nghẽn cần Lead canh:**
- **B chặn C.** Giục B làm `cosine` sớm để C bắt đầu được.
- **A chặn tuần 2.** A là nút thắt cổ chai — trễ là gãy cả team.
- **D không chờ ai** — test bằng 2 baseline của chính mình.

---

## 3. Timeline gợi ý

```mermaid
gantt
    dateFormat  YYYY-MM-DD
    axisFormat  %d/%m
    title Kế hoạch 2 tuần

    section A (Data)
    Tải + EDA Online Retail        :a1, 2026-07-18, 3d
    load + loc_k_core + build      :a2, after a1, 3d
    prepare() xuất 4 file          :a3, after a2, 2d

    section B (Similarity)
    normalize + cosine             :b1, 2026-07-18, 2d
    euclidean + manhattan          :b2, after b1, 2d
    get_similarity + test 7/7      :b3, after b2, 1d

    section C (KNN)
    Đọc hiểu công thức             :c1, 2026-07-18, 3d
    fit + _diem_* + recommend      :c2, after b3, 3d

    section D (Đánh giá)
    2 baseline + split + danh_gia  :d1, 2026-07-18, 3d
    thống kê + phân tích lỗi       :d2, after d1, 2d
    demo notebook                  :d3, after c2, 2d
```

---

## 4. Hướng dẫn chi tiết từng thành viên

### 🧭 Tech Lead

**Mục tiêu:** dọn đường, giữ interface, gỡ nghẽn. Không viết thuật toán.

| Việc | Ghi chú |
|---|---|
| Git repo + push GitHub | điều kiện để 4 người push song song |
| Google Sheet experiment log | cột khớp CSV: `nhom_tn, recommender, mode, metric, norm, k, precision@10, recall@10, hitrate@10, coverage, vs_baseline_pct, giay` |
| Bảo vệ interface | 4 file output của A · chữ ký `.fit()/.recommend()` · luật "C chỉ gọi get_similarity" |
| Nghiệm thu | tuần 1: `--fake` KNN thắng baseline; tuần 2: `--data` chạy hết |

**Đã có sẵn, không phải viết:** `fake_data.py`, `test_metrics.py`, `run_experiments.py`.

---

### 🅰️ Thành viên A — Data Engineer · `src/data/loader.py`

**Mục tiêu:** biến file thô bẩn → 4 file sạch. **Là nút thắt cổ chai — không được trễ.**

**Thứ tự làm:** `load_online_retail` → `loc_k_core` → `build_matrix` → `build_timestamp_matrix` → `prepare`.

| Hàm | Việc | Bẫy chính |
|---|---|---|
| `load_online_retail()` | đọc `.xlsx` + dọn | bỏ `CustomerID` thiếu (~25%!), `Quantity<0` (trả lại), `InvoiceNo` bắt đầu `C` (hủy), mã không phải SP (`POST/BANK/D/S`...), `UnitPrice<=0`. Gộp trùng, giữ lần mua **đầu** làm timestamp |
| `loc_k_core()` | lọc user & item < 5 | phải **LẶP** tới ổn định (bỏ user làm item tụt ngưỡng & ngược lại). In ra: trước/sau/bỏ bao nhiêu % |
| `build_matrix()` | ma trận thưa + từ điển ID | user_id nhảy cóc nhưng index phải liên tục `0..n-1` |
| `build_timestamp_matrix()` | ma trận thời gian cùng shape | dùng `maps` có sẵn, **không** tạo mới (phải khớp index) |
| `prepare()` | ghép tất cả → xuất 4 file | đúng tên: `user_item_matrix.npz`, `timestamps.npz`, `mappings.pkl`, `items.csv` |

**Quy ước quan trọng:** đã mua = `rating 1` (implicit). Câu để thử: mua 1 lần vs 20 lần có cùng rating không? → ghi vào log.

**Kiểm tra:** `PYTHONUTF8=1 python -m src.data.loader` → sinh ra 4 file trong `data/processed/`.

**Nộp:** 4 file + `notebooks/01_eda.ipynb` + 3 truy vấn SQL có insight + phần "Dữ liệu" trong báo cáo (mật độ, long-tail, % đã lọc).

**Xong khi:** `load_processed("data/processed")` trả về `(X, T, maps, items)` chạy được, và `run_experiments.py --data data/processed` chạy hết.

---

### 🅱️ Thành viên B — ML Engineer 1 (Similarity) · `src/similarity/metrics.py`

**Mục tiêu:** tự cài công thức toán bằng Numpy, khớp sklearn. **Chặn C — làm nhanh.**

**Quy tắc:** KHÔNG import sklearn ở file này. KHÔNG vòng for lồng nhau (phải vectorize).

| Hàm | Thứ tự | Bẫy chính |
|---|---|---|
| `normalize()` | **1 (dễ)** | `mean_center`: ô=0 là "CHƯA đánh giá" (không phải ghét) → chỉ tính TB trên ô khác 0, ô trống giữ nguyên 0 |
| `cosine_similarity()` | **2** | vector toàn 0 → chia 0 → NaN. Phải gán norm=1 cho vector 0 |
| `euclidean_distance()` | **3 (khó nhất)** | vectorize `‖x-y‖² = ‖x‖² + ‖y‖² - 2·x·y`. `np.maximum(d2, 0)` **trước** `sqrt` (tránh NaN do sai số âm) |
| `manhattan_distance()` | 4 | broadcasting 3 chiều → dễ nổ RAM → **chia lô** vài trăm hàng |
| `get_similarity()` | 5 | **hàm duy nhất C gọi.** Cosine trả thẳng; euclid/manhattan đổi chiều bằng `1/(1+d)` → luôn "lớn = giống" |

**Kiểm tra:** `PYTHONUTF8=1 python tests/test_metrics.py` → **7/7 pass** → **báo C ngay** (đây là tín hiệu mở khóa).

**Nộp:** test 7/7 + `notebooks/02_similarity_analysis.ipynb` + phần "Ba công thức đo" (kèm số đo tốc độ vectorize vs vòng for — con số này ấn tượng).

**Xong khi:** 7/7 xanh.

---

### 🅲️ Thành viên C — ML Engineer 2 (KNN) · `src/recommend/knn.py`

**Mục tiêu:** phần lõi của project. **Chờ B xong `get_similarity`, nhưng đọc/hiểu công thức được ngay.**

| Hàm | Việc | Điểm chết người |
|---|---|---|
| `fit()` | chuẩn hóa → `S = get_similarity(V, V)` (V=X user_based, V=X.T item_based) → `fill_diagonal(S, -inf)` → chuẩn bị `_fallback` | **quên `-inf` đường chéo** → mỗi người là láng giềng của chính mình → gợi ý toàn thứ đã xem |
| `recommend()` | cold-start (chưa lịch sử → fallback baseline); loại thứ đã xem (`-inf`); top-n bằng `argpartition`; **LUÔN trả đủ n** (thiếu thì bù bằng fallback) | trả thiếu n → Precision@10 tính SAI |
| `_diem_item_based()` | điểm(j) = Σ giống(j,i)·điểm_u(i) / Σ\|giống(j,i)\| | dùng `np.divide(..., where=mẫu>0)` → tránh NaN lan ra |
| `_diem_user_based()` | TB có trọng số của k người giống u nhất | `w = np.maximum(w, 0)` — bỏ người **ngược gu**, không "làm ngược lại họ" |

**Nhớ làm cả 2 mode** (`user_based` và `item_based`) để so sánh. Giả thuyết: item_based ổn định hơn — đo xem có đúng không.

**Kiểm tra:** `PYTHONUTF8=1 python run_experiments.py --fake` → **KNN phải THẮNG Popularity** (+200~400%). Không thắng = có bug.

**Nộp:** `KNNRecommender` chạy 2 mode + bảng quét k + phần "Logic gợi ý" (chọn k=?, % user cold-start).

**Xong khi:** `--fake` chạy, KNN thắng baseline.

---

### 🅳️ Thành viên D — Evaluation & Demo · `src/evaluate/metrics.py` + 2 baseline trong `knn.py`

**Mục tiêu:** "hệ thống có tốt không, hơn baseline không, có phải may rủi không". **KHÔNG chờ ai.**

**Phần 1 — 2 baseline trong `knn.py` (nộp tuần 1):**
- `RandomRecommender` — làm trước, làm quen interface.
- `PopularityRecommender` — **mốc chuẩn quan trọng nhất cả project.** Đếm số NGƯỜI (không phải số lượt); nhớ `np.asarray(...).ravel()` vì scipy trả `np.matrix`.

**Phần 2 — 5 hàm trong `evaluate/metrics.py`:**

| Hàm | Việc | Bẫy chính |
|---|---|---|
| `train_test_split_temporal()` | 80% cũ→train, 20% mới→test, **theo thời gian** | user có 1 tương tác → dồn hết vào train, test rỗng. KHÔNG dùng `train_test_split` sklearn |
| `lay_do_thich()` | `nguong=None` (Online Retail) → mọi tương tác = thích | quyết định này ảnh hưởng MỌI con số |
| `danh_gia()` | Precision/Recall/HitRate/Coverage | Precision chia cho **k** (không chia `len(goi_y)`). `tra_ve_tung_nguoi=True` → key `_precision_tung_nguoi` cho t-test |
| `khoang_tin_cay()` | KTC 95% cho trung bình | `stats.sem` + `stats.t.ppf` |
| `so_sanh_hai_mo_hinh()` | **paired** t-test (`ttest_rel`) + Cohen's d | cùng tập user → so theo cặp. p≥0.05 viết "CHƯA đủ bằng chứng", KHÔNG viết "như nhau" |
| `phan_tich_loi()` | chia user theo lượng dữ liệu (`pd.qcut`) → đo cold-start | dùng `qcut` (phân vị), không `cut` (long-tail dồn 1 nhóm) |

**Nộp:** khung đánh giá + kiểm định thống kê + `notebooks/05_demo.ipynb` (1 user → lịch sử → 10 gợi ý → giải thích "vì thích X nên gợi ý Y").

**Xong khi:** tuần 1 khung chạy với Random+Popularity; tuần 2 cắm KNN của C vào không sửa gì.

---

### ⭐ Tùy chọn — K-Means · `src/analysis/segmentation.py`

Làm nếu còn thời gian. Phân nhóm "gu" người dùng, tự viết K-Means bằng Numpy (dùng lại đẳng thức Euclid của B). Nối với kết luận scaling của B: **bắt buộc chuẩn hóa** vì cột "số lượt" (0–2000) sẽ nuốt cột "điểm TB" (1–5).

---

## 5. Lệnh hay dùng

```bash
# (Windows: set $env:PYTHONUTF8 = 1 trước)

python tests/test_metrics.py              # B: mục tiêu 7/7
python -m src.data.fake_data              # sinh dữ liệu giả
python run_experiments.py --fake          # TUẦN 1: kiểm tra code, KNN phải thắng baseline
python -m src.data.loader                 # A: dọn Online Retail → 4 file
python run_experiments.py --data data/processed          # TUẦN 2: dữ liệu thật
python run_experiments.py --data data/processed --quick  # chạy nhanh, ít cấu hình
```

## 6. Nộp gì cuối kỳ

- [ ] Repo điền hết TODO, chạy được từ README
- [ ] `notebooks/01_eda.ipynb` (A) · `02_similarity_analysis.ipynb` (B) · `05_demo.ipynb` (D)
- [ ] Google Sheet experiment log
- [ ] `reports/MAU_BAO_CAO.md` điền đầy đủ
- [ ] Slide: bài toán → dữ liệu → các hướng đã thử → hướng chọn & vì sao → kết quả → nhận xét → bài học
