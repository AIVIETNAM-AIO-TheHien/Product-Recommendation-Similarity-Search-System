"""
Đo độ giống nhau giữa các vector.   ==> BÀI CỦA THÀNH VIÊN B <==

Bám sát Module 02: Linear Algebra + Numpy vectorization/broadcasting.

QUY TẮC:
  - Tự viết công thức. KHÔNG import sklearn ở file này.
  - Viết xong chạy: python tests/test_metrics.py
    Test sẽ so kết quả của bạn với sklearn. Pass hết = bạn viết đúng.
  - KHÔNG dùng vòng lặp for lồng nhau. Phải vectorize.
    (Nếu code bạn có `for i in range(n): for j in range(m):` -> làm lại)

CÁCH LÀM: đọc docstring -> viết code thay chỗ `raise NotImplementedError` -> chạy test.
Test đỏ thì đọc thông báo lỗi, sửa, chạy lại. Test xanh hết là xong.
"""

import numpy as np
import scipy.sparse as sp


def _as_float_matrix(X, name):
    """Chuyển đầu vào dense thành ma trận float64 mà không dùng chung bộ nhớ."""
    if sp.issparse(X):
        raise TypeError(
            f"{name} must be a dense 2D array; use get_similarity() for sparse input."
        )

    try:
        matrix = np.array(X, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain numeric values.") from exc

    if matrix.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D matrix; received an array with {matrix.ndim} dimensions."
        )
    return matrix


def _validate_pair(X, Y):
    """Chuẩn hóa và kiểm tra hai ma trận dùng trong các phép đo theo cặp."""
    X_matrix = _as_float_matrix(X, "X")
    Y_matrix = _as_float_matrix(Y, "Y")
    if X_matrix.shape[1] != Y_matrix.shape[1]:
        raise ValueError(
            "X and Y must have the same number of features; "
            f"received {X_matrix.shape[1]} and {Y_matrix.shape[1]}."
        )
    return X_matrix, Y_matrix


# =============================================================================
# BÀI 1 — CHUẨN HÓA DỮ LIỆU
# =============================================================================
# Vì sao cần: KNN dựa trên khoảng cách. Cột "giá" (0 - 10.000.000) sẽ nuốt chửng
# cột "điểm đánh giá" (1 - 5) nếu không đưa chúng về cùng thang đo.
# Thí nghiệm "có scaling vs không scaling" là kết luận chính trong báo cáo của bạn.

def normalize(X, method="none"):
    """
    X      : ndarray (n, d)
    method : "none" | "minmax" | "zscore" | "mean_center" | "l2"
    Trả về : ndarray (n, d)

    GỢI Ý TỪNG CÁCH:

    "minmax"  -> (X - min_cột) / (max_cột - min_cột), kết quả trong [0, 1]
                 BẪY: cột nào có max == min thì chia cho 0 -> phải xử lý.
                 Dùng X.min(axis=0, keepdims=True) để giữ shape (1, d) cho broadcasting.

    "zscore"  -> (X - trung_bình_cột) / độ_lệch_chuẩn_cột
                 BẪY: cột có std == 0 -> chia 0.

    "mean_center" -> trừ đi điểm TRUNG BÌNH CỦA TỪNG NGƯỜI (axis=1, không phải axis=0).
                 Mục đích: khử thói quen chấm điểm. Người hào phóng chấm toàn 4-5,
                 người khắt khe chấm toàn 2-3. Trừ đi trung bình của họ -> so sánh công bằng.
                 BẪY LỚN NHẤT: ô = 0 nghĩa là "CHƯA đánh giá", KHÔNG phải "ghét".
                 -> chỉ tính trung bình trên ô khác 0, và ô trống phải GIỮ NGUYÊN 0.
                 Gợi ý: mask = X != 0, rồi np.where(mask, X - mu, 0.0)

    "l2"      -> chia mỗi HÀNG cho độ dài của nó -> mọi vector có độ dài 1.
                 Dùng np.linalg.norm(X, axis=1, keepdims=True)
    """
    X = _as_float_matrix(X, "X")

    if method not in AVAILABLE_NORMALIZERS:
        raise ValueError(
            f"Unknown normalization method {method!r}. "
            f"Available methods: {', '.join(AVAILABLE_NORMALIZERS)}."
        )

    if method == "none" or X.size == 0:
        return X

    if method == "minmax":
        minimum = X.min(axis=0, keepdims=True)       # (1, d)
        scale = X.max(axis=0, keepdims=True) - minimum
        safe_scale = np.where(scale == 0.0, 1.0, scale)
        return (X - minimum) / safe_scale

    if method == "zscore":
        mean = X.mean(axis=0, keepdims=True)         # (1, d)
        std = X.std(axis=0, keepdims=True)           # (1, d)
        safe_std = np.where(std == 0.0, 1.0, std)
        return (X - mean) / safe_std

    if method == "mean_center":
        observed = X != 0.0                          # (n, d)
        counts = observed.sum(axis=1, keepdims=True) # (n, 1)
        row_sums = np.where(observed, X, 0.0).sum(axis=1, keepdims=True)
        means = np.divide(
            row_sums,
            counts,
            out=np.zeros_like(row_sums),
            where=counts != 0,
        )
        return np.where(observed, X - means, 0.0)

    # method == "l2"
    norms = np.linalg.norm(X, axis=1, keepdims=True)  # (n, 1)
    return np.divide(X, norms, out=np.zeros_like(X), where=norms != 0.0)


# =============================================================================
# BÀI 2 — BA CÔNG THỨC ĐO
# =============================================================================

def euclidean_distance(X, Y):
    """
    Khoảng cách Euclid — "đường chim bay".
        d(x, y) = sqrt( Σ_i (x_i - y_i)² )

    X : (n, d),  Y : (m, d)   ->   trả về (n, m), ô [i][j] = d(X[i], Y[j])
    ==> SỐ CÀNG NHỎ = CÀNG GIỐNG <==

    ĐÂY LÀ BÀI KHÓ NHẤT VÀ ĐÁNG GIÁ NHẤT CỦA BẠN.

    Cách ngây thơ (ĐỪNG LÀM):
        for i in range(n):
            for j in range(m):
                out[i,j] = np.sqrt(np.sum((X[i] - Y[j])**2))
        -> với 6.000 x 6.000 sẽ chạy vài phút. Không chấp nhận được.

    Cách đúng — khai triển đẳng thức đại số tuyến tính:
        ||x - y||²  =  (x - y)·(x - y)
                    =  x·x - 2·x·y + y·y
                    =  ||x||² + ||y||² - 2·x·y

    Nghĩa là:
        - ||x||² cho mọi x  ->  np.sum(X**2, axis=1)          shape (n,)
        - ||y||² cho mọi y  ->  np.sum(Y**2, axis=1)          shape (m,)
        - x·y cho mọi cặp   ->  X @ Y.T                       shape (n, m)  <- MỘT phép nhân ma trận!
        - cộng lại bằng broadcasting: reshape (n,) -> (n,1) và (m,) -> (1,m)
          rồi (n,1) + (1,m) tự bung thành (n,m)

    BẪY: sai số dấu phẩy động có thể làm d² ra -1e-15 (số âm cực nhỏ),
         np.sqrt(số âm) -> NaN. Phải chặn: np.maximum(d2, 0) trước khi sqrt.

    Viết xong, ĐO THỜI GIAN cả 2 cách rồi ghi vào báo cáo — con số này rất ấn tượng.
    """
    X, Y = _validate_pair(X, Y)

    x_squared_norms = np.sum(X * X, axis=1, keepdims=True)  # (n, 1)
    y_squared_norms = np.sum(Y * Y, axis=1, keepdims=True).T  # (1, m)
    pairwise_squared = x_squared_norms + y_squared_norms - 2.0 * (X @ Y.T)

    # Sai số làm tròn có thể tạo ra các giá trị âm rất nhỏ như -1e-15.
    np.maximum(pairwise_squared, 0.0, out=pairwise_squared)
    return np.sqrt(pairwise_squared)


def manhattan_distance(X, Y):
    """
    Khoảng cách Manhattan — "đi theo ô bàn cờ".
        d(x, y) = Σ_i |x_i - y_i|

    ==> SỐ CÀNG NHỎ = CÀNG GIỐNG <==

    GỢI Ý: không có mẹo nhân ma trận như Euclid (vì trị tuyệt đối không khai triển được).
    Phải dùng broadcasting 3 chiều:
        X[:, None, :]  -> (n, 1, d)
        Y[None, :, :]  -> (1, m, d)
        hiệu           -> (n, m, d)   rồi np.abs(...).sum(axis=2) -> (n, m)

    BẪY RAM: mảng (n, m, d) với 6000 x 6000 x 3700 = 133 tỷ ô = ~1 TB. Nổ máy.
    -> phải CHIA LÔ: xử lý mỗi lần vài trăm hàng của X.
       Gợi ý: chunk = max(1, int(5e7 // (m * d)))  rồi for s in range(0, n, chunk)

    Đây là bài học đáng viết vào báo cáo: cùng một công thức toán, nhưng
    Euclid vectorize được nhờ đại số, Manhattan thì không -> chậm hơn hẳn.
    """
    X, Y = _validate_pair(X, Y)
    n_rows, n_features = X.shape
    m_rows = Y.shape[0]
    distances = np.empty((n_rows, m_rows), dtype=np.float64)

    if n_rows == 0 or m_rows == 0:
        return distances
    if n_features == 0:
        distances.fill(0.0)
        return distances

    # Giới hạn tensor tạm X_chunk[:, None, :] - Y[None, :, :] ở khoảng 64 MB.
    max_temporary_elements = 8_000_000
    chunk_size = max(1, max_temporary_elements // (m_rows * n_features))

    for start in range(0, n_rows, chunk_size):
        stop = min(start + chunk_size, n_rows)
        differences = X[start:stop, None, :] - Y[None, :, :]
        np.abs(differences, out=differences)
        distances[start:stop] = differences.sum(axis=2)

    return distances


def cosine_similarity(X, Y):
    """
    Độ tương đồng Cosine — góc giữa hai vector.
        cos(x, y) = (x · y) / (||x|| · ||y||)

    ==> SỐ CÀNG LỚN = CÀNG GIỐNG (ngược chiều 2 hàm trên!) <==   Giá trị trong [-1, 1]

    GỢI Ý: chuẩn hóa mỗi hàng về độ dài 1 trước, rồi Xn @ Yn.T là xong.
    BẪY: người dùng chưa đánh giá gì -> vector toàn 0 -> ||x|| = 0 -> chia 0 -> NaN.
         Phải xử lý (gán norm = 1 cho các vector 0).

    ĐIỀU ĐÁNG VIẾT VÀO BÁO CÁO:
      Cosine BỎ QUA ĐỘ LỚN, chỉ quan tâm HƯỚNG.
      Người A chấm [5,4,5], người B chấm [2,1,2]:
        - Cosine  -> "rất giống" (cùng gu, chỉ khác thói quen chấm điểm)
        - Euclid  -> "rất khác"
      Với recommendation thì cosine thường hợp lý hơn vì lý do này.
      NHƯNG: đừng tin lời tôi. Chạy thí nghiệm, xem số liệu nói gì, rồi mới kết luận.
    """
    X, Y = _validate_pair(X, Y)

    x_norms = np.linalg.norm(X, axis=1, keepdims=True)  # (n, 1)
    y_norms = np.linalg.norm(Y, axis=1, keepdims=True)  # (m, 1)
    X_normalized = np.divide(
        X, x_norms, out=np.zeros_like(X), where=x_norms != 0.0
    )
    Y_normalized = np.divide(
        Y, y_norms, out=np.zeros_like(Y), where=y_norms != 0.0
    )
    similarities = X_normalized @ Y_normalized.T       # (n, m)

    # Chỉ sửa các sai số số học cực nhỏ vượt khỏi miền cosine [-1, 1].
    if np.any((similarities < -1.0) | (similarities > 1.0)):
        similarities = np.clip(similarities, -1.0, 1.0)
    return similarities


# =============================================================================
# BÀI 3 — HÀM DUY NHẤT MÀ C ĐƯỢC GỌI
# =============================================================================

def get_similarity(X, Y=None, metric="cosine"):
    """
    ==> C CHỈ ĐƯỢC GỌI HÀM NÀY. <==

    VÌ SAO CẦN HÀM NÀY (đọc kỹ, đây là bẫy giết chết đồ án):
      Euclid/Manhattan là KHOẢNG CÁCH  -> nhỏ = giống
      Cosine là ĐỘ TƯƠNG ĐỒNG          -> lớn = giống
      Dùng lẫn lộn = code CHẠY BÌNH THƯỜNG, KHÔNG BÁO LỖI, chỉ ra kết quả tệ.
      Debug loại này mất cả tuần.

    -> Hàm này đổi chiều để LUÔN LUÔN: số càng LỚN = càng GIỐNG.

    GỢI Ý:
      - Y is None  -> Y = X
      - X là sparse -> đổi sang dense (sp.issparse(X) rồi X.toarray())
      - cosine     -> trả thẳng, đã đúng chiều
      - euclidean/manhattan -> đổi chiều bằng  1 / (1 + d)
        Vì sao công thức này: d = 0 -> ra 1.0 (giống hệt). d -> ∞ -> ra ~0.
        Luôn dương, không bao giờ chia 0. Đơn điệu giảm theo d.
        (Có cách khác: -d, hoặc exp(-d). Thử xem cách nào cho kết quả tốt hơn
         -> đây là một thí nghiệm nhỏ đáng ghi vào log.)
    """
    if metric not in AVAILABLE_METRICS:
        raise ValueError(
            f"Unknown similarity metric {metric!r}. "
            f"Available metrics: {', '.join(AVAILABLE_METRICS)}."
        )

    X_dense = X.toarray() if sp.issparse(X) else X
    if Y is None:
        Y_dense = X_dense
    else:
        Y_dense = Y.toarray() if sp.issparse(Y) else Y

    if metric == "cosine":
        return cosine_similarity(X_dense, Y_dense)
    if metric == "euclidean":
        distances = euclidean_distance(X_dense, Y_dense)
    else:  # metric == "manhattan"
        distances = manhattan_distance(X_dense, Y_dense)
    return 1.0 / (1.0 + distances)


AVAILABLE_METRICS = ["euclidean", "manhattan", "cosine"]
AVAILABLE_NORMALIZERS = ["none", "minmax", "zscore", "mean_center", "l2"]
