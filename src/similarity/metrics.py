"""
Đo độ giống nhau giữa các vector dựa trên Numpy.
Cung cấp các hàm chuẩn hóa và đo khoảng cách/độ tương đồng.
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
# CHUẨN HÓA DỮ LIỆU
# =============================================================================

def normalize(X, method="none"):
    """
    Chuẩn hóa ma trận dữ liệu X theo phương pháp chỉ định.

    Tham số:
    - X: ndarray (n, d)
    - method: "none" | "minmax" | "zscore" | "mean_center" | "l2"

    Trả về: ndarray (n, d) đã được chuẩn hóa.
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
# CÁC CÔNG THỨC ĐO KHOẢNG CÁCH VÀ ĐỘ TƯƠNG ĐỒNG
# =============================================================================

def euclidean_distance(X, Y):
    """
    Tính khoảng cách Euclid giữa hai tập vector.

    Tham số:
    - X: ndarray (n, d)
    - Y: ndarray (m, d)

    Trả về:
    - ndarray (n, m), ô [i][j] chứa khoảng cách Euclid giữa X[i] và Y[j].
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
    Tính khoảng cách Manhattan giữa hai tập vector.

    Tham số:
    - X: ndarray (n, d)
    - Y: ndarray (m, d)

    Trả về:
    - ndarray (n, m), ô [i][j] chứa khoảng cách Manhattan giữa X[i] và Y[j].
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
    Tính độ tương đồng Cosine giữa hai tập vector.

    Tham số:
    - X: ndarray (n, d)
    - Y: ndarray (m, d)

    Trả về:
    - ndarray (n, m), ô [i][j] chứa độ tương đồng Cosine giữa X[i] và Y[j].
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
# HÀM LẤY ĐỘ TƯƠNG ĐỒNG TỔNG HỢP
# =============================================================================

def get_similarity(X, Y=None, metric="cosine", transform="inverse_plus_one"):
    """
    Tính độ tương đồng/khoảng cách giữa hai tập vector và chuyển đổi để luôn trả về độ tương đồng (giá trị lớn = giống nhau).

    Tham số:
    - X, Y: matrix hoặc sparse matrix
    - metric: "euclidean" | "manhattan" | "cosine"
    - transform: "inverse_plus_one" | "exp_neg" | "negative"

    Trả về: ndarray (n, m)
    """
    if metric not in AVAILABLE_METRICS:
        raise ValueError(
            f"Unknown similarity metric {metric!r}. "
            f"Available metrics: {', '.join(AVAILABLE_METRICS)}."
        )

    if transform not in AVAILABLE_TRANSFORMS:
        raise ValueError(
            f"Unknown transform {transform!r}. "
            f"Available transforms: {', '.join(AVAILABLE_TRANSFORMS)}."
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

    if transform == "inverse_plus_one":
        return 1.0 / (1.0 + distances)
    if transform == "exp_neg":
        return np.exp(-distances)
    if transform == "negative":
        return -distances
    raise ValueError(f"Unsupported transform: {transform}")


AVAILABLE_METRICS = ["euclidean", "manhattan", "cosine"]
AVAILABLE_NORMALIZERS = ["none", "minmax", "zscore", "mean_center", "l2"]
AVAILABLE_TRANSFORMS = ["inverse_plus_one", "exp_neg", "negative"]
