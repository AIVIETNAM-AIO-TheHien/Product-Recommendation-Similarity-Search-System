"""
Kiểm chứng công thức tự viết của B có ĐÚNG không, bằng cách so với sklearn.

Đây là bước BẮT BUỘC. Tự viết mà sai thì toàn bộ project sai theo,
và sai kiểu này không báo lỗi — chỉ ra kết quả tồi mà không ai hiểu vì sao.

Chạy:  python -m pytest tests/ -v
Hoặc:  python tests/test_metrics.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.metrics.pairwise import (
    euclidean_distances as sk_euclid,
    manhattan_distances as sk_manhattan,
    cosine_similarity as sk_cosine,
)
from src.similarity.metrics import (
    euclidean_distance, manhattan_distance, cosine_similarity,
    get_similarity, normalize,
)

rng = np.random.default_rng(42)
X = rng.random((40, 15))
Y = rng.random((25, 15))


def test_euclidean():
    np.testing.assert_allclose(euclidean_distance(X, Y), sk_euclid(X, Y), atol=1e-8)


def test_manhattan():
    np.testing.assert_allclose(manhattan_distance(X, Y), sk_manhattan(X, Y), atol=1e-8)


def test_cosine():
    np.testing.assert_allclose(cosine_similarity(X, Y), sk_cosine(X, Y), atol=1e-8)


def test_vector_zero_khong_lam_sap():
    """Người dùng chưa đánh giá gì -> vector toàn 0 -> chia cho 0. Phải không sập."""
    Z = np.vstack([X, np.zeros((1, 15))])
    out = cosine_similarity(Z, Z)
    assert np.isfinite(out).all(), "Cosine ra NaN/inf khi gặp vector 0"


def test_get_similarity_luon_cang_lon_cang_giong():
    """Kiểm tra CHIỀU: vector giống hệt chính nó phải có điểm cao nhất."""
    for metric in ["euclidean", "manhattan", "cosine"]:
        S = get_similarity(X, X, metric=metric)
        duong_cheo = np.diag(S)
        for i in range(len(X)):
            hang = np.delete(S[i], i)
            assert duong_cheo[i] >= hang.max() - 1e-9, \
                f"[{metric}] chính nó không phải giống nhất -> SAI CHIỀU"


def test_get_similarity_supports_exp_neg_transform():
    """Transform exp(-d) phải chuyển khoảng cách thành độ giống đúng chiều."""
    X = np.array([[1.0, 0.0], [0.0, 1.0]])
    S = get_similarity(X, X, metric="euclidean", transform="exp_neg")
    np.testing.assert_allclose(np.diag(S), 1.0)
    np.testing.assert_allclose(S[0, 1], np.exp(-np.sqrt(2.0)))


def test_normalize():
    Xm = normalize(X, "minmax")
    assert Xm.min() >= -1e-9 and Xm.max() <= 1 + 1e-9

    Xz = normalize(X, "zscore")
    np.testing.assert_allclose(Xz.mean(axis=0), 0, atol=1e-8)
    np.testing.assert_allclose(Xz.std(axis=0), 1, atol=1e-8)

    Xl = normalize(X, "l2")
    np.testing.assert_allclose(np.linalg.norm(Xl, axis=1), 1, atol=1e-8)


def test_mean_center_bo_qua_o_trong():
    """mean_center chỉ được tính trung bình trên ô đã đánh giá, ô trống giữ nguyên 0."""
    A = np.array([[5.0, 3.0, 0.0, 0.0],
                  [1.0, 1.0, 0.0, 0.0]])
    out = normalize(A, "mean_center")
    assert out[0, 2] == 0 and out[0, 3] == 0, "Ô trống bị đụng vào"
    np.testing.assert_allclose(out[0, 0], 1.0)   # 5 - trung_binh(5,3)=4 -> 1
    np.testing.assert_allclose(out[0, 1], -1.0)  # 3 - 4 -> -1


if __name__ == "__main__":
    ket_qua = []
    for ten, ham in sorted(globals().items()):
        if ten.startswith("test_") and callable(ham):
            try:
                ham()
                ket_qua.append(("PASS", ten, ""))
            except NotImplementedError as e:
                ket_qua.append(("CHƯA LÀM", ten, str(e)))
            except AssertionError as e:
                ket_qua.append(("SAI", ten, str(e).strip().split("\n")[0]))
            except Exception as e:
                ket_qua.append(("LỖI", ten, f"{type(e).__name__}: {e}"))

    for trang_thai, ten, msg in ket_qua:
        print(f"  {trang_thai:9s} {ten}")
        if msg:
            print(f"            {msg[:150]}")

    n_pass = sum(1 for t, _, _ in ket_qua if t == "PASS")
    print(f"\n  {n_pass}/{len(ket_qua)} test pass.")
    if n_pass == len(ket_qua):
        print("  ==> B xong bài. Báo cho C là module similarity đã sẵn sàng.")
    else:
        print("  ==> Còn việc. Đọc docstring trong src/similarity/metrics.py.")
