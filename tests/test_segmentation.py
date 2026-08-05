"""
Test module K-Means segmentation — kiểm chứng 7 hàm tự viết.

Chạy:  python tests/test_segmentation.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.analysis.segmentation import (
    kmeans, _kmeans_plusplus, silhouette,
    chon_so_cum, tao_dac_trung_nguoi_dung,
    phan_nhom, dat_ten_nhom,
)


def _du_lieu_3_cum(n=150, seed=42):
    """3 cụm tách bạch rõ ràng."""
    rng = np.random.default_rng(seed)
    c1 = rng.normal(loc=[0, 0], scale=0.3, size=(n, 2))
    c2 = rng.normal(loc=[5, 5], scale=0.3, size=(n, 2))
    c3 = rng.normal(loc=[10, 0], scale=0.3, size=(n, 2))
    return np.vstack([c1, c2, c3])


# ===================== TESTS =====================

def test_kmeans_plusplus():
    X = _du_lieu_3_cum()
    rng = np.random.default_rng(0)
    tam = _kmeans_plusplus(X, 3, rng)
    assert tam.shape == (3, 2), f"Shape sai: {tam.shape}"
    # 3 tâm phải phân tán, không dồn một chỗ
    kc = np.sqrt(np.sum((tam[:, None] - tam[None, :]) ** 2, axis=2))
    np.fill_diagonal(kc, np.inf)
    assert kc.min() > 1.0, "3 tâm k-means++ gần nhau quá"


def test_kmeans_3_cum():
    X = _du_lieu_3_cum()
    nhan, tam, inertia = kmeans(X, 3, seed=42)
    assert nhan.shape == (450,)
    assert tam.shape == (3, 2)
    assert inertia >= 0
    # Kiểm tra 3 cụm thực sự được phân ra
    for g in range(3):
        assert (nhan == g).sum() > 10, f"Cụm {g} quá ít"


def test_kmeans_inertia_giam_khi_n_init_tang():
    """n_init lớn hơn phải cho inertia <= n_init nhỏ."""
    X = _du_lieu_3_cum()
    _, _, inertia_1 = kmeans(X, 3, n_init=1, seed=99)
    _, _, inertia_10 = kmeans(X, 3, n_init=10, seed=99)
    assert inertia_10 <= inertia_1 + 1e-6


def test_silhouette_3_cum_cao():
    X = _du_lieu_3_cum()
    nhan, _, _ = kmeans(X, 3, seed=42)
    sil = silhouette(X, nhan)
    assert sil > 0.7, f"Silhouette quá thấp cho 3 cụm rõ ràng: {sil:.4f}"


def test_silhouette_1_cum_bang_0():
    X = _du_lieu_3_cum()
    nhan = np.zeros(len(X), dtype=int)
    sil = silhouette(X, nhan)
    assert sil == 0.0, "1 cụm phải cho silhouette = 0"


def test_chon_so_cum():
    X = _du_lieu_3_cum()
    df, k_tot = chon_so_cum(X, k_range=range(2, 6), seed=42)
    assert len(df) == 4
    assert k_tot == 3, f"Phải chọn k=3 cho 3 cụm rõ, nhưng chọn k={k_tot}"
    assert "inertia" in df.columns
    assert "silhouette" in df.columns


def test_tao_dac_trung():
    from src.data.fake_data import make_fake_data
    X, _, _, _ = make_fake_data(n_users=50, n_items=30, seed=0)
    F, ten_cot = tao_dac_trung_nguoi_dung(X)
    assert F.shape == (50, 4), f"Shape sai: {F.shape}"
    assert len(ten_cot) == 4
    assert np.isfinite(F).all(), "Có NaN/inf trong đặc trưng"


def test_phan_nhom_chay_duoc():
    from src.data.fake_data import make_fake_data
    X, _, _, _ = make_fake_data(n_users=80, n_items=40, seed=1)
    nhan, tom_tat = phan_nhom(X, k=3, seed=42)
    assert len(nhan) == 80
    assert len(tom_tat) == 3
    assert "so_nguoi" in tom_tat.columns
    assert tom_tat["so_nguoi"].sum() == 80


def test_dat_ten_nhom():
    from src.data.fake_data import make_fake_data
    X, _, _, _ = make_fake_data(n_users=80, n_items=40, seed=1)
    _, tom_tat = phan_nhom(X, k=4, seed=42)
    ket_qua = dat_ten_nhom(tom_tat)
    assert "ten_nhom" in ket_qua.columns
    assert len(ket_qua) == 4
    # Tên phải khác nhau ít nhất phần nào
    assert len(set(ket_qua["ten_nhom"])) >= 2, "Tên nhóm không có đa dạng"


# ===================== RUNNER =====================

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

    print()
    for trang_thai, ten, msg in ket_qua:
        print(f"  {trang_thai:9s} {ten}")
        if msg:
            print(f"            {msg[:200]}")

    n_pass = sum(1 for t, _, _ in ket_qua if t == "PASS")
    print(f"\n  {n_pass}/{len(ket_qua)} test pass.")
    if n_pass == len(ket_qua):
        print("  ==> Module K-Means hoàn thành!")
    else:
        print("  ==> Còn việc.")
