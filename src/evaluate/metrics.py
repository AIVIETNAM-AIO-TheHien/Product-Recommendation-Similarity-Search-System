"""
Module chứa các hàm đánh giá recommender systems.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats


def train_val_test_split_temporal(
    X,
    T,
    train_ratio=0.6,
    val_ratio=0.2,
    test_ratio=0.2,
):
    """
    Chia tương tác của user thành tập train, validation và test theo thời gian.

    Args:
        X (scipy.sparse): Ma trận user-item.
        T (scipy.sparse): Ma trận timestamp tương ứng.
        train_ratio (float): Tỷ lệ dữ liệu train.
        val_ratio (float): Tỷ lệ dữ liệu validation.
        test_ratio (float): Tỷ lệ dữ liệu test.

    Returns:
        tuple: Ba ma trận (X_train, X_val, X_test).
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Tổng ba tỷ lệ phải bằng 1.")

    X = X.tocsr()
    T = T.tocsr()

    train_rows, train_cols, train_vals = [], [], []
    val_rows, val_cols, val_vals = [], [], []
    test_rows, test_cols, test_vals = [], [], []

    for user_idx in range(X.shape[0]):
        cols = X[user_idx].indices
        vals = X[user_idx].data
        n_interactions = len(cols)

        # Không đủ ba tương tác thì giữ hết trong train
        if n_interactions < 3:
            train_rows.extend([user_idx] * n_interactions)
            train_cols.extend(cols)
            train_vals.extend(vals)
            continue

        # Lấy timestamp tương ứng với từng item
        times = T[user_idx, cols].toarray().ravel()

        # Sắp xếp từ cũ đến mới
        order = np.argsort(times)
        cols = cols[order]
        vals = vals[order]

        n_val = max(1, int(round(n_interactions * val_ratio)))
        n_test = max(1, int(round(n_interactions * test_ratio)))

        # Luôn để lại ít nhất một tương tác cho train
        if n_val + n_test >= n_interactions:
            n_test = 1
            n_val = 1

        n_train = n_interactions - n_val - n_test

        train_position = slice(0, n_train)
        val_position = slice(n_train, n_train + n_val)
        test_position = slice(n_train + n_val, n_interactions)

        train_rows.extend([user_idx] * n_train)
        train_cols.extend(cols[train_position])
        train_vals.extend(vals[train_position])

        val_rows.extend([user_idx] * n_val)
        val_cols.extend(cols[val_position])
        val_vals.extend(vals[val_position])

        test_rows.extend([user_idx] * n_test)
        test_cols.extend(cols[test_position])
        test_vals.extend(vals[test_position])

    shape = X.shape

    X_train = sp.csr_matrix(
        (train_vals, (train_rows, train_cols)),
        shape=shape,
    )

    X_val = sp.csr_matrix(
        (val_vals, (val_rows, val_cols)),
        shape=shape,
    )

    X_test = sp.csr_matrix(
        (test_vals, (test_rows, test_cols)),
        shape=shape,
    )

    return X_train, X_val, X_test

def lay_do_thich(X_test, u, nguong=None):
    """
    Trả về tập hợp item user thực sự thích.

    Args:
        X_test (scipy.sparse): Ma trận validation/test.
        u (int): Index của user.
        nguong (float, optional): Ngưỡng rating tối thiểu để coi là thích.

    Returns:
        set: Tập hợp các item index user thích.
    """
    hang = X_test.getrow(u)

    if nguong is None:
        return set(map(int, hang.indices))

    mask = hang.data >= nguong

    return set(map(int, hang.indices[mask]))

def danh_gia(
    rec,
    X_test,
    k=10,
    nguong=None,
    tra_ve_tung_nguoi=False,
):
    """
    Đánh giá mô hình recommender.

    Args:
        rec: Recommender model.
        X_test (scipy.sparse): Ma trận test.
        k (int): Số lượng gợi ý.
        nguong (float, optional): Ngưỡng thích.
        tra_ve_tung_nguoi (bool): Trả về kết quả từng user.

    Returns:
        dict: Các metrics đánh giá.
    """
    precision_tung_nguoi = []
    recall_tung_nguoi = []
    hit_tung_nguoi = []
    tat_ca_item_goi_y = set()

    for user_idx in range(X_test.shape[0]):
        # Item user thực sự thích trong validation/test
        thich = lay_do_thich(
            X_test,
            user_idx,
            nguong,
        )

        # Không có item thích thì không đánh giá user này
        if not thich:
            continue

        # Model sinh top-k gợi ý
        ket_qua = rec.recommend(user_idx, k)

        goi_y = [
            int(item_idx)
            for item_idx, score in ket_qua
        ]

        tap_goi_y = set(goi_y)

        # Số item vừa được gợi ý, vừa thực sự thích
        so_trung = len(tap_goi_y & thich)

        precision = so_trung / k
        recall = so_trung / len(thich)
        hit = 1.0 if so_trung > 0 else 0.0

        precision_tung_nguoi.append(precision)
        recall_tung_nguoi.append(recall)
        hit_tung_nguoi.append(hit)

        tat_ca_item_goi_y.update(tap_goi_y)

    n_users = len(precision_tung_nguoi)

    if n_users == 0:
        precision_trung_binh = 0.0
        recall_trung_binh = 0.0
        hitrate = 0.0
    else:
        precision_trung_binh = float(
            np.mean(precision_tung_nguoi)
        )
        recall_trung_binh = float(
            np.mean(recall_tung_nguoi)
        )
        hitrate = float(
            np.mean(hit_tung_nguoi)
        )

    n_items = X_test.shape[1]

    coverage = (
        len(tat_ca_item_goi_y) / n_items
        if n_items > 0
        else 0.0
    )

    ket_qua = {
        "recommender": rec.name,
        f"precision@{k}": precision_trung_binh,
        f"recall@{k}": recall_trung_binh,
        f"hitrate@{k}": hitrate,
        "coverage": coverage,
        "n_users_danh_gia": n_users,
    }

    if tra_ve_tung_nguoi:
        ket_qua["_precision_tung_nguoi"] = np.asarray(
            precision_tung_nguoi,
            dtype=float,
        )

    return ket_qua

def khoang_tin_cay(mau, muc=0.95):
    """
    Tính khoảng tin cậy cho giá trị trung bình.

    Args:
        mau (array-like): Mẫu dữ liệu.
        muc (float): Mức độ tin cậy.

    Returns:
        tuple: (cận dưới, cận trên) của khoảng tin cậy.
    """
    mau = np.asarray(mau, dtype=float).ravel()

    # Bỏ NaN và infinity
    mau = mau[np.isfinite(mau)]

    if len(mau) == 0:
        return float("nan"), float("nan")

    trung_binh = float(np.mean(mau))

    # Một phần tử thì không tính được sai số
    if len(mau) == 1:
        return trung_binh, trung_binh

    sai_so_chuan = stats.sem(mau)

    he_so_t = stats.t.ppf(
        (1 + muc) / 2,
        df=len(mau) - 1,
    )

    bien_sai_so = sai_so_chuan * he_so_t

    return (
        float(trung_binh - bien_sai_so),
        float(trung_binh + bien_sai_so),
    )

def so_sanh_hai_mo_hinh(
    p_a,
    p_b,
    ten_a="Mô hình A",
    ten_b="Mô hình B",
):
    """
    Kiểm định thống kê so sánh kết quả của hai mô hình.

    Args:
        p_a (array-like): Kết quả mô hình A.
        p_b (array-like): Kết quả mô hình B.
        ten_a (str): Tên mô hình A.
        ten_b (str): Tên mô hình B.

    Returns:
        dict: Kết quả kiểm định thống kê.
    """
    p_a = np.asarray(p_a, dtype=float).ravel()
    p_b = np.asarray(p_b, dtype=float).ravel()

    if len(p_a) != len(p_b):
        raise ValueError(
            "Hai mô hình phải được đánh giá trên cùng số user."
        )

    # Giữ những cặp có giá trị hợp lệ
    hop_le = np.isfinite(p_a) & np.isfinite(p_b)

    p_a = p_a[hop_le]
    p_b = p_b[hop_le]

    if len(p_a) < 2:
        raise ValueError(
            "Cần ít nhất hai cặp kết quả để kiểm định."
        )

    # Chênh lệch của từng user
    hieu = p_a - p_b

    # Paired t-test
    t_statistic, p_value = stats.ttest_rel(
        p_a,
        p_b,
    )

    # Khoảng tin cậy của chênh lệch
    ci_95 = khoang_tin_cay(hieu)

    chenh_lech = float(np.mean(hieu))
    do_lech_chuan = float(np.std(hieu, ddof=1))

    # Cohen's d
    if np.isclose(do_lech_chuan, 0):
        if np.isclose(chenh_lech, 0):
            cohen_d = 0.0
        else:
            cohen_d = float(
                np.sign(chenh_lech) * np.inf
            )
    else:
        cohen_d = chenh_lech / do_lech_chuan

    # Viết kết luận
    if not np.isfinite(p_value):
        ket_luan = (
            "Chưa đủ độ biến thiên để kiểm định "
            "sự khác biệt."
        )
    elif p_value < 0.05:
        if chenh_lech > 0:
            huong = "cao hơn"
        else:
            huong = "thấp hơn"

        ket_luan = (
            f"{ten_a} {huong} {ten_b} trung bình "
            f"{abs(chenh_lech):.4f}; "
            f"khác biệt có ý nghĩa thống kê "
            f"(p={p_value:.4g}, d={cohen_d:.3f})."
        )
    else:
        ket_luan = (
            "Không đủ bằng chứng để nói hai mô hình "
            f"khác nhau (p={p_value:.4g})."
        )

    return {
        "ten_a": ten_a,
        "ten_b": ten_b,
        "n_users": len(p_a),
        "trung_binh_a": float(np.mean(p_a)),
        "trung_binh_b": float(np.mean(p_b)),
        "chenh_lech": chenh_lech,
        "ci_95": ci_95,
        "t_statistic": float(t_statistic),
        "p_value": float(p_value),
        "cohen_d": float(cohen_d),
        "ket_luan": ket_luan,
    }


def phan_tich_loi(
    rec,
    X_train,
    X_test,
    k=10,
    nguong=None,
    n_nhom=4,
):
    """
    Phân tích hiệu suất theo nhóm số lượng tương tác train của user.

    Args:
        rec: Recommender model.
        X_train (scipy.sparse): Ma trận train.
        X_test (scipy.sparse): Ma trận test.
        k (int): Số lượng gợi ý.
        nguong (float, optional): Ngưỡng thích.
        n_nhom (int): Số nhóm phân vị.

    Returns:
        pd.DataFrame: Bảng kết quả đánh giá theo nhóm.
    """
    if n_nhom < 1:
        raise ValueError("n_nhom phải lớn hơn hoặc bằng 1.")

    X_train = X_train.tocsr()
    X_test = X_test.tocsr()

    if X_train.shape != X_test.shape:
        raise ValueError("X_train và X_test phải có cùng shape.")

    so_luot_train = np.asarray(
        (X_train > 0).sum(axis=1)
    ).ravel()

    tung_user = []

    for user_idx in range(X_test.shape[0]):
        thich = lay_do_thich(
            X_test,
            user_idx,
            nguong,
        )

        if not thich:
            continue

        goi_y = {
            int(item_idx)
            for item_idx, _ in rec.recommend(user_idx, k)
        }
        so_trung = len(goi_y & thich)

        tung_user.append({
            "user_idx": user_idx,
            "so_luot_train": int(so_luot_train[user_idx]),
            "precision": so_trung / k,
            "recall": so_trung / len(thich),
            "hit": float(so_trung > 0),
        })

    if not tung_user:
        return pd.DataFrame(columns=[
            "nhom",
            "n_users",
            "so_luot_train_min",
            "so_luot_train_max",
            f"precision@{k}",
            f"recall@{k}",
            f"hitrate@{k}",
        ])

    df = pd.DataFrame(tung_user)
    so_nhom = min(n_nhom, len(df))

    # rank(method="first") xử lý trường hợp nhiều user có cùng số tương tác,
    # tránh qcut phải loại bớt mốc phân vị.
    thu_hang = df["so_luot_train"].rank(method="first")
    ma_nhom = pd.qcut(
        thu_hang,
        q=so_nhom,
        labels=False,
    )
    df["nhom"] = ma_nhom.map(
        lambda ma: f"Nhóm {int(ma) + 1} (ít → nhiều)"
    )

    return (
        df.groupby("nhom", sort=True)
        .agg(
            n_users=("user_idx", "count"),
            so_luot_train_min=("so_luot_train", "min"),
            so_luot_train_max=("so_luot_train", "max"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            hitrate=("hit", "mean"),
        )
        .reset_index()
        .rename(columns={
            "precision": f"precision@{k}",
            "recall": f"recall@{k}",
            "hitrate": f"hitrate@{k}",
        })
    )
