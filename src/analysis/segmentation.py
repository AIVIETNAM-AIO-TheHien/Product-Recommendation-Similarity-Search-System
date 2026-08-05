"""User segmentation using custom K-Means implementation."""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.similarity.metrics import normalize


# =============================================================================
# BÀI 1 — K-MEANS TỰ VIẾT
# =============================================================================

def kmeans(X, k, max_iter=100, tol=1e-4, seed=42, n_init=10):
    """
    Partitions data points into k clusters using the K-Means algorithm.

    Args:
        X (np.ndarray): Data matrix to cluster.
        k (int): Number of clusters.
        max_iter (int): Maximum number of iterations.
        tol (float): Tolerance for convergence.
        seed (int): Random seed.
        n_init (int): Number of initialization runs.
    Returns:
        tuple: (labels, centroids, best_inertia).
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape

    if n == 0:
        return np.array([], dtype=int), np.empty((0, d)), 0.0
    if k >= n:
        return np.arange(n, dtype=int), X.copy(), 0.0

    best_nhan = None
    best_tam = None
    best_inertia = np.inf

    # Cache ||x||² — dùng chung cho mọi lần init và mọi vòng lặp
    x_sq = np.sum(X ** 2, axis=1)  # (n,)

    for init_i in range(n_init):
        rng = np.random.default_rng(seed + init_i)

        # 1. Chọn tâm ban đầu bằng k-means++
        tam = _kmeans_plusplus(X, k, rng)  # (k, d)

        for _ in range(max_iter):
            # ---- BƯỚC GÁN: đẳng thức Euclid vectorize ----
            c_sq = np.sum(tam ** 2, axis=1)  # (k,)
            d2 = x_sq[:, None] + c_sq[None, :] - 2.0 * (X @ tam.T)  # (n, k)
            np.maximum(d2, 0.0, out=d2)

            nhan = np.argmin(d2, axis=1)  # (n,)

            # ---- BƯỚC CẬP NHẬT: dời tâm ----
            tam_moi = np.empty_like(tam)
            for j in range(k):
                thanh_vien = nhan == j
                if thanh_vien.sum() == 0:
                    # CỤM RỖNG → đặt lại tâm vào điểm xa tâm gần nhất
                    kc_min = d2[np.arange(n), nhan]
                    tam_moi[j] = X[np.argmax(kc_min)]
                else:
                    tam_moi[j] = X[thanh_vien].mean(axis=0)

            # ---- KIỂMঙ্কা HỘI TỤ ----
            dich_chuyen = np.sqrt(np.sum((tam_moi - tam) ** 2, axis=1)).max()
            tam = tam_moi
            if dich_chuyen < tol:
                break

        # Tính inertia sau khi hội tụ (gán lại lần cuối)
        c_sq = np.sum(tam ** 2, axis=1)
        d2 = x_sq[:, None] + c_sq[None, :] - 2.0 * (X @ tam.T)
        np.maximum(d2, 0.0, out=d2)
        nhan = np.argmin(d2, axis=1)
        inertia = float(d2[np.arange(n), nhan].sum())

        if inertia < best_inertia:
            best_inertia = inertia
            best_nhan = nhan.copy()
            best_tam = tam.copy()

    return best_nhan, best_tam, best_inertia


def _kmeans_plusplus(X, k, rng):
    """
    Selects initial cluster centroids using the k-means++ algorithm.

    Args:
        X (np.ndarray): Data matrix.
        k (int): Number of clusters.
        rng (np.random.Generator): Random number generator.
    Returns:
        np.ndarray: Matrix of k selected initial centroids.
    """
    n = X.shape[0]

    # Tâm đầu: chọn ngẫu nhiên
    tam = [X[rng.integers(n)].copy()]

    for _ in range(1, k):
        # Khoảng cách² tới tâm GẦN NHẤT đã có
        d2 = np.min(
            [np.sum((X - c) ** 2, axis=1) for c in tam],
            axis=0,
        )  # (n,)

        tong = d2.sum()
        if tong == 0.0:
            # Mọi điểm trùng tâm hiện tại → chọn bừa
            tam.append(X[rng.integers(n)].copy())
        else:
            prob = d2 / tong
            tam.append(X[rng.choice(n, p=prob)].copy())

    return np.array(tam)  # (k, d)


# =============================================================================
# BÀI 2 — CHỌN SỐ CỤM
# =============================================================================

def silhouette(X, nhan, mau_toi_da=2000, seed=42):
    """
    Calculates the mean Silhouette Coefficient of all clustered samples.

    Args:
        X (np.ndarray): Data matrix.
        nhan (np.ndarray): Array of cluster labels for each sample.
        mau_toi_da (int): Maximum number of samples to evaluate.
        seed (int): Random seed for sampling.
    Returns:
        float: Mean silhouette score.
    """
    X = np.asarray(X, dtype=np.float64)
    nhan = np.asarray(nhan).ravel()
    n = X.shape[0]

    if n <= 1:
        return 0.0

    # Lấy mẫu nếu quá lớn — O(n²) nên phải giới hạn
    rng = np.random.default_rng(seed)
    if n > mau_toi_da:
        idx = rng.choice(n, mau_toi_da, replace=False)
        X = X[idx]
        nhan = nhan[idx]
        n = mau_toi_da

    cac_nhom = np.unique(nhan)
    if len(cac_nhom) < 2:
        return 0.0

    # Ma trận khoảng cách mọi cặp — dùng đẳng thức Euclid
    x_sq = np.sum(X ** 2, axis=1)
    d2 = x_sq[:, None] + x_sq[None, :] - 2.0 * (X @ X.T)
    np.maximum(d2, 0.0, out=d2)
    D = np.sqrt(d2)  # (n, n)

    # Tính a, b vectorize theo từng cụm
    a = np.zeros(n)
    b = np.full(n, np.inf)

    for c in cac_nhom:
        mask_c = nhan == c
        n_c = mask_c.sum()

        # a: khoảng cách TB tới CÙNG cụm (loại chính mình)
        if n_c > 1:
            # Tổng khoảng cách tới mọi điểm cùng cụm / (n_c - 1)
            a[mask_c] = D[np.ix_(mask_c, mask_c)].sum(axis=1) / (n_c - 1)
        # n_c == 1 thì a = 0 (mặc định)

        # b: khoảng cách TB tới cụm KHÁC gần nhất
        for c2 in cac_nhom:
            if c2 == c:
                continue
            mask_c2 = nhan == c2
            trung_binh_c2 = D[np.ix_(mask_c, mask_c2)].mean(axis=1)
            b[mask_c] = np.minimum(b[mask_c], trung_binh_c2)

    mau_so = np.maximum(a, b)
    s = np.where(mau_so > 0, (b - a) / mau_so, 0.0)
    return float(np.mean(s))


def chon_so_cum(X, k_range=range(2, 11), seed=42):
    """
    Evaluates different numbers of clusters and selects the best k based on silhouette score.

    Args:
        X (np.ndarray): Data matrix.
        k_range (iterable): Range of k values to evaluate.
        seed (int): Random seed.
    Returns:
        tuple: (results_dataframe, best_k)
    """
    ket_qua = []

    for k_val in k_range:
        nhan, tam, inertia = kmeans(X, k_val, seed=seed)
        sil = silhouette(X, nhan, seed=seed)
        ket_qua.append({
            "k": k_val,
            "inertia": inertia,
            "silhouette": sil,
        })
        print(f"  k={k_val:2d}  inertia={inertia:12.1f}  silhouette={sil:.4f}")

    df = pd.DataFrame(ket_qua)

    # Chọn k theo silhouette cao nhất (khách quan)
    k_tot = int(df.loc[df["silhouette"].idxmax(), "k"])

    return df, k_tot


# =============================================================================
# BÀI 3 — ĐẶC TRƯNG + DIỄN GIẢI
# =============================================================================

def tao_dac_trung_nguoi_dung(X, items=None):
    """
    Extracts features for each user to be used in clustering.

    Args:
        X (np.ndarray or sparse matrix): User-item interaction matrix.
        items (pd.DataFrame, optional): Item information.
    Returns:
        tuple: (F, feature_names) where F is the feature matrix.
    """
    # Chuyển sparse → dense nếu cần
    if sp.issparse(X):
        Xd = X.toarray().astype(np.float64)
    else:
        Xd = np.asarray(X, dtype=np.float64)

    n_users, n_items = Xd.shape
    mask = Xd > 0  # (n_users, n_items) — ô nào có tương tác

    # ---- 1. Mức độ hoạt động (log1p để khử long-tail) ----
    so_luot = mask.sum(axis=1).astype(np.float64)  # (n_users,)
    hoat_dong = np.log1p(so_luot)

    # ---- 2. Điểm chấm trung bình (chỉ trên ô đã tương tác) ----
    tong_diem = (Xd * mask).sum(axis=1)
    diem_tb = np.divide(
        tong_diem, so_luot,
        out=np.zeros(n_users), where=so_luot > 0,
    )

    # ---- 3. Độ dao động điểm: Var = E[X²] - E[X]² ----
    tong_binh_phuong = ((Xd ** 2) * mask).sum(axis=1)
    tb_binh_phuong = np.divide(
        tong_binh_phuong, so_luot,
        out=np.zeros(n_users), where=so_luot > 0,
    )
    phuong_sai = tb_binh_phuong - diem_tb ** 2
    np.maximum(phuong_sai, 0.0, out=phuong_sai)  # chặn sai số âm
    diem_std = np.sqrt(phuong_sai)

    # ---- 4. Gu đại chúng: TB(log1p(popularity)) của item đã thích ----
    do_pho_bien = mask.sum(axis=0).astype(np.float64)  # (n_items,)
    pho_bien_log = np.log1p(do_pho_bien)
    tong_pho_bien = (mask * pho_bien_log[None, :]).sum(axis=1)
    gu_dai_chung = np.divide(
        tong_pho_bien, so_luot,
        out=np.zeros(n_users), where=so_luot > 0,
    )

    F = np.column_stack([hoat_dong, diem_tb, diem_std, gu_dai_chung])
    ten_cot = ["hoat_dong_log", "diem_tb", "diem_dao_dong", "gu_dai_chung_log"]

    return F, ten_cot


def phan_nhom(X, k=4, seed=42):
    """
    Executes the user segmentation pipeline: feature extraction, normalization, and K-Means clustering.

    Args:
        X (np.ndarray or sparse matrix): User-item interaction matrix.
        k (int): Number of clusters.
        seed (int): Random seed.
    Returns:
        tuple: (labels, summary_dataframe).
    """
    # 1. Tạo đặc trưng có ý nghĩa (4 chiều thay vì ~3.700 chiều thưa)
    F, ten_cot = tao_dac_trung_nguoi_dung(X)

    # 2. Chuẩn hóa zscore — BẮT BUỘC (xem docstring ở trên)
    #    normalize() từ module B xử lý được cột std=0 (implicit → diem_tb & std hằng)
    F_norm = normalize(F, "zscore")

    # 3. K-Means
    nhan, tam, inertia = kmeans(F_norm, k, seed=seed)

    # 4. Bảng diễn giải — thống kê ĐẶC TRƯNG GỐC (chưa chuẩn hóa) theo từng nhóm
    df = pd.DataFrame(F, columns=ten_cot)
    df["nhom"] = nhan

    tom_tat = (
        df.groupby("nhom")
        .agg(
            so_nguoi=("nhom", "count"),
            hoat_dong_tb=("hoat_dong_log", "mean"),
            diem_tb_tb=("diem_tb", "mean"),
            dao_dong_tb=("diem_dao_dong", "mean"),
            gu_dai_chung_tb=("gu_dai_chung_log", "mean"),
        )
        .reset_index()
    )

    print(f"\nK-Means k={k}, inertia={inertia:.1f}")
    print(tom_tat.to_string(index=False))

    return nhan, tom_tat


def dat_ten_nhom(tom_tat):
    """
    Assigns descriptive names to customer segments based on cluster statistics.

    Args:
        tom_tat (pd.DataFrame): Summary dataframe of cluster characteristics.
    Returns:
        pd.DataFrame: Summary dataframe with a new 'ten_nhom' column.
    """
    tom_tat = tom_tat.copy()

    # ---- Xác định ngưỡng phân loại từ chính dữ liệu ----
    med_hd = tom_tat["hoat_dong_tb"].median()
    med_gu = tom_tat["gu_dai_chung_tb"].median()

    # Kiểm tra diem_tb có biến thiên không (implicit → tất cả = 1.0)
    diem_co_y_nghia = tom_tat["diem_tb_tb"].std() > 0.01
    if diem_co_y_nghia:
        med_diem = tom_tat["diem_tb_tb"].median()

    ten_list = []
    for _, row in tom_tat.iterrows():
        hoat_dong_cao = row["hoat_dong_tb"] >= med_hd
        gu_mainstream = row["gu_dai_chung_tb"] >= med_gu

        # Phần 1: mức hoạt động
        if hoat_dong_cao:
            phan_hd = "Khách tích cực"
        else:
            phan_hd = "Khách vãng lai"

        # Phần 2: gu thị trường
        if gu_mainstream:
            phan_gu = "theo trend"
        else:
            phan_gu = "gu ngách"

        # Phần 3 (nếu có): thái độ chấm điểm
        if diem_co_y_nghia:
            if row["diem_tb_tb"] >= med_diem:
                phan_diem = "dễ tính"
            else:
                phan_diem = "khắt khe"
            ten = f"{phan_hd} · {phan_gu} · {phan_diem}"
        else:
            ten = f"{phan_hd} · {phan_gu}"

        ten_list.append(ten)

    tom_tat["ten_nhom"] = ten_list
    return tom_tat
