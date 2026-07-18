"""
Sinh dữ liệu GIẢ, đúng format y hệt output của A.   ==> TECH LEAD, nộp NGÀY 1 <==

MỤC ĐÍCH DUY NHẤT: để B, C, D bắt tay vào làm ngay ngày đầu tiên,
KHÔNG phải ngồi chờ A dọn xong dữ liệu thật.

Không có file này, tuần 1 = 4 người ngồi chờ 1 người = mất 1/3 thời gian project.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp


def make_fake_data(n_users=200, n_items=300, n_groups=4, density=0.08, seed=42):
    """
    Sinh ma trận giả CÓ CẤU TRÚC: chia người dùng thành n_groups nhóm "gu" khác nhau,
    mỗi nhóm thích một cụm sản phẩm riêng.

    Vì sao phải có cấu trúc, không sinh ngẫu nhiên hoàn toàn:
    dữ liệu ngẫu nhiên thuần thì KHÔNG có gì để học -> recommender chắc chắn thua
    baseline -> C và D không biết code mình đúng hay sai.
    Có cấu trúc thì KNN phải thắng baseline. Nếu không thắng => code có bug.

    Trả về (X, T, maps, items) — cùng bộ 4 như src.data.loader.load_processed()
    """
    rng = np.random.default_rng(seed)

    user_group = rng.integers(0, n_groups, size=n_users)
    item_group = rng.integers(0, n_groups, size=n_items)

    rows, cols, vals, times = [], [], [], []
    for u in range(n_users):
        n_rate = max(5, int(rng.poisson(density * n_items)))

        # 80% đánh giá rơi vào cụm sản phẩm "hợp gu", 20% rơi lung tung
        cung_gu = np.where(item_group == user_group[u])[0]
        khac_gu = np.where(item_group != user_group[u])[0]
        n_cung = min(int(n_rate * 0.8), len(cung_gu))
        n_khac = min(n_rate - n_cung, len(khac_gu))

        chon = np.concatenate([
            rng.choice(cung_gu, n_cung, replace=False),
            rng.choice(khac_gu, n_khac, replace=False),
        ])

        for it in chon:
            # hợp gu -> điểm cao (4-5), không hợp -> điểm thấp (1-3)
            base = 4.5 if item_group[it] == user_group[u] else 2.0
            r = np.clip(round(base + rng.normal(0, 0.8)), 1, 5)
            rows.append(u); cols.append(it); vals.append(float(r))
            times.append(1_000_000 + int(rng.integers(0, 100_000)))

    X = sp.csr_matrix((vals, (rows, cols)), shape=(n_users, n_items))
    T = sp.csr_matrix((np.array(times, dtype=float), (rows, cols)), shape=(n_users, n_items))

    maps = {
        "user2idx": {f"U{u}": u for u in range(n_users)},
        "idx2user": {u: f"U{u}" for u in range(n_users)},
        "item2idx": {f"I{i}": i for i in range(n_items)},
        "idx2item": {i: f"I{i}" for i in range(n_items)},
    }
    items = pd.DataFrame({
        "item_id": [f"I{i}" for i in range(n_items)],
        "title": [f"San pham {i}" for i in range(n_items)],
        "genres": [f"Nhom{item_group[i]}" for i in range(n_items)],
    })
    return X, T, maps, items


if __name__ == "__main__":
    X, T, maps, items = make_fake_data()
    print(f"Dữ liệu giả: {X.shape[0]} người x {X.shape[1]} sản phẩm")
    print(f"  {X.nnz:,} tương tác, mật độ {X.nnz/(X.shape[0]*X.shape[1]):.2%}")
