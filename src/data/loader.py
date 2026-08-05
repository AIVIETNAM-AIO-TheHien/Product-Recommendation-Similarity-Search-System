"""Load and prepare Online Retail dataset into a user-item matrix."""

import os
import pickle
import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp


# =============================================================================
# BÀI 1 — ĐỌC DỮ LIỆU THÔ
# =============================================================================


def load_online_retail(raw_path=None):
    """
    Reads the raw Online Retail dataset and filters out invalid records.
    Filters include missing CustomerID, negative Quantity, cancelled invoices,
    non-product StockCodes, and zero or negative UnitPrice. Keeps first timestamp for duplicates.

    Args:
        raw_path (str, optional): Path to raw Excel file.
    Returns:
        pd.DataFrame: Cleaned ratings dataframe.
    """
    if raw_path is None:
        candidates = [
            "data/raw/Online Retail.xlsx",
            os.path.join(os.getcwd(), "data/raw/Online Retail.xlsx"),
            os.path.join(os.path.dirname(os.getcwd()), "Online Retail.xlsx"),
            os.path.join(os.path.dirname(os.path.dirname(os.getcwd())), "Online Retail.xlsx"),
        ]
        raw_path = next((p for p in candidates if os.path.exists(p)), None)
        if raw_path is None:
            raise FileNotFoundError(
                "Không tìm thấy file Online Retail.xlsx. Hãy đặt file vào data/raw/ hoặc thư mục cha của dự án."
            )

    df = pd.read_excel(raw_path)
    n_before = len(df)
    df = df.dropna(subset=["CustomerID"])
    n_after = len(df)
    print(f"Bỏ CustomerID thiếu: {n_before} -> {n_after} (bỏ {(n_before-n_after)/n_before*100:.1f}%)")
    n_before = len(df)
    df = df[df["Quantity"] > 0]
    n_after = len(df)
    print(f"Bỏ Quantity<=0: {n_before} -> {n_after} (bỏ {(n_before-n_after)/n_before*100:.1f}%)")
    n_before = len(df)
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    n_after = len(df)
    print(f"Bỏ hóa đơn hủy (C): {n_before} -> {n_after} (bỏ {(n_before-n_after)/n_before*100:.1f}%)")
    n_before = len(df)
    ma_khong_phai_sp = ["BANK CHARGES", "C2", "DOT", "M", "POST"]
    df = df[~df["StockCode"].astype(str).isin(ma_khong_phai_sp)]
    n_after = len(df)
    print(f"Bỏ mã không phải sản phẩm: {n_before} -> {n_after} (bỏ {(n_before-n_after)/n_before*100:.1f}%)")
    n_before = len(df)
    df = df[df["UnitPrice"] > 0]
    n_after = len(df)
    print(f"Bỏ UnitPrice<=0: {n_before} -> {n_after} (bỏ {(n_before-n_after)/n_before*100:.1f}%)")
    df = df.rename(columns={
        "CustomerID": "user_id",
        "StockCode": "item_id",
        "InvoiceDate": "timestamp",
    })
    df["rating"] = 1
    df["item_id"] = df["item_id"].astype(str)
    ratings = df.groupby(["user_id", "item_id"], as_index=False).agg(
        rating=("rating", "first"),
        timestamp=("timestamp", "min"),
    )
    ratings["user_id"] = ratings["user_id"].astype(int)
    print(ratings.shape)
    print(ratings.head())
    print(ratings["user_id"].dtype)
    return ratings
  #python -c "from src.data.loader import load_online_retail; load_online_retail()"


# =============================================================================
# BÀI 2 — LỌC k-CORE
# =============================================================================

def loc_k_core(ratings, min_user=5, min_item=5, max_vong=20):
    """
    Iteratively filters out users and items with fewer than a specified minimum number of interactions.

    Args:
        ratings (pd.DataFrame): The ratings dataframe.
        min_user (int): Minimum interactions per user.
        min_item (int): Minimum interactions per item.
        max_vong (int): Maximum iterations to perform.
    Returns:
        pd.DataFrame: Filtered ratings dataframe.
    """
    n_before = len(ratings)
    for _ in range(max_vong):
      n = len(ratings)
      count_user = ratings["user_id"].value_counts()
      users_to_keep = count_user[count_user >= min_user].index
      ratings = ratings[ratings["user_id"].isin(users_to_keep)]
      count_item = ratings["item_id"].value_counts()
      items_to_keep = count_item[count_item >= min_item].index
      ratings = ratings[ratings["item_id"].isin(items_to_keep)]

      if(n == len(ratings)):
        break
    n_after = len(ratings)
    print(f"Filter k score: {n_before} -> {n_after} (bỏ {(n_before-n_after)/n_before*100:.1f}%)")
    return ratings


# =============================================================================
# BÀI 3 — XÂY MA TRẬN + TỪ ĐIỂN TRA ID
# =============================================================================

def build_matrix(ratings):
    """
    Constructs a sparse user-item interaction matrix and dictionaries to map IDs to indices.

    Args:
        ratings (pd.DataFrame): The filtered ratings dataframe.
    Returns:
        tuple: (X, maps) where X is a scipy sparse csr_matrix and maps contains id mapping dicts.
    """
    users = np.sort(ratings["user_id"].unique())
    items = np.sort(ratings["item_id"].unique())
    user2idx = {u : i for i,u in enumerate(users)}
    idx2user = {i : u for u,i in user2idx.items()}
    item2idx  = {it : i for i,it in enumerate(items)}
    idx2item = {i : it for it,i in item2idx.items()}
    rows = ratings["user_id"].map(user2idx).to_numpy()
    cols = ratings["item_id"].map(item2idx).to_numpy()
    vals = ratings["rating"].to_numpy()
    X = sp.csr_matrix((vals, (rows, cols)), shape=(len(users), len(items)))
    maps = {"user2idx" : user2idx,"idx2user" : idx2user,"item2idx" : item2idx,"idx2item" : idx2item}

    return X,maps


def build_timestamp_matrix(ratings, maps):
    """
    Constructs a sparse user-item matrix containing timestamps of interactions.

    Args:
        ratings (pd.DataFrame): The ratings dataframe.
        maps (dict): ID mappings dicts.
    Returns:
        scipy.sparse.csr_matrix: Sparse matrix of interaction timestamps.
    """
    rows = ratings["user_id"].map(maps["user2idx"]).to_numpy()
    cols = ratings["item_id"].map(maps["item2idx"]).to_numpy()
    vals = ratings["timestamp"].astype("int64").to_numpy()
    n_users = len(maps["user2idx"])
    n_items = len(maps["item2idx"])
    X = sp.csr_matrix((vals, (rows, cols)), shape=(n_users, n_items))
    return X


# =============================================================================
# BÀI 4 — CHẠY TOÀN BỘ + XUẤT FILE
# =============================================================================

def prepare(dataset="retail", out_dir="data/processed", min_user=5, min_item=5):
    """
    Executes the data preparation pipeline: loading, filtering, building matrices, and saving.
    Exports the generated matrices, mappings, and a README report.

    Args:
        dataset (str): Dataset name.
        out_dir (str): Output directory for processed files.
        min_user (int): Minimum user interactions for k-core.
        min_item (int): Minimum item interactions for k-core.
    """
    ratings = load_online_retail()
    ratings = loc_k_core(ratings, min_user=min_user, min_item=min_item)
    X, maps = build_matrix(ratings)
    T = build_timestamp_matrix(ratings, maps)
    n_items = len(maps["idx2item"])
    items = pd.DataFrame({
        "item_id": [maps["idx2item"][i] for i in range(n_items)],
    })
    os.makedirs(out_dir, exist_ok=True)
    sp.save_npz(os.path.join(out_dir, "user_item_matrix.npz"), X)
    sp.save_npz(os.path.join(out_dir, "timestamps.npz"), T)
    with open(os.path.join(out_dir, "mappings.pkl"), "wb") as f:
        pickle.dump(maps, f)
        items.to_csv(os.path.join(out_dir, "items.csv"), index=False)

    density = X.nnz / (X.shape[0] * X.shape[1]) * 100
    noi_dung = f"""# Dữ liệu đã xử lý — Online Retail

- Số người dùng: {X.shape[0]}
- Số sản phẩm: {X.shape[1]}
- Số lượt tương tác: {X.nnz}
- Mật độ ma trận: {density:.2f}%

## Đã lọc bỏ
- CustomerID thiếu (~25%)
- Quantity <= 0 (hàng trả lại)
- InvoiceNo bắt đầu 'C' (hóa đơn hủy)
- Mã không phải sản phẩm (BANK CHARGES, C2, DOT, M, POST)
- UnitPrice <= 0
- Gộp trùng cùng user-item, giữ timestamp lần mua đầu
- k-core lọc: user/item dưới {min_user} tương tác
"""
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(noi_dung)

    print("Da xuat xong 4 file vao", out_dir)


def load_processed(out_dir="data/processed"):
    """
    Loads processed data matrices and mappings from the output directory.

    Args:
        out_dir (str): Directory containing the processed files.
    Returns:
        tuple: (X, T, maps, items) where X and T are sparse matrices.
    """
    X = sp.load_npz(os.path.join(out_dir, "user_item_matrix.npz"))
    T = sp.load_npz(os.path.join(out_dir, "timestamps.npz"))
    with open(os.path.join(out_dir, "mappings.pkl"), "rb") as f:
        maps = pickle.load(f)
    items = pd.read_csv(os.path.join(out_dir, "items.csv"))
    return X, T, maps, items


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--min_user", type=int, default=5)
    p.add_argument("--min_item", type=int, default=5)
    a = p.parse_args()
    prepare(dataset="retail", min_user=a.min_user, min_item=a.min_item)
