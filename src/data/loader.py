"""
Tải, dọn dữ liệu và xuất ra ma trận người dùng x sản phẩm.   ==> BÀI CỦA THÀNH VIÊN A <==

Bám sát Module 02: pandas, Numpy, SQL/Data Analytics.

BẠN LÀ NỀN MÓNG. Chất lượng dữ liệu bạn xuất ra quyết định chất lượng mọi phần phía sau.
Nhưng cũng vì thế bạn là NÚT THẮT CỔ CHAI -> đừng trễ. Nếu thấy nghẽn, báo Lead ngay.

Dataset (tải về, giải nén vào data/raw/):
  - MovieLens 1M  : https://files.grouplens.org/datasets/movielens/ml-1m.zip
  - Online Retail : https://archive.ics.uci.edu/static/public/352/online+retail.zip

Chạy:  python -m src.data.loader --dataset ml1m
"""

import os
import pickle
import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp


# =============================================================================
# BÀI 1 — ĐỌC DỮ LIỆU THÔ
# =============================================================================

def load_movielens_1m(raw_dir="data/raw/ml-1m"):
    """
    Trả về (ratings, items)
      ratings : DataFrame [user_id, item_id, rating, timestamp]
      items   : DataFrame [item_id, title, genres]

    GỢI Ý: file ratings.dat và movies.dat dùng dấu phân cách "::" (hai dấu hai chấm),
    không phải dấu phẩy. pd.read_csv với sep="::" cần engine="python".
    BẪY: file có ký tự tiếng Pháp/Tây Ban Nha trong tên phim -> encoding="latin-1",
         không phải utf-8. Dùng utf-8 sẽ lỗi.
    Không có dòng header -> phải truyền names=[...].
    """
    # TODO(A)
    raise NotImplementedError("A chưa làm load_movielens_1m()")


def load_online_retail(raw_path="data/raw/Online Retail.xlsx"):
    """
    Dữ liệu hóa đơn THẬT -> BẨN. Phần dọn dưới đây chính là "đất diễn" của bạn,
    và là thứ để khoe trong báo cáo. Mỗi bước dọn phải GHI LẠI bỏ bao nhiêu %.

    KHÔNG CÓ ĐIỂM ĐÁNH GIÁ -> quy ước: đã mua = rating 1 (implicit feedback).
    Chốt với D: điều này nghĩa là nguong=None khi đánh giá.

    NHỮNG THỨ PHẢI DỌN — tự khảo sát rồi quyết định:
      1. CustomerID bị thiếu   -> không biết ai mua thì không gợi ý được. Bỏ.
                                  (Khoảng 25% dữ liệu! Ghi con số này vào báo cáo)
      2. Quantity < 0          -> hàng TRẢ LẠI. Bỏ.
      3. InvoiceNo bắt đầu 'C' -> hóa đơn hủy (Cancelled). Bỏ.
      4. StockCode không phải sản phẩm thật -> phí ship (POST), chiết khấu (D),
         phí ngân hàng (BANK CHARGES), mẫu (S)...
         -> TỰ TÌM: chạy df["StockCode"].value_counts() rồi nhìn các mã lạ.
            Đây là việc thám tử, không có đáp án sẵn.
      5. UnitPrice <= 0        -> bỏ.
      6. Cùng người mua cùng món nhiều lần -> gộp lại (groupby), giữ lần mua ĐẦU
         làm timestamp (vì D chia train/test theo thời gian).

    CÂU HỎI ĐỂ TỰ SUY NGHĨ: đã mua 1 lần và đã mua 20 lần có nên cùng rating = 1?
    Hay nên dùng số lần mua làm "độ thích"? Thử cả hai -> ghi vào experiment log.
    """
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
    Bỏ người dùng có dưới min_user tương tác và sản phẩm có dưới min_item.

    VÌ SAO PHẢI LẶP (đây là chỗ hay sai):
      Bỏ người dùng xong -> có sản phẩm tụt xuống dưới ngưỡng.
      Bỏ sản phẩm xong   -> lại có người dùng tụt xuống.
      -> phải lặp tới khi ỔN ĐỊNH (không còn ai bị bỏ nữa).
      Làm một lần duy nhất = dữ liệu vẫn còn rác.

    GỢI Ý:
      for _ in range(max_vong):
          n = len(ratings)
          ... lọc item ... lọc user ...
          if len(ratings) == n: break      <- ổn định rồi

    ==> IN RA VÀ GHI VÀO BÁO CÁO: trước bao nhiêu, sau bao nhiêu, bỏ bao nhiêu %. <==
    Giám khảo sẽ hỏi "vì sao bỏ" -> trả lời: dưới 5 tương tác thì không đủ dữ liệu
    để tìm gu, và cũng không đủ để chia train/test.

    THỬ THÊM: min_user = 5 hay 10 hay 20? Ảnh hưởng thế nào đến kết quả cuối?
    -> một thí nghiệm đáng ghi vào log, ít nhóm nghĩ tới.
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
    Trả về (X, maps)
      X    : scipy.sparse.csr_matrix (n_users, n_items)
      maps : {"user2idx", "idx2user", "item2idx", "idx2item"}

    VÌ SAO MA TRẬN THƯA (sparse):
      MovieLens 1M = 6.040 người x 3.700 phim = 22 TRIỆU ô,
      nhưng chỉ 1 triệu ô có dữ liệu (4,5%).
      Lưu kiểu thường = ~180 MB RAM chỉ để chứa số 0. Sparse chỉ lưu ô khác 0.
      Với dataset lớn hơn thì kiểu thường sẽ nổ máy hoàn toàn.

    VÌ SAO CẦN TỪ ĐIỂN TRA ID:
      Ma trận chỉ biết "hàng số 5", không biết "phim Toy Story".
      Không có mapping thì demo của D KHÔNG hiển thị nổi tên sản phẩm.
      user_id trong file gốc có thể nhảy cóc (1, 2, 5, 9...) nhưng chỉ số hàng
      BẮT BUỘC phải liên tục 0..n-1.

    GỢI Ý:
      users = np.sort(ratings["user_id"].unique())
      user2idx = {u: i for i, u in enumerate(users)}
      rows = ratings["user_id"].map(user2idx).to_numpy()
      ... tương tự cho cols ...
      X = sp.csr_matrix((vals, (rows, cols)), shape=(len(users), len(items)))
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
    Ma trận thời gian, CÙNG HÌNH DẠNG với X. D cần để chia train/test theo thời gian.
    Ô [u][i] = thời điểm người u tương tác với sản phẩm i.

    GỢI Ý: y hệt build_matrix nhưng vals là timestamp thay vì rating,
    và dùng maps đã có sẵn thay vì tạo mới (phải khớp chỉ số!).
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
    Ghép 4 bài trên lại thành một luồng: đọc -> lọc -> dựng ma trận -> xuất file.

    PHẢI XUẤT ĐÚNG 4 FILE (đã thỏa thuận trong INTERFACE.md, không tự đổi):
      data/processed/user_item_matrix.npz   (sp.save_npz)
      data/processed/timestamps.npz         (sp.save_npz)
      data/processed/mappings.pkl           (pickle.dump)
      data/processed/items.csv              (to_csv)

    VÀ MỘT FILE README.md mô tả: bao nhiêu người, bao nhiêu sản phẩm, mật độ,
    đã lọc bỏ gì. B, C, D đọc file này để hiểu dữ liệu bạn giao.
    Đây là kỹ năng đi làm: bàn giao phải kèm tài liệu.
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
    Hàm B, C, D dùng để nạp dữ liệu của bạn. Trả về (X, T, maps, items).
    ĐÃ VIẾT SẴN — không cần sửa, nhưng phải đảm bảo prepare() xuất đúng 4 file trên.
    """
    X = sp.load_npz(os.path.join(out_dir, "user_item_matrix.npz"))
    T = sp.load_npz(os.path.join(out_dir, "timestamps.npz"))
    with open(os.path.join(out_dir, "mappings.pkl"), "rb") as f:
        maps = pickle.load(f)
    items = pd.read_csv(os.path.join(out_dir, "items.csv"))
    return X, T, maps, items


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="retail", choices=["ml1m", "retail"])
    p.add_argument("--min_user", type=int, default=5)
    p.add_argument("--min_item", type=int, default=5)
    a = p.parse_args()
    prepare(a.dataset, min_user=a.min_user, min_item=a.min_item)
