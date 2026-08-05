"""
Các thuật toán gợi ý cơ bản.
Bao gồm BaseRecommender, PopularityRecommender, RandomRecommender và KNNRecommender.
"""

import numpy as np
import scipy.sparse as sp

from src.similarity.metrics import get_similarity, normalize


class BaseRecommender:
    """Khuôn chung. Đã viết sẵn, không cần sửa."""

    def fit(self, X):
        raise NotImplementedError

    def recommend(self, user_idx, n=10):
        """Trả về list [(item_idx, diem), ...] dài đúng n, giảm dần theo điểm."""
        raise NotImplementedError

    def recommend_batch(self, user_indices, n=10):
        return {u: self.recommend(u, n) for u in user_indices}

    def _da_tuong_tac(self, user_idx):
        """Sản phẩm người này đã xem/mua rồi -> KHÔNG gợi ý lại."""
        return set(self.X[user_idx].indices)


# =============================================================================
# BASELINE RECOMMENDERS
# =============================================================================

class PopularityRecommender(BaseRecommender):
    """
    Mô hình gợi ý các sản phẩm phổ biến nhất cho người dùng.
    Không có tính cá nhân hóa.
    """
    name = "Popularity (baseline)"

    def fit(self, X):
        self.X = X.tocsr()

        # Đếm số người đã tương tác với từng sản phẩm
        self.do_pho_bien = np.asarray(
            (self.X > 0).sum(axis=0)
        ).ravel()

        # Sắp xếp sản phẩm từ phổ biến nhất xuống
        self.xep_hang = np.argsort(-self.do_pho_bien)

        return self

    def recommend(self, user_idx, n=10):
        da_co = self._da_tuong_tac(user_idx)
        ket_qua = []

        for item_idx in self.xep_hang:
            item_idx = int(item_idx)

            if item_idx in da_co:
                continue

            diem = float(self.do_pho_bien[item_idx])
            ket_qua.append((item_idx, diem))

            if len(ket_qua) == n:
                break

        return ket_qua


class RandomRecommender(BaseRecommender):
    """
    Mô hình gợi ý ngẫu nhiên các sản phẩm chưa tương tác cho người dùng.
    Dùng làm baseline thấp nhất để so sánh.
    """
    name = "Random (sàn)"

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def fit(self, X):
        self.X = X.tocsr()
        return self


    def recommend(self, user_idx, n=10):
        da_co = self._da_tuong_tac(user_idx)

        tat_ca_item = np.arange(self.X.shape[1])

        ung_vien = np.array([
            item_idx
            for item_idx in tat_ca_item
            if item_idx not in da_co
        ])

        n_lay = min(n, len(ung_vien))

        if n_lay == 0:
            return []

        da_chon = self.rng.choice(
            ung_vien,
            size=n_lay,
            replace=False,
        )

        return [
            (int(item_idx), float(n_lay - thu_hang))
            for thu_hang, item_idx in enumerate(da_chon)
        ]


# =============================================================================
# KNN RECOMMENDER
# =============================================================================

class KNNRecommender(BaseRecommender):
    """
    Mô hình gợi ý KNN (K-Nearest Neighbors).
    Hỗ trợ hai chế độ: user-based và item-based.

    Tham số:
    - k (int): số láng giềng gần nhất cần xét.
    - metric (str): "cosine" | "euclidean" | "manhattan".
    - mode (str): "user_based" | "item_based".
    - norm (str): phương pháp chuẩn hóa dữ liệu ("none" | "minmax" | "zscore" | "mean_center" | "l2").
    - shrinkage (float): tham số phạt khi ít dữ liệu chung.
    - similarity_transform (str): hàm biến đổi khoảng cách thành độ tương đồng.
    """

    def __init__(self, k=20, metric="cosine", mode="item_based",
                 norm="none", shrinkage=0.0, similarity_transform="inverse_plus_one"):
        self.k = k
        self.metric = metric
        self.mode = mode
        self.norm = norm
        self.shrinkage = shrinkage
        self.similarity_transform = similarity_transform
        self.name = (
            f"KNN({mode}, {metric}, k={k}, norm={norm}, "
            f"shrinkage={shrinkage}, transform={similarity_transform})"
        )

    def fit(self, X):
        """
        Huấn luyện mô hình, tính toán ma trận tương đồng S.
        """
        # 1. giữ ma trận thưa gốc (dùng để tra lịch sử + tính n_chung cho shrinkage)
        self.X = X.tocsr()
        Xd = self.X.toarray().astype(np.float64)

        # 2. chuẩn hóa nếu cần
        if self.norm != "none":
            Xd = normalize(Xd, self.norm)

        # 3. chọn "chiều" so sánh: user_based -> hàng là người; item_based -> hàng là món (X.T)
        V = Xd if self.mode == "user_based" else Xd.T

        # 4. ma trận độ giống vuông, LUÔN "lớn = giống" nhờ get_similarity của B
        self.S = get_similarity(
            V,
            V,
            metric=self.metric,
            transform=self.similarity_transform,
        )

        # 5. (tùy chọn) shrinkage: phạt cặp có quá ít dữ liệu CHUNG
        #    n_chung = số món chung (user_based) hoặc số người chung (item_based)
        if self.shrinkage and self.shrinkage > 0:
            B = (self.X > 0).astype(np.float64)
            if self.mode == "user_based":
                n_chung = (B @ B.T).toarray()      # (n_user, n_user)
            else:
                n_chung = (B.T @ B).toarray()      # (n_item, n_item)
            self.S = self.S * (n_chung / (n_chung + self.shrinkage))

        # 6. xóa "chính mình": không thì mỗi phần tử là láng giềng giống nhất của nó
        np.fill_diagonal(self.S, -np.inf)

        # 7. dự phòng cold-start (khách chưa mua gì / thiếu láng giềng)
        self._fallback = PopularityRecommender().fit(self.X)

        # 8.
        return self

    def recommend(self, user_idx, n=10):
        """
        Gợi ý n sản phẩm tốt nhất cho người dùng chỉ định.
        """
        # 1. lịch sử của khách này
        da_co = self._da_tuong_tac(user_idx)

        # 2. COLD-START: chưa mua gì -> không tính được gu -> dùng top bán chạy
        if len(da_co) == 0:
            return self._fallback.recommend(user_idx, n)

        # 3. chấm điểm mọi món cho riêng khách này (vector dài n_items)
        if self.mode == "user_based":
            diem = self._diem_user_based(user_idx)
        else:
            diem = self._diem_item_based(user_idx)

        # 4. không gợi ý lại thứ đã mua
        diem[list(da_co)] = -np.inf

        # 5. lấy top n nhanh bằng argpartition rồi mới sắp thứ tự n cái đó
        n_items = diem.shape[0]
        n_lay = min(n, n_items)
        if n_lay < n_items:
            top = np.argpartition(-diem, n_lay - 1)[:n_lay]
        else:
            top = np.arange(n_items)
        top = top[np.argsort(-diem[top])]

        ket_qua = [(int(j), float(diem[j])) for j in top if np.isfinite(diem[j])]

        # 6. LUÔN trả đủ n: thiếu (khách ở góc khuất, ít láng giềng) thì bù bằng fallback
        if len(ket_qua) < n:
            da_lay = set(j for j, _ in ket_qua) | da_co
            for j, s in self._fallback.recommend(user_idx, n_items):
                if j not in da_lay:
                    ket_qua.append((int(j), float(s)))
                    da_lay.add(j)
                    if len(ket_qua) >= n:
                        break

        return ket_qua[:n]

    # -- hai cách tính điểm ----------------------------------------------------

    def _diem_user_based(self, u):
        """
        Tính điểm các sản phẩm theo hướng user-based cho người dùng u.
        Sử dụng trung bình có trọng số của các người dùng giống u nhất.
        """
        s = self.S[u]                                  # độ giống của u với mọi người (n_user,)

        # k người giống u nhất (đường chéo = -inf nên không bao giờ chọn phải chính u)
        k_lay = min(self.k, s.shape[0])
        hang_xom = np.argpartition(-s, k_lay - 1)[:k_lay]

        w = np.maximum(s[hang_xom], 0)                 # bỏ người NGƯỢC gu (giống < 0)
        R = self.X[hang_xom].toarray()                 # (k, n_items) — điểm k người chấm

        tu = w @ R                                     # Σ giống(u,v) · điểm_v(j)
        mau = np.abs(w) @ (R > 0)                      # Σ |giống| trên người ĐÃ chấm j
        return np.divide(tu, mau, out=np.zeros_like(tu), where=mau > 0)

    def _diem_item_based(self, u):
        """
        Tính điểm các sản phẩm theo hướng item-based cho người dùng u.
        Đánh giá sự tương đồng của sản phẩm j với các sản phẩm u đã thích.
        """
        hang_u = self.X[u].toarray().ravel()           # lịch sử của u trên các món (n_items,)
        da_thich = np.where(hang_u > 0)[0]

        n_items = self.S.shape[0]
        tu = np.zeros(n_items)
        mau = np.zeros(n_items)
        k_lay = min(self.k, n_items)

        for i in da_thich:
            s_i = self.S[i]                            # độ giống của món i với mọi món
            hang_xom = np.argpartition(-s_i, k_lay - 1)[:k_lay]
            w = np.maximum(s_i[hang_xom], 0)           # bỏ món "ngược" (giống < 0)
            tu[hang_xom] += w * hang_u[i]              # điểm u chấm cho i làm trọng số
            mau[hang_xom] += w

        return np.divide(tu, mau, out=np.zeros_like(tu), where=mau > 0)
