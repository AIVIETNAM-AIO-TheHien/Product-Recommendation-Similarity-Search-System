"""
Logic gợi ý.   ==> BÀI CỦA THÀNH VIÊN C (KNN) + THÀNH VIÊN D (2 baseline) <==

QUY TẮC QUAN TRỌNG: cả 3 class phải CÙNG interface — cùng có .fit(X) và .recommend(u, n).
Nhờ vậy hàm evaluate() của D chạy được với cả 3 mà không sửa gì
=> D làm xong khung đánh giá TUẦN 1, không phải chờ C.

Kiểm tra bài của mình:
    python run_experiments.py --fake
Dữ liệu giả được sinh CÓ CẤU TRÚC nhóm gu rõ ràng, nên KNN BẮT BUỘC phải thắng
Popularity. Nếu không thắng -> code có bug, đừng đụng vào dữ liệu thật vội.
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
# BÀI CỦA THÀNH VIÊN D — NỘP TUẦN 1
# =============================================================================

class PopularityRecommender(BaseRecommender):
    """
    Gợi ý N sản phẩm phổ biến nhất cho TẤT CẢ MỌI NGƯỜI. Không cá nhân hóa gì.

    ==> ĐÂY LÀ MỐC CHUẨN QUAN TRỌNG NHẤT CỦA CẢ PROJECT. <==
    Nghe ngớ ngẩn, nhưng RẤT NHIỀU recommender phức tạp THUA nó.
    KNN không hơn cái này => hệ thống chưa có giá trị gì.
    Và phát hiện ra điều đó rồi phân tích VÌ SAO chính là một kết quả nghiên cứu tốt.

    GỢI Ý fit():
      - self.X = X.tocsr()
      - đếm số NGƯỜI đã tương tác mỗi sản phẩm: (self.X > 0).sum(axis=0)
        BẪY: scipy trả về np.matrix, không phải ndarray -> bọc np.asarray(...).ravel()
      - self.xep_hang = np.argsort(-do_pho_bien)   (dấu trừ để sắp giảm dần)
      - return self   (để viết được PopularityRecommender().fit(X))

      SUY NGHĨ THÊM: đếm SỐ LƯỢT hay đếm SỐ NGƯỜI? Khác nhau đấy.
      Và có nên tính điểm trung bình không? Sản phẩm 1 người chấm 5 sao
      có "phổ biến" hơn sản phẩm 1000 người chấm 4 sao không?

    GỢI Ý recommend():
      - lấy da_co = self._da_tuong_tac(user_idx)
      - duyệt self.xep_hang, bỏ qua cái đã có, lấy đủ n cái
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
    Gợi ý bừa. Sàn dưới cùng — nếu mô hình nào thua cái này thì chắc chắn có bug.

    GỢI Ý: dễ, làm trước để làm quen với interface.
    Nhớ: vẫn phải loại bỏ sản phẩm đã tương tác.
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
# BÀI CỦA THÀNH VIÊN C — phần lõi của project
# =============================================================================

class KNNRecommender(BaseRecommender):
    """
    Gợi ý bằng k láng giềng gần nhất.

    HAI KIỂU — bạn phải làm cả hai để so sánh:

      user_based : "Người có gu giống bạn cũng thích..."
                   -> tìm k NGƯỜI giống user nhất, xem họ thích gì mà user chưa xem
                   -> vector đem so sánh = HÀNG của ma trận (mỗi hàng 1 người)

      item_based : "Ai thích A cũng thích B"
                   -> với mỗi sản phẩm user đã thích, tìm k sản phẩm giống nó
                   -> vector đem so sánh = CỘT của ma trận (mỗi cột 1 sản phẩm)
                   -> tức là dùng X.T thay vì X

    GIẢ THUYẾT ĐÁNG KIỂM CHỨNG (đừng tin, hãy đo):
      item_based thường ỔN ĐỊNH hơn, vì số sản phẩm ít hơn số người dùng,
      và "gu" của một sản phẩm không đổi, còn gu người dùng thì đổi liên tục.
      -> Kết quả thí nghiệm của bạn có xác nhận điều này không? Nếu không thì vì sao?

    Tham số:
      k         : số láng giềng
      metric    : "cosine" | "euclidean" | "manhattan"  (gọi qua get_similarity của B)
      mode      : "user_based" | "item_based"
      norm      : "none" | "minmax" | "zscore" | "mean_center" | "l2"
      shrinkage : phạt các cặp có quá ít dữ liệu chung (0 = tắt).
                  VÌ SAO CẦN: hai người chỉ chung 1 phim, cùng chấm 5 sao -> cosine = 1.0
                  "giống hệt nhau"! Nhưng đó là ngẫu nhiên, không phải cùng gu.
                  Công thức: S = S * (n_chung / (n_chung + shrinkage))
                  -> cặp có nhiều dữ liệu chung thì gần như không bị phạt,
                     cặp có ít dữ liệu chung thì bị kéo về 0.
                  ĐÂY LÀ THÍ NGHIỆM NÂNG CAO, làm nếu còn thời gian. Kết quả thường tốt lên rõ.
    """

    def __init__(self, k=20, metric="cosine", mode="item_based",
                 norm="none", shrinkage=0.0):
        self.k = k
        self.metric = metric
        self.mode = mode
        self.norm = norm
        self.shrinkage = shrinkage
        self.name = f"KNN({mode}, {metric}, k={k}, norm={norm})"

    def fit(self, X):
        """
        GỢI Ý CÁC BƯỚC:
          1. self.X = X.tocsr();  Xd = self.X.toarray()
          2. nếu self.norm != "none" -> Xd = normalize(Xd, self.norm)
          3. V = Xd nếu user_based, ngược lại V = Xd.T          <- chỗ quyết định 2 kiểu
          4. self.S = get_similarity(V, V, metric=self.metric)   <- gọi hàm của B
          5. (tùy chọn) áp shrinkage
          6. np.fill_diagonal(self.S, -np.inf)
             VÌ SAO: không thì mỗi người là láng giềng giống nhất của chính mình
             -> gợi ý toàn thứ họ đã xem -> vô dụng.
          7. self._fallback = PopularityRecommender().fit(self.X)   <- dự phòng cold-start
          8. return self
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
        self.S = get_similarity(V, V, metric=self.metric)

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
        GỢI Ý CÁC BƯỚC:
          1. da_co = self._da_tuong_tac(user_idx)
          2. COLD-START: nếu len(da_co) == 0 -> người dùng mới, không tính được gu
             -> return self._fallback.recommend(user_idx, n)
             (Ghi lại BAO NHIÊU % người dùng rơi vào trường hợp này -> đưa vào báo cáo)
          3. diem = self._diem_user_based(u)  hoặc  self._diem_item_based(u)
          4. diem[list(da_co)] = -np.inf      <- không gợi ý lại thứ đã có
          5. lấy top n:
             top = np.argpartition(-diem, n)[:n]     <- nhanh hơn argsort (O(n) vs O(n log n))
             top = top[np.argsort(-diem[top])]       <- rồi mới sắp thứ tự n cái đó
          6. TRƯỜNG HỢP KHÓ: không đủ n (người dùng ở góc khuất, không có láng giềng nào)
             -> bù thêm bằng self._fallback. Hàm PHẢI LUÔN trả đủ n phần tử,
                nếu không Precision@10 sẽ tính sai.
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
        CÔNG THỨC:
            điểm(sản phẩm j) = Σ_v [ giống(u,v) × điểm_v_chấm_j ] / Σ_v |giống(u,v)|
        với v chạy qua k người giống u nhất.

        Nói bằng tiếng Việt: TRUNG BÌNH CÓ TRỌNG SỐ điểm của k người giống u nhất.
        Người càng giống u thì ý kiến càng nặng ký.

        GỢI Ý:
          - s = self.S[u]  -> độ giống của u với mọi người
          - lấy k người cao nhất: np.argpartition(-s, k-1)[:k]
          - w = s[hang_xom], rồi w = np.maximum(w, 0)
            VÌ SAO bỏ số âm: cosine âm = "ngược gu". Người ngược gu với bạn
            thì ý kiến của họ nên bỏ đi, chứ không phải "làm ngược lại họ".
          - R = self.X[hang_xom].toarray()   -> (k, n_items)
          - tử = w @ R
          - mẫu = |w| @ (R > 0)              <- chỉ tính người ĐÃ chấm sản phẩm đó
          - chia: np.divide(tử, mẫu, out=np.zeros_like(tử), where=mẫu > 0)
            BẪY: mẫu = 0 khi không ai trong k người chấm sản phẩm đó -> phải dùng `where`,
                 nếu không sẽ ra NaN và lan ra toàn bộ kết quả.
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
        CÔNG THỨC:
            điểm(sản phẩm j) = Σ_i [ giống(j,i) × điểm_u_chấm_i ] / Σ_i |giống(j,i)|
        với i chạy qua các sản phẩm u ĐÃ thích.

        Nói bằng tiếng Việt: j càng giống những thứ u từng thích -> điểm càng cao.

        GỢI Ý:
          - hang_u = self.X[u].toarray().ravel()
          - da_thich = np.where(hang_u > 0)[0]
          - tử, mẫu = hai mảng zeros(n_items)
          - với mỗi i trong da_thich:
              lấy k sản phẩm giống i nhất
              tử[hàng_xóm]  += w * hang_u[i]     <- điểm u chấm cho i làm trọng số
              mẫu[hàng_xóm] += |w|
          - chia như trên

        LƯU Ý: vòng for này chạy qua các sản phẩm u đã thích (thường vài chục),
        không phải toàn bộ kho hàng -> chấp nhận được. Nhưng nếu muốn nhanh hơn
        thì vectorize được -> thử xem, và ghi thời gian vào log.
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
