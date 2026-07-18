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
        # TODO(D)
        raise NotImplementedError("D chưa làm PopularityRecommender.fit()")

    def recommend(self, user_idx, n=10):
        # TODO(D)
        raise NotImplementedError("D chưa làm PopularityRecommender.recommend()")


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
        # TODO(D)
        raise NotImplementedError("D chưa làm RandomRecommender.fit()")

    def recommend(self, user_idx, n=10):
        # TODO(D)
        raise NotImplementedError("D chưa làm RandomRecommender.recommend()")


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
        # TODO(C)
        raise NotImplementedError("C chưa làm KNNRecommender.fit()")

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
        # TODO(C)
        raise NotImplementedError("C chưa làm KNNRecommender.recommend()")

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
        # TODO(C)
        raise NotImplementedError("C chưa làm _diem_user_based()")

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
        # TODO(C)
        raise NotImplementedError("C chưa làm _diem_item_based()")
