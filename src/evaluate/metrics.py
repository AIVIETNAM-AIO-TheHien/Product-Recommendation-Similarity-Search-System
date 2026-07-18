"""
Đánh giá: "hệ thống có tốt không, tốt đến mức nào".   ==> BÀI CỦA THÀNH VIÊN D <==

Bám sát Module 02: Statistics (thống kê mô tả, confidence interval, hypothesis testing).

TIN VUI CHO BẠN: bạn KHÔNG phải chờ C.
Cả 3 recommender cùng interface, nên bạn viết evaluate() rồi test ngay bằng
RandomRecommender và PopularityRecommender của chính bạn. Tuần 1 xong khung.
Tuần 2 C nộp KNN thì chỉ việc cắm vào, không sửa gì.
"""

import numpy as np
import scipy.sparse as sp
from scipy import stats


# =============================================================================
# BÀI 1 — CHIA TRAIN / TEST
# =============================================================================

def train_test_split_temporal(X, T, test_ratio=0.2, min_test=1):
    """
    Với MỖI người dùng: sắp các tương tác theo THỜI GIAN,
    80% đầu -> train (để học), 20% cuối -> test (để chấm điểm).

    ==> KHÔNG ĐƯỢC DÙNG train_test_split CỦA SKLEARN. KHÔNG CHIA NGẪU NHIÊN. <==

    VÌ SAO — đọc kỹ, đây là câu giám khảo sẽ hỏi:
      Chia ngẫu nhiên = model được nhìn thấy hành vi THÁNG 12 để đoán hành vi THÁNG 3.
      Tức là dùng tương lai đoán quá khứ. Kết quả sẽ đẹp GIẢ TẠO.
      Ngoài đời không có chuyện đó — bạn chỉ có quá khứ.
      Đây là lỗi kinh điển của đồ án recommender, và rất dễ bị hỏi lộ.

    GỢI Ý:
      - X = X.tocsr(); T = T.tocsr()
      - với mỗi u: cols = X[u].indices, vals = X[u].data
      - lấy thời gian: times = np.array([T[u, c] for c in cols])
      - thu_tu = np.argsort(times)      -> cũ đến mới
      - cắt: n_te = int(round(len(cols) * test_ratio))
      - BẪY: người dùng có 3 tương tác -> 20% = 0.6 -> làm tròn = 1.
             Nhưng người có 1 tương tác thì sao? Cắt đi thì train rỗng.
             -> phải xử lý: nếu quá ít dữ liệu thì dồn hết vào train, test rỗng.
      - gom rows/cols/vals rồi dựng lại 2 csr_matrix CÙNG SHAPE với X

    Trả về (X_train, X_test)
    """
    # TODO(D)
    raise NotImplementedError("D chưa làm train_test_split_temporal()")


def lay_do_thich(X_test, u, nguong=None):
    """
    Trong phần test, người u thực sự THÍCH những sản phẩm nào?

    nguong=None -> mọi tương tác đều tính là thích  (hợp với dữ liệu MUA HÀNG:
                   đã bỏ tiền mua tức là thích)
    nguong=4.0  -> chỉ tính khi chấm >= 4 sao       (hợp với dữ liệu ĐÁNH GIÁ:
                   chấm 1 sao là đã xem nhưng GHÉT -> gợi ý thứ họ ghét không phải thành công)

    ==> QUYẾT ĐỊNH NÀY ẢNH HƯỞNG LỚN ĐẾN MỌI CON SỐ. Chốt với cả team, ghi vào báo cáo. <==

    GỢI Ý: hang = X_test[u]; dùng hang.indices và hang.data
    """
    # TODO(D)
    raise NotImplementedError("D chưa làm lay_do_thich()")


# =============================================================================
# BÀI 2 — CÁC THƯỚC ĐO
# =============================================================================

def danh_gia(rec, X_test, k=10, nguong=None, tra_ve_tung_nguoi=False):
    """
    Chạy recommender trên mọi người dùng có dữ liệu test, trả về dict kết quả.

    BỐN THƯỚC ĐO — hiểu ý nghĩa trước khi code:

      Precision@k : trong k thứ gợi ý, bao nhiêu % đúng?
                    = số_trúng / k
                    -> "gợi ý của mình có SẠCH không"

      Recall@k    : trong tất cả thứ người đó thích, bắt được bao nhiêu %?
                    = số_trúng / số_thứ_họ_thích
                    -> "gợi ý của mình có BỎ SÓT không"

      HitRate@k   : bao nhiêu % người dùng có ÍT NHẤT 1 gợi ý đúng?
                    -> dễ hiểu nhất khi thuyết trình cho người không chuyên

      Coverage    : hệ thống chạm được bao nhiêu % kho hàng?
                    = số sản phẩm KHÁC NHAU từng được gợi ý / tổng số sản phẩm
                    -> THẤP = chỉ quanh quẩn vài món hot (popularity bias).
                       Baseline Popularity sẽ có coverage cực thấp (~1%).
                       Đây là điểm YẾU của baseline mà KNN nên thắng
                       -> một góc so sánh hay cho báo cáo, ngoài precision.

    GỢI Ý:
      - duyệt mọi u, bỏ qua u không có dữ liệu test (thich rỗng)
      - goi_y = [i for i, _ in rec.recommend(u, k)]
      - trung = len(set(goi_y) & thich)
      - gom vào list rồi np.mean

    BẪY Precision: chia cho k hay chia cho len(goi_y)?
      -> chia cho k. Vì nếu recommender lười trả về 3 cái thay vì 10, chia cho 3
         sẽ cho nó điểm cao oan. Đó cũng là lý do C phải LUÔN trả đủ n.

    tra_ve_tung_nguoi=True -> trả thêm mảng precision của TỪNG người dùng
      -> cần cho paired t-test ở dưới. Đặt vào key "_precision_tung_nguoi".
    """
    # TODO(D)
    raise NotImplementedError("D chưa làm danh_gia()")


# =============================================================================
# BÀI 3 — THỐNG KÊ (phần nối với Statistics của Module 02)
# =============================================================================

def khoang_tin_cay(mau, muc=0.95):
    """
    Khoảng tin cậy 95% cho giá trị trung bình.

    VÌ SAO CẦN: "Precision@10 = 0.113" là trung bình của ~6.000 người dùng,
    mỗi người một con số. Nói "0.113" mà không nói sai số là báo cáo thiếu.
    Nói "0.113 ± 0.004" mới là báo cáo có cơ sở.

    GỢI Ý: stats.sem(mau) cho sai số chuẩn, stats.t.ppf((1+muc)/2, n-1) cho hệ số t.
           bien = se * t;  trả về (trung_bình - bien, trung_bình + bien)
    """
    # TODO(D)
    raise NotImplementedError("D chưa làm khoang_tin_cay()")


def so_sanh_hai_mo_hinh(p_a, p_b, ten_a="Mô hình A", ten_b="Mô hình B"):
    """
    Hai mô hình chênh nhau 0.004. Khác biệt đó THẬT hay chỉ do may rủi?

    ==> ĐÂY LÀ SLIDE PHÂN BIỆT PROJECT CÓ CHIỀU SÂU VỚI PROJECT CHẠY CHO CÓ. <==
    Rất nhiều nhóm nói "mô hình A tốt hơn vì 0.113 > 0.109" mà không kiểm định.
    Chênh 0.004 hoàn toàn có thể là nhiễu.

    DÙNG PAIRED t-test (stats.ttest_rel), KHÔNG dùng t-test thường (ttest_ind).
    VÌ SAO: cùng một tập người dùng được chấm bởi CẢ HAI mô hình.
      -> so sánh theo CẶP (người 1 với mô hình A vs người 1 với mô hình B)
      -> khử được biến thiên giữa người này với người kia
      -> mạnh hơn nhiều, phát hiện được khác biệt nhỏ hơn.
    Đây là một điểm đáng giải thích trong báo cáo, cho thấy team hiểu thống kê.

    GỢI Ý:
      - assert len(p_a) == len(p_b)   <- bắt buộc cùng tập người dùng
      - t, p_value = stats.ttest_rel(p_a, p_b)
      - hieu = p_a - p_b;  ci = khoang_tin_cay(hieu)
      - Cohen's d = hieu.mean() / hieu.std(ddof=1)
        VÌ SAO CẦN d: p-value trả lời "khác biệt có THẬT không",
        d trả lời "khác biệt có LỚN không". Hai câu hỏi KHÁC NHAU.
        Với 6.000 người dùng, chênh 0.001 cũng có thể ra p < 0.001 (có thật)
        nhưng d = 0.02 (nhỏ đến mức vô nghĩa thực tế).

    Trả về dict, quan trọng nhất là key "ket_luan" — một câu tiếng Việt đọc được.
    NHỚ: p >= 0.05 thì phải viết "KHÔNG đủ bằng chứng để nói hai mô hình khác nhau",
         KHÔNG được viết "hai mô hình như nhau". Hai câu đó khác nhau về logic.
    """
    # TODO(D)
    raise NotImplementedError("D chưa làm so_sanh_hai_mo_hinh()")


# =============================================================================
# BÀI 4 — PHÂN TÍCH LỖI
# =============================================================================

def phan_tich_loi(rec, X_train, X_test, k=10, nguong=None, n_nhom=4):
    """
    Hệ thống gợi ý DỞ cho ai?

    Ý TƯỞNG: chia người dùng thành n_nhom theo SỐ LƯỢNG dữ liệu họ có trong train,
    rồi xem nhóm nào bị gợi ý tệ nhất.

    KẾT QUẢ GẦN NHƯ CHẮC CHẮN: người có ÍT dữ liệu -> gợi ý TỆ.
    Đó là cold-start problem. Ai cũng biết nó tồn tại, nhưng ĐO ĐƯỢC nó bằng số
    và nói được "[X]% người dùng của chúng em nhận gợi ý kém chất lượng"
    -> đó là điểm cộng lớn.

    GỢI Ý:
      - so_luot = np.asarray((X_train > 0).sum(axis=1)).ravel()
      - với mỗi u có dữ liệu test: tính precision, ghi vào list dict
      - df = pd.DataFrame(...)
      - df["nhom"] = pd.qcut(df["so_luot_train"], n_nhom, labels=[...], duplicates="drop")
        (qcut chia theo PHÂN VỊ -> mỗi nhóm số người gần bằng nhau.
         Đừng dùng cut -> chia theo khoảng đều -> long-tail sẽ dồn hết vào 1 nhóm)
      - df.groupby("nhom", observed=True).agg(...)

    THỬ THÊM (nếu còn thời gian): chia theo góc khác xem sao?
      - theo độ "đại chúng" của gu: người thích đồ ngách có bị gợi ý tệ hơn không?
      - theo độ khắt khe khi chấm điểm?
    """
    # TODO(D)
    raise NotImplementedError("D chưa làm phan_tich_loi()")
