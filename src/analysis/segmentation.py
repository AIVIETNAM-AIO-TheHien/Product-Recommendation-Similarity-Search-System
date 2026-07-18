"""
PHÂN LOẠI KIỂU NGƯỜI DÙNG bằng K-Means.   ==> TÙY CHỌN — làm nếu còn thời gian <==

KHÔNG bắt buộc cho recommendation. Nhưng đáng làm vì:
  1. K-Means nằm trong syllabus Module 02 -> ăn thêm điểm phạm vi kiến thức
  2. Trả lời được "gu người dùng có mấy kiểu?" -> insight kinh doanh
  3. Nối thẳng với Project 2.2 (Customer Segmentation) của chương trình
  4. Tự viết bằng Numpy = khoe thêm Linear Algebra

KHÔNG dùng sklearn.KMeans. Tự viết. Sklearn chỉ để kiểm chứng inertia ở cuối.
"""

import numpy as np
import pandas as pd

from src.similarity.metrics import normalize


# =============================================================================
# BÀI 1 — K-MEANS TỰ VIẾT
# =============================================================================

def kmeans(X, k, max_iter=100, tol=1e-4, seed=42, n_init=10):
    """
    Chia n điểm thành k cụm.

    THUẬT TOÁN (lặp tới khi ổn định):
      1. Chọn k tâm cụm ban đầu
      2. GÁN   : mỗi điểm về tâm gần nhất
      3. CẬP NHẬT: dời mỗi tâm về TRUNG BÌNH các điểm thuộc nó
      4. Lặp 2-3 tới khi tâm gần như không dịch nữa

    Trả về (nhan, tam, inertia)
      nhan    : (n,)    mỗi điểm thuộc cụm nào
      tam     : (k, d)  tọa độ k tâm
      inertia : Σ khoảng cách² từ mỗi điểm tới tâm của nó (nhỏ = cụm chặt)

    GỢI Ý BƯỚC GÁN: dùng lại mẹo của bài Euclid!
        d² = ||x||² + ||c||² - 2·x·c
        d2 = (np.sum(X**2, axis=1)[:, None]
              + np.sum(tam**2, axis=1)[None, :]
              - 2 * X @ tam.T)
        nhan = np.argmin(d2, axis=1)
    -> cùng một đẳng thức đại số dùng được ở 2 chỗ. Đáng nhắc trong báo cáo.

    BẪY 1 — CỤM RỖNG: nếu không điểm nào thuộc cụm j thì mean của mảng rỗng = NaN,
      NaN lan ra toàn bộ. Phải xử lý: đặt lại tâm j vào điểm xa nhất chẳng hạn.

    BẪY 2 — n_init: K-Means dễ KẸT ở nghiệm tồi tùy tâm ban đầu.
      -> chạy lại n_init lần với seed khác nhau, giữ kết quả có inertia NHỎ NHẤT.
      Thử n_init=1 vs n_init=10 xem kết quả chênh bao nhiêu -> ghi vào log.
    """
    # TODO
    raise NotImplementedError("chưa làm kmeans()")


def _kmeans_plusplus(X, k, rng):
    """
    Chọn tâm ban đầu THÔNG MINH (k-means++):
      - tâm đầu: chọn ngẫu nhiên
      - các tâm sau: ưu tiên chọn điểm XA các tâm đã có
        (xác suất chọn tỉ lệ với khoảng cách² tới tâm gần nhất)

    Tốt hơn hẳn chọn ngẫu nhiên hoàn toàn. Đây là cải tiến kinh điển, đáng nói trong báo cáo.

    GỢI Ý:
      d2 = np.min([np.sum((X - c)**2, axis=1) for c in tam], axis=0)
      prob = d2 / d2.sum()
      tam.append(X[rng.choice(n, p=prob)])
    BẪY: d2.sum() == 0 (mọi điểm trùng nhau) -> chia 0.
    """
    # TODO
    raise NotImplementedError("chưa làm _kmeans_plusplus()")


# =============================================================================
# BÀI 2 — CHỌN SỐ CỤM
# =============================================================================

def silhouette(X, nhan, mau_toi_da=2000, seed=42):
    """
    Điểm Silhouette cho mỗi điểm:
        a = khoảng cách TB tới các điểm CÙNG cụm
        b = khoảng cách TB tới cụm KHÁC gần nhất
        s = (b - a) / max(a, b)

      gần +1 : phân cụm rất rõ
      gần  0 : các cụm chồng lấn
      âm     : điểm bị gán sai cụm

    Trả về trung bình s của mọi điểm.

    BẪY: phải tính khoảng cách MỌI CẶP -> O(n²). Với 6.000 người = 36 triệu ô, chậm.
    -> lấy mẫu ngẫu nhiên mau_toi_da điểm nếu n lớn. Ghi rõ trong báo cáo là đã lấy mẫu.
    """
    # TODO
    raise NotImplementedError("chưa làm silhouette()")


def chon_so_cum(X, k_range=range(2, 11), seed=42):
    """
    So sánh 2 cách chọn số cụm:

      ELBOW      : vẽ inertia theo k, tìm "khuỷu tay" — chỗ đường cong gãy.
                   -> CHỦ QUAN. Mỗi người nhìn ra một chỗ khác nhau.
                      Và inertia LUÔN giảm khi k tăng (k = n thì inertia = 0),
                      nên không thể chỉ chọn k cho inertia nhỏ nhất.

      SILHOUETTE : có con số cụ thể, chọn k cho điểm cao nhất.
                   -> KHÁCH QUAN hơn.

    ==> BÁO CÁO PHẢI ĐƯA CẢ HAI và nói rõ vì sao chốt k đó. <==
    Nếu hai cách cho k khác nhau -> đó là chất liệu thảo luận TỐT, không phải vấn đề.

    Trả về (df, k_tot)
    """
    # TODO
    raise NotImplementedError("chưa làm chon_so_cum()")


# =============================================================================
# BÀI 3 — ĐẶC TRƯNG + DIỄN GIẢI
# =============================================================================

def tao_dac_trung_nguoi_dung(X, items=None):
    """
    Biến mỗi người dùng thành vector đặc trưng ĐỂ PHÂN NHÓM.

    ĐỪNG dùng thẳng hàng của ma trận: 3.700 chiều toàn số 0, K-Means sẽ vô nghĩa
    (curse of dimensionality — mọi điểm cách nhau gần như bằng nhau).
    -> ép về vài chiều CÓ Ý NGHĨA GIẢI THÍCH ĐƯỢC.

    GỢI Ý 4 ĐẶC TRƯNG (tự nghĩ thêm nếu muốn):
      1. Mức độ hoạt động  = số lượt tương tác
         -> dùng np.log1p() vì phân bố lệch nặng (long-tail):
            đa số người có ~20 lượt, vài người có ~2000. Không log thì vài người
            đó sẽ chi phối toàn bộ phân cụm.
      2. Điểm chấm TB      = tổng điểm / số lượt   (BẪY: chia 0 nếu ai đó không có lượt nào)
      3. Độ dao động điểm  = std điểm họ chấm      (người khắt khe vs người dễ tính)
      4. Gu đại chúng      = độ phổ biến TB của những thứ họ thích
         -> người thích đồ hot vs người thích đồ ngách. Cũng nên log1p.

    Trả về (F, ten_cot)
    """
    # TODO
    raise NotImplementedError("chưa làm tao_dac_trung_nguoi_dung()")


def phan_nhom(X, k=4, seed=42):
    """
    Chạy toàn bộ: tạo đặc trưng -> chuẩn hóa -> K-Means -> bảng diễn giải.

    ==> CHUẨN HÓA LÀ BẮT BUỘC, và đây là chỗ NỐI VỚI THÍ NGHIỆM CỦA B: <==
    K-Means dựa trên khoảng cách Euclid. Cột "số lượt" (0-2000) sẽ NUỐT CHỬNG
    cột "điểm TB" (1-5) nếu không chuẩn hóa -> phân cụm chỉ theo mỗi số lượt.
    Đây chính là kết luận từ thí nghiệm scaling của B, áp dụng lại ở một bài toán khác.
    -> Trong báo cáo, nối hai phần này lại. Cho thấy team hiểu chứ không chỉ làm theo.

    THỬ ĐI: chạy phan_nhom KHÔNG chuẩn hóa xem ra gì. Kết quả sẽ minh họa rất rõ.

    Trả về (nhan, tom_tat_dataframe)
    """
    # TODO
    raise NotImplementedError("chưa làm phan_nhom()")


def dat_ten_nhom(tom_tat):
    """
    Đặt TÊN cho các nhóm — đây mới là phần có giá trị kinh doanh.
    "Nhóm 0, Nhóm 1, Nhóm 2" thì vô nghĩa.
    "Khách sộp gu ngách" / "Khách vãng lai chạy hot trend" mới dùng được.

    ==> KHÔNG CÓ CÔNG THỨC. Team phải NHÌN BẢNG rồi tự đặt tên. <==
    Đây là phần con người phải làm, không tự động hóa được. Và cũng là phần
    giám khảo đánh giá cao nhất, vì nó cho thấy team hiểu dữ liệu chứ không chỉ chạy hàm.

    Với mỗi nhóm, tự hỏi: nhóm này khác 3 nhóm kia ở điểm nào RÕ NHẤT?
    Rồi đặt tên theo điểm đó. Và quan trọng hơn: nhóm này thì nên gợi ý kiểu gì?

    Trả về DataFrame có thêm cột "Tên nhóm".
    """
    # TODO
    raise NotImplementedError("chưa làm dat_ten_nhom()")
