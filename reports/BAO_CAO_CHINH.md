# BÁO CÁO — Product Recommendation & Similarity Search System
### AIO Conquer 2026 · Module 02 · Team [tên] · [ngày]

> **Cách dùng file này:** đây là khung. Mỗi thành viên điền phần của mình.
> Chỗ `[...]` là chỗ điền. Số liệu lấy từ `reports/bang_ket_qua.md` (do `run_experiments.py` sinh ra).
>
> **Nguyên tắc xuyên suốt:** mỗi con số phải kèm một câu GIẢI THÍCH. Bảng không có diễn giải = bảng vô nghĩa.

---

## 1. Bài toán  *(Tech Lead)*

**Một câu:** Cho một người dùng đã từng đánh giá/mua một số sản phẩm, gợi ý 10 sản phẩm họ có khả năng thích nhất.

**Vì sao chọn đề tài này:** [1–2 câu]

**Phạm vi — làm gì:**
- [ ] Dọn dữ liệu + phân tích khám phá + SQL analytics
- [ ] Tự cài 3 công thức đo độ giống nhau bằng Numpy
- [ ] KNN recommendation (user-based & item-based)
- [ ] Đánh giá có baseline + kiểm định thống kê
- [ ] Phân tích lỗi
- [ ] Demo notebook

**Phạm vi — KHÔNG làm và vì sao:** không xây hệ thống production (API, database vận hành, CI/CD, monitoring). Lý do: tài liệu Module 02 mục II.3 liệt kê đây là hướng vượt phạm vi, và các kỹ năng đó không nằm trong danh sách kiến thức của module (mục II.1). Team chọn dồn thời gian vào chiều sâu phân tích.

---

## 2. Dữ liệu  *(Thành viên A)*

**Dataset:** Online Retail — https://archive.ics.uci.edu/dataset/352/online+retail (UCI, 2010-2011, hóa đơn bán lẻ thật)

| Chỉ số | Giá trị |
|---|---|
| Số người dùng | 4074 |
| Số sản phẩm | 3145 |
| Số tương tác | 264510 |
| Mật độ | 2.06% |
| Khoảng thời gian | 2010-12-01 đến 2011-12-09 |

**Đã lọc bỏ gì và vì sao:**
- CustomerID thiếu: 24.9% — lý do: không biết ai mua thì không gợi ý cá nhân hóa được.
- Quantity <= 0 (hàng trả lại): 2.2% — không phải hành vi mua thật.
- InvoiceNo bắt đầu 'C' (hóa đơn hủy): 0.0% (đã bị lọc trùng ở bước Quantity, vì hóa đơn hủy luôn có Quantity âm).
- Mã không phải sản phẩm (BANK CHARGES, C2, DOT, M, POST — kiểm tra Description để phân biệt với mã thật như PADS): 0.4%.
- UnitPrice <= 0: 0.0%.
- Gộp trùng cùng user-item, giữ timestamp lần mua đầu (để chia train/test đúng theo thời gian).
- k-core (bỏ user/item < 5 tương tác, lặp tới ổn định): 0.6%.

**Nhận xét từ EDA — 3 điều đáng chú ý:**
1. **Dữ liệu cực thưa:** chỉ 2.06% ô có dữ liệu. Nếu lưu dạng ma trận thường (dense) sẽ tốn ~97.8 MB chỉ để chứa gần như toàn số 0, trong khi sparse chỉ lưu đúng 264510 giá trị — bắt buộc phải dùng `scipy.sparse`.
2. **Phân bố long-tail:** top 20% sản phẩm phổ biến nhất chiếm 55.7% tổng lượt tương tác. Hệ quả: baseline "gợi ý đồ phổ biến" (Popularity) sẽ mạnh bất ngờ, KNN cần chứng minh thắng được baseline này mới có giá trị thực sự.
3. **Phân bố mức độ hoạt động của user không đều:** ~11.3% user (461/4074) chỉ mua 5-10 sản phẩm — nhóm gần ngưỡng cold-start, khó gợi ý chính xác; ngược lại ~41% user (1666/4074) mua trên 50 sản phẩm — nhóm dữ liệu dồi dào.

**3 truy vấn SQL và insight:**

```sql
-- 1. San pham nao duoc nhieu khach hang mua nhat?
SELECT item_id, COUNT(DISTINCT user_id) AS so_nguoi_mua
FROM ratings
GROUP BY item_id
ORDER BY so_nguoi_mua DESC
LIMIT 10
```
→ *Insight: sản phẩm `22423` dẫn đầu với 869 người mua — khớp hoàn toàn với kết quả tính bằng Numpy ở phần long-tail, xác nhận chéo 2 cách tính.*

```sql
-- 2. Da so khach hang mua nhieu hay it san pham?
SELECT
  CASE
    WHEN so_sp BETWEEN 5 AND 10 THEN '5-10'
    WHEN so_sp BETWEEN 11 AND 20 THEN '11-20'
    WHEN so_sp BETWEEN 21 AND 50 THEN '21-50'
    ELSE '50+'
  END AS nhom_so_san_pham,
  COUNT(*) AS so_user
FROM (
  SELECT user_id, COUNT(item_id) AS so_sp
  FROM ratings
  GROUP BY user_id
) AS dem_user
GROUP BY nhom_so_san_pham
ORDER BY MIN(so_sp)
```
→ *Insight: ~11.3% user chỉ mua 5-10 sản phẩm (gần ngưỡng cold-start), ~41% user mua trên 50 sản phẩm (khách quen, dữ liệu dồi dào).*

```sql
-- 3. Hoat dong mua sam co deu theo thoi gian khong?
SELECT strftime('%Y-%m', timestamp) AS thang, COUNT(*) AS so_luot_mua
FROM ratings
GROUP BY thang
ORDER BY thang
```
→ *Insight: lượt mua tăng mạnh cuối năm (9-11/2011, mùa lễ hội), nhưng tháng 12/2011 giảm mạnh KHÔNG phải do xu hướng thật mà vì dữ liệu bị cắt giữa tháng (chỉ đến 09/12/2011) — cần lưu ý khi D chia train/test theo thời gian.*

---

## 3. Các hướng đã thử  *(cả team — PHẦN QUAN TRỌNG)*

> Chương trình chấm điểm ở chỗ này. Đừng nhảy thẳng vào KNN mà không cho thấy đã cân nhắc gì.

Tuần 1, cả team cùng chạy 4 hướng trên **cùng dữ liệu, cùng thước đo**:

| Hướng | Ai làm | Ý tưởng | Precision@10 |
|---|---|---|---|
| Random | D | Gợi ý bừa — sàn dưới | [ ] |
| Popularity | D | Top 10 bán chạy cho mọi người | [ ] |
| Content-based | A | Gợi ý thứ giống cái đã thích (theo thể loại) | [ ] |
| User-based KNN | C | "Người giống bạn cũng thích..." | [ ] |
| Item-based KNN | B | "Ai thích A cũng thích B" | [ ] |

**Chốt hướng chính: [tên hướng]**
**Vì sao:** [dựa trên số liệu, không phải cảm tính]

---

## 4. Phương pháp  *(Thành viên B + C)*

### 4.1. Biểu diễn dữ liệu

[Mỗi người dùng / sản phẩm được biến thành vector như thế nào]

### 4.2. Ba công thức đo độ giống nhau *(B)*

| Công thức | Ý nghĩa | Đặc điểm |
|---|---|---|
| Euclidean | Đường chim bay | Nhạy với độ lớn |
| Manhattan | Đi theo ô bàn cờ | Ít nhạy với giá trị ngoại lai hơn Euclidean |
| Cosine | Góc giữa hai vector | **Bỏ qua độ lớn**, chỉ quan tâm hướng |

**Điểm đáng nói:** Cosine coi người chấm [5,4,5] và người chấm [2,1,2] là "rất giống" (cùng gu, khác thói quen chấm điểm), còn Euclidean coi họ "rất khác". Với recommendation, [nhận định của team dựa trên kết quả].

**Kiểm chứng:** cả 3 công thức tự viết được đối chiếu với `sklearn.metrics.pairwise`, sai số < 1e-8. Xem `tests/test_metrics.py`.

**Vectorization:** dùng đẳng thức `||x-y||² = ||x||² + ||y||² - 2x·y` để tính toàn bộ ma trận khoảng cách bằng một phép nhân ma trận, thay vì 2 vòng lặp lồng nhau. [Nhanh hơn bao nhiêu lần — đo đi, con số này ấn tượng].

### 4.3. Logic gợi ý *(C)*

**Công thức tính điểm (item-based):**
```
điểm(sản phẩm j) = Σ_i [ độ_giống(j, i) × điểm_user_chấm_i ] / Σ_i |độ_giống(j, i)|
```
với i chạy qua các sản phẩm user đã thích.

**Các quyết định thiết kế:**
- **Chọn k = [ ]** vì [dựa vào bảng quét k].
- **Không gợi ý lại thứ đã xem/mua.**
- **Cold-start:** người dùng chưa có lịch sử → không tính được gu → trả về baseline phổ biến. [Bao nhiêu % người dùng rơi vào trường hợp này?]

---

## 5. Đánh giá  *(Thành viên D)*

### 5.1. Thiết kế đánh giá

**Chia train/test theo THỜI GIAN, không ngẫu nhiên:** với mỗi người dùng, 80% tương tác đầu (theo thời gian) → train, 20% cuối → test.

> Vì sao quan trọng: chia ngẫu nhiên = dùng tương lai để đoán quá khứ. Kết quả sẽ đẹp giả tạo. Đây là lỗi kinh điển của đồ án recommender.

**Thước đo:**
- **Precision@10** — trong 10 gợi ý, bao nhiêu % đúng? *(gợi ý có sạch không)*
- **Recall@10** — trong tất cả thứ họ thích, bắt được bao nhiêu %? *(có bỏ sót không)*
- **HitRate@10** — bao nhiêu % người có ít nhất 1 gợi ý đúng?
- **Coverage** — hệ thống chạm được bao nhiêu % kho hàng? *(thấp = popularity bias)*

**Baseline:** gợi ý 10 sản phẩm phổ biến nhất cho mọi người.
> Đây là bài kiểm tra sống còn. Rất nhiều recommender phức tạp thua baseline này.

### 5.2. Kết quả chính

[Dán bảng từ `reports/bang_ket_qua.md`]

**Đọc bảng:**
- **Metric nào thắng:** [ ] — vì [ ]
- **Chuẩn hóa có quan trọng không:** [ ] — [số liệu]
- **k tối ưu:** [ ] — [k nhỏ quá thì nhiễu, k lớn quá thì trung bình hóa mất cá tính]
- **User-based vs Item-based:** [ ] — [ ]

### 5.3. Kiểm định thống kê

> Hai mô hình chênh 0.004 — khác biệt đó THẬT hay chỉ do may rủi?

Dùng **paired t-test** (cùng tập người dùng được chấm bởi cả hai mô hình).

| So sánh | Chênh lệch | KTC 95% | p-value | Kết luận |
|---|---|---|---|---|
| [tốt nhất] vs Baseline | [ ] | [ ] | [ ] | [ ] |
| Có vs không chuẩn hóa | [ ] | [ ] | [ ] | [ ] |

**Diễn giải:** [ ]

### 5.4. Phân tích lỗi — hệ thống gợi ý dở cho AI?

[Dán bảng phân tích theo nhóm lượng dữ liệu]

**Phát hiện:** [Thường là: người có ít dữ liệu → gợi ý tệ hơn hẳn. Đây là cold-start problem, đo được bằng số.]

**Ý nghĩa thực tế:** [Nếu triển khai thật, [X]% người dùng sẽ nhận gợi ý kém chất lượng. Cần cơ chế xử lý riêng cho nhóm này.]

---

## 6. *(Tùy chọn)* Phân nhóm người dùng bằng K-Means

**Câu hỏi:** người dùng chia được thành mấy kiểu gu?

**Đặc trưng dùng để phân nhóm:** mức độ hoạt động, điểm chấm trung bình, độ dao động điểm, gu đại chúng.
*Lưu ý: bắt buộc chuẩn hóa — K-Means dựa trên khoảng cách Euclid, cột "số lượt" (0–2000) sẽ nuốt chửng cột "điểm TB" (1–5) nếu không. Đây chính là kết luận từ thí nghiệm của B, áp dụng lại.*

**Chọn số cụm:**

| k | Inertia | Silhouette |
|---|---|---|
| [ ] | [ ] | [ ] |

Elbow gợi ý k = [ ], Silhouette gợi ý k = [ ]. Team chọn **k = [ ]** vì [ ].

**Các nhóm tìm được:**

| Nhóm | Tên | Tỷ lệ | Đặc điểm | Gợi ý hành động |
|---|---|---|---|---|
| 0 | [ ] | [ ]% | [ ] | [ ] |

---

## 7. Demo

[Link notebook. Kịch bản: chọn 1 người dùng → xem lịch sử của họ → xem 10 gợi ý → giải thích "vì bạn đã thích X nên gợi ý Y"]

---

## 8. Nhận xét và bài học

**Kết luận chính:** [3–4 gạch đầu dòng, mỗi cái dựa trên số liệu cụ thể]

**Điều bất ngờ nhất:** [Phần này giám khảo thích nghe. Ví dụ: "baseline mạnh hơn chúng em tưởng", hoặc "chuẩn hóa làm kết quả TỆ đi, ngược với dự đoán, vì..."]

**Hạn chế:**
- [ ] Chỉ đánh giá offline, chưa có người dùng thật
- [ ] Cold-start chưa xử lý tốt
- [ ] [ ]

**Nếu có thêm thời gian:** [ ]

---

## 9. Phân công và đóng góp

| Thành viên | Vai | Deliverable | Bằng chứng |
|---|---|---|---|
| [tên] | Tech Lead | Kiến trúc, INTERFACE, tích hợp | [PR / commit] |
| [tên] | A — Dữ liệu | EDA notebook, SQL analytics, ma trận | [ ] |
| [tên] | B — Similarity | 3 công thức + test, similarity report | [ ] |
| [tên] | C — Gợi ý | KNNRecommender, quét tham số | [ ] |
| [tên] | D — Đánh giá | Khung đánh giá, kiểm định, demo | [ ] |

**Experiment log:** [link Google Sheet] — [bao nhiêu] thí nghiệm được ghi lại.
