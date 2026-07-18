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

**Dataset:** [tên] — [nguồn/link]

| Chỉ số | Giá trị |
|---|---|
| Số người dùng | [ ] |
| Số sản phẩm | [ ] |
| Số tương tác | [ ] |
| Mật độ | [ ]% |
| Khoảng thời gian | [ ] |

**Đã lọc bỏ gì và vì sao:**
- Bỏ người dùng có < 5 tương tác: [bỏ bao nhiêu %] — lý do: không đủ dữ liệu để tìm gu.
- Bỏ sản phẩm có < 5 lượt: [bao nhiêu %] — lý do: không đủ dữ liệu để tính độ giống.
- [Nếu dùng Online Retail: bỏ hóa đơn trả lại, mã không phải sản phẩm...]

**Nhận xét từ EDA — 3 điều đáng chú ý:**
1. **Dữ liệu cực thưa:** chỉ [X]% ô có dữ liệu. Hệ quả trực tiếp: phải dùng ma trận thưa (nếu không sẽ tốn [Y] GB RAM), và việc tìm láng giềng chung khó hơn nhiều so với dữ liệu dày.
2. **Phân bố long-tail:** [X]% sản phẩm chiếm [Y]% lượt tương tác. Hệ quả: baseline "gợi ý đồ phổ biến" sẽ mạnh bất ngờ, và hệ thống dễ mắc popularity bias.
3. **[Nhận xét thứ 3 từ SQL]**

**3 truy vấn SQL và insight:**

```sql
-- 1. [Câu hỏi kinh doanh]
[query]
```
→ *Insight: [...]*

*(Lặp lại cho 2 query còn lại)*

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
