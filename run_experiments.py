"""
CHẠY TOÀN BỘ THÍ NGHIỆM -> xuất bảng kết quả -> dán thẳng vào báo cáo.

Chạy:
    python run_experiments.py --fake            # dữ liệu giả (tuần 1, kiểm tra code)
    python run_experiments.py --data processed  # dữ liệu thật (tuần 2)
    python run_experiments.py --data processed --quick   # chạy nhanh, ít cấu hình

Xuất ra:
    reports/ket_qua_thi_nghiem.csv   -> dán vào Google Sheet
    reports/bang_ket_qua.md          -> dán vào báo cáo
"""

import os
import sys
import time
import argparse
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

from src.data.fake_data import make_fake_data
from src.data.loader import load_processed
from src.recommend.knn import KNNRecommender, PopularityRecommender, RandomRecommender
from src.evaluate.metrics import (
    train_test_split_temporal, danh_gia, so_sanh_hai_mo_hinh, phan_tich_loi,
)

K = 10          # gợi ý 10 sản phẩm

# Ngưỡng "thích" — PHỤ THUỘC LOẠI DỮ LIỆU:
#   Online Retail (mua hàng, implicit)  -> None : đã mua = thích     <== DỰ ÁN DÙNG CÁI NÀY
#   MovieLens     (điểm sao)            -> 4.0  : chấm >= 4 sao mới tính là thích
# BẪY: để 4.0 trên Online Retail thì KHÔNG tương tác nào đạt ngưỡng -> Precision = 0 khắp nơi.
NGUONG_THAT = None   # dữ liệu THẬT của dự án = Online Retail (implicit feedback)
NGUONG_FAKE = 4.0    # fake data sinh điểm dạng sao (1-5) -> giữ 4.0 để tín hiệu test rõ ràng


def bang_cau_hinh(quick=False):
    """
    Ma trận thí nghiệm. MỖI DÒNG = 1 dòng trong Google Sheet.

    Thiết kế có chủ đích, không thử bừa:
      - Nhóm 1: 3 metric x 2 mức chuẩn hóa -> trả lời "metric nào tốt, scaling có quan trọng không"
      - Nhóm 2: quét k                     -> trả lời "k bao nhiêu là hợp lý"
      - Nhóm 3: user_based vs item_based   -> trả lời "kiểu nào ổn định hơn"
    """
    cfgs = []

    # -- Nhóm 1: metric x normalize (giữ k cố định) --
    for metric in ["cosine", "euclidean", "manhattan"]:
        for norm in (["none", "mean_center"] if quick
                     else ["none", "minmax", "zscore", "mean_center"]):
            cfgs.append(dict(mode="item_based", metric=metric, norm=norm, k=20,
                             nhom_tn="1_metric_x_scaling"))

    # -- Nhóm 2: quét k (giữ metric tốt nhất theo lý thuyết) --
    for k in ([5, 20, 50] if quick else [5, 10, 20, 30, 50, 100]):
        cfgs.append(dict(mode="item_based", metric="cosine", norm="none", k=k,
                         nhom_tn="2_quet_k"))

    # -- Nhóm 3: user_based vs item_based --
    for mode in ["user_based", "item_based"]:
        cfgs.append(dict(mode=mode, metric="cosine", norm="none", k=20,
                         nhom_tn="3_user_vs_item"))

    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="dùng dữ liệu giả")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--quick", action="store_true", help="ít cấu hình hơn")
    ap.add_argument("--k", type=int, default=K)
    args = ap.parse_args()

    # Ngưỡng "thích" tự chọn theo nguồn dữ liệu (xem giải thích ở đầu file).
    nguong = NGUONG_FAKE if args.fake else NGUONG_THAT
    print(f"Ngưỡng 'thích' = {nguong}  ({'>= sao' if nguong else 'mọi tương tác = thích (mua hàng)'})")

    # ---------- Nạp dữ liệu ----------
    if args.fake:
        print("=== DỮ LIỆU GIẢ (kiểm tra code) ===")
        X, T, maps, items = make_fake_data(n_users=300, n_items=400)
    else:
        print(f"=== DỮ LIỆU THẬT từ {args.data} ===")
        X, T, maps, items = load_processed(args.data)

    print(f"{X.shape[0]:,} người x {X.shape[1]:,} sản phẩm | "
          f"{X.nnz:,} tương tác | mật độ {X.nnz/(X.shape[0]*X.shape[1]):.3%}\n")

    # ---------- Chia train/test theo THỜI GIAN ----------
    X_tr, X_te = train_test_split_temporal(X, T, test_ratio=0.2)
    print(f"Train: {X_tr.nnz:,} tương tác | Test: {X_te.nnz:,} tương tác\n")

    ket_qua = []
    luu_precision = {}     # để so sánh thống kê ở cuối

    # ---------- BASELINE — chạy TRƯỚC, đây là mốc so sánh ----------
    print("--- BASELINE ---")
    for rec in [RandomRecommender(), PopularityRecommender()]:
        t0 = time.time()
        rec.fit(X_tr)
        kq = danh_gia(rec, X_te, k=args.k, nguong=nguong, tra_ve_tung_nguoi=True)
        luu_precision[rec.name] = kq.pop("_precision_tung_nguoi")
        kq.update(nhom_tn="0_baseline", mode="-", metric="-", norm="-", k="-",
                  giay=round(time.time() - t0, 1))
        ket_qua.append(kq)
        print(f"  {rec.name:28s} P@{args.k}={kq[f'precision@{args.k}']:.4f}  "
              f"R@{args.k}={kq[f'recall@{args.k}']:.4f}  "
              f"Hit={kq[f'hitrate@{args.k}']:.3f}  Cov={kq['coverage']:.3f}")

    diem_baseline = [r for r in ket_qua if "Popularity" in r["recommender"]][0][f"precision@{args.k}"]

    # ---------- KNN ----------
    cfgs = bang_cau_hinh(args.quick)
    print(f"\n--- KNN: {len(cfgs)} cấu hình ---")
    nhom_hien_tai = None

    for cfg in cfgs:
        nhom = cfg.pop("nhom_tn")
        if nhom != nhom_hien_tai:
            print(f"\n  [{nhom}]")
            nhom_hien_tai = nhom

        t0 = time.time()
        rec = KNNRecommender(**cfg).fit(X_tr)
        kq = danh_gia(rec, X_te, k=args.k, nguong=nguong, tra_ve_tung_nguoi=True)
        luu_precision[rec.name] = kq.pop("_precision_tung_nguoi")

        p = kq[f"precision@{args.k}"]
        hon_baseline = (p / diem_baseline - 1) * 100 if diem_baseline > 0 else float("nan")

        kq.update(nhom_tn=nhom, **cfg,
                  vs_baseline_pct=round(hon_baseline, 1),
                  giay=round(time.time() - t0, 1))
        ket_qua.append(kq)

        co = "OK " if hon_baseline > 0 else "THUA"
        print(f"    {co} {cfg['mode']:11s} {cfg['metric']:10s} {cfg['norm']:12s} "
              f"k={cfg['k']:<4} P@{args.k}={p:.4f}  ({hon_baseline:+6.1f}% vs baseline)")

    # ---------- Xuất bảng ----------
    df = pd.DataFrame(ket_qua)
    cot = ["nhom_tn", "recommender", "mode", "metric", "norm", "k",
           f"precision@{args.k}", f"recall@{args.k}", f"hitrate@{args.k}",
           "coverage", "vs_baseline_pct", "n_users_danh_gia", "giay"]
    df = df[[c for c in cot if c in df.columns]]

    os.makedirs("reports", exist_ok=True)
    df.to_csv("reports/ket_qua_thi_nghiem.csv", index=False)

    # ---------- KIỂM ĐỊNH THỐNG KÊ ----------
    print("\n\n=== KIỂM ĐỊNH THỐNG KÊ ===")
    print("(Chênh lệch có THẬT không, hay chỉ là may rủi?)\n")

    df_knn = df[df["nhom_tn"] != "0_baseline"]
    tot_nhat = df_knn.loc[df_knn[f"precision@{args.k}"].idxmax(), "recommender"]

    so_sanh = []
    for doi_thu in ["Popularity (baseline)"]:
        r = so_sanh_hai_mo_hinh(luu_precision[tot_nhat], luu_precision[doi_thu],
                                tot_nhat, doi_thu)
        so_sanh.append(r)
        print(f"  {r['ten_a']}\n  vs {r['ten_b']}\n  -> {r['ket_luan']}\n")

    # So sánh có scaling vs không scaling — kết luận chính của thành viên B
    cap_scaling = [(n, n.replace("norm=none", "norm=mean_center"))
                   for n in luu_precision if "norm=none" in n
                   and n.replace("norm=none", "norm=mean_center") in luu_precision]
    if cap_scaling:
        a, b = cap_scaling[0]
        r = so_sanh_hai_mo_hinh(luu_precision[b], luu_precision[a],
                                "CÓ chuẩn hóa", "KHÔNG chuẩn hóa")
        so_sanh.append(r)
        print(f"  Ảnh hưởng của chuẩn hóa dữ liệu:\n  -> {r['ket_luan']}\n")

    # ---------- PHÂN TÍCH LỖI ----------
    print("\n=== PHÂN TÍCH LỖI: hệ thống gợi ý dở cho AI? ===\n")
    cfg_tot = df_knn.loc[df_knn[f"precision@{args.k}"].idxmax()]
    rec_tot = KNNRecommender(mode=cfg_tot["mode"], metric=cfg_tot["metric"],
                             norm=cfg_tot["norm"], k=int(cfg_tot["k"])).fit(X_tr)
    bang_loi = phan_tich_loi(rec_tot, X_tr, X_te, k=args.k, nguong=nguong)
    print(bang_loi.to_string(index=False))

    # ---------- Xuất markdown ----------
    with open("reports/bang_ket_qua.md", "w", encoding="utf-8") as f:
        f.write("# Kết quả thí nghiệm\n\n")
        f.write(f"Dữ liệu: {X.shape[0]:,} người x {X.shape[1]:,} sản phẩm, "
                f"{X.nnz:,} tương tác, mật độ {X.nnz/(X.shape[0]*X.shape[1]):.3%}\n\n")
        f.write(f"Chia train/test theo THỜI GIAN (80/20). "
                f"Thước đo: Precision@{args.k}, ngưỡng 'thích' = {nguong} "
                f"({'điểm sao' if nguong else 'đã mua = thích, implicit feedback'}).\n\n")

        for nhom, sub in df.groupby("nhom_tn"):
            f.write(f"\n## {nhom}\n\n")
            f.write(sub.drop(columns=["nhom_tn"]).to_markdown(index=False))
            f.write("\n")

        f.write("\n\n## Kiểm định thống kê\n\n")
        for r in so_sanh:
            f.write(f"- **{r['ten_a']} vs {r['ten_b']}**: {r['ket_luan']}\n")

        f.write("\n\n## Phân tích lỗi theo lượng dữ liệu người dùng\n\n")
        f.write(bang_loi.to_markdown(index=False))
        f.write("\n")

    print("\n\nĐã xuất:")
    print("  reports/ket_qua_thi_nghiem.csv  -> dán vào Google Sheet")
    print("  reports/bang_ket_qua.md         -> dán vào báo cáo")


if __name__ == "__main__":
    main()
