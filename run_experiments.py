"""
Chạy toàn bộ thí nghiệm recommender theo quy trình:

    train      -> học mô hình
    validation -> chọn cấu hình KNN
    test       -> đánh giá cuối đúng một lần

Cách chạy:
    python run_experiments.py --fake
    python run_experiments.py --data data/processed --quick

Kết quả:
    reports/ket_qua_validation.csv
    reports/ket_qua_thi_nghiem.csv
    reports/bang_ket_qua.md
"""

import argparse
import os
import sys
import time
import warnings

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

from src.data.fake_data import make_fake_data
from src.data.loader import load_processed
from src.evaluate.metrics import (
    danh_gia,
    phan_tich_loi,
    so_sanh_hai_mo_hinh,
    train_val_test_split_temporal,
)
from src.recommend.knn import (
    KNNRecommender,
    PopularityRecommender,
    RandomRecommender,
)


K = 10
NGUONG_THAT = None
NGUONG_FAKE = 4.0


def bang_cau_hinh(quick=False):
    """Trả về các cấu hình KNN cần thử trên validation."""
    cfgs = []

    for metric in ["cosine", "euclidean", "manhattan"]:
        norms = (
            ["none", "mean_center"]
            if quick
            else ["none", "minmax", "zscore", "mean_center"]
        )
        for norm in norms:
            cfgs.append({
                "mode": "item_based",
                "metric": metric,
                "norm": norm,
                "k": 20,
                "nhom_tn": "1_metric_x_scaling",
            })

    for k_lang_gieng in (
        [5, 20, 50]
        if quick
        else [5, 10, 20, 30, 50, 100]
    ):
        cfgs.append({
            "mode": "item_based",
            "metric": "cosine",
            "norm": "none",
            "k": k_lang_gieng,
            "nhom_tn": "2_quet_k",
        })

    for mode in ["user_based", "item_based"]:
        cfgs.append({
            "mode": mode,
            "metric": "cosine",
            "norm": "none",
            "k": 20,
            "nhom_tn": "3_user_vs_item",
        })

    return cfgs


def in_chi_so(kq, k):
    print(
        f"  {kq['recommender']:48s} "
        f"P@{k}={kq[f'precision@{k}']:.4f}  "
        f"R@{k}={kq[f'recall@{k}']:.4f}  "
        f"Hit={kq[f'hitrate@{k}']:.3f}  "
        f"Cov={kq['coverage']:.3f}"
    )


def bang_markdown(df):
    """Đổi DataFrame thành bảng Markdown mà không cần thư viện tabulate."""
    if df.empty:
        return "_Không có dữ liệu._"

    def dinh_dang(gia_tri):
        if pd.isna(gia_tri):
            return ""
        if isinstance(gia_tri, float):
            noi_dung = f"{gia_tri:.6g}"
        else:
            noi_dung = str(gia_tri)
        return noi_dung.replace("|", r"\|").replace("\n", " ")

    cot = [dinh_dang(ten) for ten in df.columns]
    cac_dong = [
        "| " + " | ".join(cot) + " |",
        "| " + " | ".join(["---"] * len(cot)) + " |",
    ]
    cac_dong.extend(
        "| " + " | ".join(dinh_dang(value) for value in row) + " |"
        for row in df.itertuples(index=False, name=None)
    )
    return "\n".join(cac_dong)


def danh_gia_validation(X_train, X_val, cfgs, k, nguong):
    """Chạy các cấu hình chỉ trên validation và chọn Precision@k cao nhất."""
    ket_qua = []

    print("\n--- VALIDATION: chọn cấu hình KNN ---")

    for thu_tu, cau_hinh_day_du in enumerate(cfgs, start=1):
        cfg = {
            key: value
            for key, value in cau_hinh_day_du.items()
            if key != "nhom_tn"
        }
        nhom = cau_hinh_day_du["nhom_tn"]

        t0 = time.time()
        rec = KNNRecommender(**cfg).fit(X_train)
        kq = danh_gia(
            rec,
            X_val,
            k=k,
            nguong=nguong,
        )
        kq.update(
            nhom_tn=nhom,
            **cfg,
            giay=round(time.time() - t0, 2),
        )
        ket_qua.append(kq)

        print(
            f"[{thu_tu:02d}/{len(cfgs):02d}] "
            f"{cfg['mode']:11s} {cfg['metric']:10s} "
            f"{cfg['norm']:12s} k={cfg['k']:<3} "
            f"P@{k}={kq[f'precision@{k}']:.4f}"
        )

    df_val = pd.DataFrame(ket_qua)
    dong_tot_nhat = df_val.loc[
        df_val[f"precision@{k}"].idxmax()
    ]
    cfg_tot_nhat = {
        "mode": dong_tot_nhat["mode"],
        "metric": dong_tot_nhat["metric"],
        "norm": dong_tot_nhat["norm"],
        "k": int(dong_tot_nhat["k"]),
    }

    return df_val, cfg_tot_nhat


def danh_gia_test_cuoi(
    X_train_val,
    X_test,
    cfg_tot_nhat,
    k,
    nguong,
):
    """Fit lại bằng train+validation rồi đánh giá ba model trên test."""
    models = [
        RandomRecommender(seed=42),
        PopularityRecommender(),
        KNNRecommender(**cfg_tot_nhat),
    ]

    ket_qua = []
    precision_tung_model = {}
    model_da_fit = {}

    print("\n--- TEST CUỐI: chỉ chạy sau khi đã chốt cấu hình ---")

    for rec in models:
        t0 = time.time()
        rec.fit(X_train_val)
        kq = danh_gia(
            rec,
            X_test,
            k=k,
            nguong=nguong,
            tra_ve_tung_nguoi=True,
        )
        precision_tung_model[rec.name] = kq.pop(
            "_precision_tung_nguoi"
        )
        model_da_fit[rec.name] = rec
        kq["giay"] = round(time.time() - t0, 2)
        ket_qua.append(kq)
        in_chi_so(kq, k)

    return pd.DataFrame(ket_qua), precision_tung_model, model_da_fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fake",
        action="store_true",
        help="dùng dữ liệu giả",
    )
    parser.add_argument(
        "--data",
        default="data/processed",
        help="thư mục dữ liệu processed",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="chạy ít cấu hình KNN hơn",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=K,
        help="số sản phẩm cần gợi ý",
    )
    args = parser.parse_args()

    nguong = NGUONG_FAKE if args.fake else NGUONG_THAT

    if args.fake:
        print("=== DỮ LIỆU GIẢ ===")
        X, T, _, _ = make_fake_data(
            n_users=300,
            n_items=400,
            seed=42,
        )
    else:
        print(f"=== DỮ LIỆU THẬT: {args.data} ===")
        X, T, _, _ = load_processed(args.data)

    print(
        f"{X.shape[0]:,} user x {X.shape[1]:,} item | "
        f"{X.nnz:,} tương tác | "
        f"mật độ {X.nnz / (X.shape[0] * X.shape[1]):.3%}"
    )
    print(f"Ngưỡng thích: {nguong}")

    X_train, X_val, X_test = train_val_test_split_temporal(
        X,
        T,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
    )
    print(
        "\nChia theo thời gian: "
        f"train={X_train.nnz:,}, "
        f"validation={X_val.nnz:,}, "
        f"test={X_test.nnz:,}"
    )

    df_val, cfg_tot_nhat = danh_gia_validation(
        X_train,
        X_val,
        bang_cau_hinh(args.quick),
        args.k,
        nguong,
    )
    print(f"\nCấu hình thắng validation: {cfg_tot_nhat}")

    X_train_val = (X_train + X_val).tocsr()
    df_test, precision, models = danh_gia_test_cuoi(
        X_train_val,
        X_test,
        cfg_tot_nhat,
        args.k,
        nguong,
    )

    ten_knn = next(
        ten for ten in precision
        if ten.startswith("KNN(")
    )
    ten_popularity = PopularityRecommender.name

    so_sanh = so_sanh_hai_mo_hinh(
        precision[ten_knn],
        precision[ten_popularity],
        ten_a=ten_knn,
        ten_b=ten_popularity,
    )

    print("\n--- KIỂM ĐỊNH THỐNG KÊ TRÊN TEST ---")
    print(so_sanh["ket_luan"])
    print(f"KTC 95% của chênh lệch: {so_sanh['ci_95']}")

    bang_loi = phan_tich_loi(
        models[ten_knn],
        X_train_val,
        X_test,
        k=args.k,
        nguong=nguong,
    )
    print("\n--- PHÂN TÍCH LỖI THEO LƯỢNG DỮ LIỆU USER ---")
    print(bang_loi.to_string(index=False))

    os.makedirs("reports", exist_ok=True)
    duong_dan_val = "reports/ket_qua_validation.csv"
    duong_dan_test = "reports/ket_qua_thi_nghiem.csv"
    duong_dan_md = "reports/bang_ket_qua.md"

    df_val.to_csv(duong_dan_val, index=False)
    df_test.to_csv(duong_dan_test, index=False)

    with open(duong_dan_md, "w", encoding="utf-8") as file:
        file.write("# Kết quả thí nghiệm\n\n")
        file.write(
            f"Dữ liệu: {X.shape[0]:,} user x "
            f"{X.shape[1]:,} item, {X.nnz:,} tương tác.\n\n"
        )
        file.write(
            "Dữ liệu được chia theo thời gian thành "
            "train/validation/test = 60/20/20. "
            "Validation dùng để chọn cấu hình; test chỉ dùng "
            "một lần để báo cáo kết quả cuối.\n\n"
        )
        file.write(f"## Cấu hình thắng validation\n\n`{cfg_tot_nhat}`\n\n")
        file.write("## Kết quả validation\n\n")
        file.write(bang_markdown(df_val))
        file.write("\n\n## Kết quả test cuối\n\n")
        file.write(bang_markdown(df_test))
        file.write("\n\n## Kiểm định thống kê\n\n")
        file.write(so_sanh["ket_luan"])
        file.write(
            f"\n\nKTC 95% của chênh lệch: "
            f"{so_sanh['ci_95']}.\n"
        )
        file.write(
            "\n## Phân tích lỗi theo lượng dữ liệu user\n\n"
        )
        file.write(bang_markdown(bang_loi))
        file.write("\n")

    print("\nĐã xuất:")
    print(f"  {duong_dan_val}")
    print(f"  {duong_dan_test}")
    print(f"  {duong_dan_md}")


if __name__ == "__main__":
    main()
