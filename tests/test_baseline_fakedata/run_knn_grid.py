import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fake_data import make_fake_data
from src.evaluate.metrics import (
    train_val_test_split_temporal,
    danh_gia,
)
from src.recommend.knn import (
    PopularityRecommender,
    KNNRecommender,
)


def main():
    # 1. Tạo và chia fake data
    X, T, maps, items = make_fake_data(
        n_users=100,
        n_items=150,
        seed=42,
    )

    X_train, X_val, X_test = train_val_test_split_temporal(X, T)

    # 2. Tính baseline
    popularity_rec = PopularityRecommender().fit(X_train)

    popularity_score = danh_gia(
        popularity_rec,
        X_val,
        k=10,
        nguong=4.0,
    )

    baseline_precision = popularity_score["precision@10"]

    print(
        "Popularity Precision@10:",
        baseline_precision,
    )

    # 3. Các tham số cần thử
    modes = [
        "user_based",
        "item_based",
    ]

    metrics = [
        "cosine",
        "euclidean",
        "manhattan",
    ]

    norms = [
        "none",
        "mean_center",
    ]

    k_values = [
        5,
        10,
        20,
        40,
    ]

    results = []

    # 4. Chạy từng cấu hình
    for mode in modes:
        for metric in metrics:
            for norm in norms:
                for neighbor_k in k_values:
                    print(
                        f"\nĐang chạy: mode={mode}, "
                        f"metric={metric}, "
                        f"norm={norm}, "
                        f"k={neighbor_k}"
                    )

                    start = time.time()

                    model = KNNRecommender(
                        k=neighbor_k,
                        metric=metric,
                        mode=mode,
                        norm=norm,
                    ).fit(X_train)

                    score = danh_gia(
                        model,
                        X_val,
                        k=10,
                        nguong=4.0,
                    )

                    elapsed = time.time() - start
                    precision = score["precision@10"]

                    if baseline_precision > 0:
                        improvement = (
                            precision / baseline_precision - 1
                        ) * 100
                    else:
                        improvement = float("nan")

                    results.append({
                        "mode": mode,
                        "metric": metric,
                        "norm": norm,
                        "k": neighbor_k,
                        "precision@10": precision,
                        "recall@10": score["recall@10"],
                        "hitrate@10": score["hitrate@10"],
                        "coverage": score["coverage"],
                        "vs_popularity_pct": improvement,
                        "seconds": elapsed,
                    })

    # 5. Sắp theo Precision giảm dần
    results.sort(
        key=lambda row: row["precision@10"],
        reverse=True,
    )

    print("\n===== TOP 10 CẤU HÌNH =====")

    for rank, result in enumerate(results[:10], start=1):
        print(
            f"{rank}. "
            f"{result['mode']} | "
            f"{result['metric']} | "
            f"norm={result['norm']} | "
            f"k={result['k']} | "
            f"P@10={result['precision@10']:.4f} | "
            f"R@10={result['recall@10']:.4f} | "
            f"Hit={result['hitrate@10']:.4f} | "
            f"Coverage={result['coverage']:.4f} | "
            f"{result['vs_popularity_pct']:+.1f}% vs Popularity"
        )

    best = results[0]

    print("\n===== CẤU HÌNH TỐT NHẤT =====")
    print(best)


if __name__ == "__main__":
    main()