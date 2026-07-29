import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fake_data import make_fake_data
from src.evaluate.metrics import (
    train_val_test_split_temporal,
    danh_gia,
)
from src.recommend.knn import (
    RandomRecommender,
    PopularityRecommender,
    KNNRecommender,
)


BEST_CONFIG = {
    "mode": "user_based",
    "metric": "cosine",
    "norm": "none",
    "k": 10,
}


def print_result(result):
    print(f"\n{result['recommender']}")
    print(f"  Precision@10: {result['precision@10']:.4f}")
    print(f"  Recall@10:    {result['recall@10']:.4f}")
    print(f"  HitRate@10:   {result['hitrate@10']:.4f}")
    print(f"  Coverage:     {result['coverage']:.4f}")
    print(f"  Số users:     {result['n_users_danh_gia']}")


def main():
    # 1. Tạo lại đúng fake data đã dùng khi validation
    X, T, maps, items = make_fake_data(
        n_users=100,
        n_items=150,
        seed=42,
    )

    # 2. Chia dữ liệu
    X_train, X_val, X_test = train_val_test_split_temporal(X, T)

    # 3. Sau khi đã chọn cấu hình, gộp train và validation
    X_train_val = X_train + X_val

    print("Train + validation:", X_train_val.nnz)
    print("Test:", X_test.nnz)

    # 4. Fit lại cả ba model
    models = [
        RandomRecommender(seed=42).fit(X_train_val),

        PopularityRecommender().fit(X_train_val),

        KNNRecommender(
            **BEST_CONFIG
        ).fit(X_train_val),
    ]

    # 5. Chỉ đánh giá một lần trên test
    results = []

    for model in models:
        result = danh_gia(
            model,
            X_test,
            k=10,
            nguong=4.0,
        )

        results.append(result)
        print_result(result)

    # 6. So KNN với Popularity
    popularity_result = results[1]
    knn_result = results[2]

    pop_precision = popularity_result["precision@10"]
    knn_precision = knn_result["precision@10"]

    if pop_precision > 0:
        improvement = (
            knn_precision / pop_precision - 1
        ) * 100

        print(
            f"\nKNN thay đổi {improvement:+.2f}% "
            "so với Popularity trên test"
        )

    print("\nPASS: Đánh giá final trên fake test hoàn thành")


if __name__ == "__main__":
    main()
