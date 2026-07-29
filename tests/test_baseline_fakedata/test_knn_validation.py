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
    PopularityRecommender,
    KNNRecommender,
)


def main():
    # 1. Tạo fake data
    X, T, maps, items = make_fake_data(
        n_users=100,
        n_items=150,
        seed=42,
    )

    # 2. Chia dữ liệu
    X_train, X_val, X_test = train_val_test_split_temporal(X, T)

    # 3. Fit Popularity
    popularity_rec = PopularityRecommender().fit(X_train)

    # 4. Fit KNN của C
    knn_rec = KNNRecommender(
        k=20,
        metric="cosine",
        mode="item_based",
        norm="none",
    ).fit(X_train)

    # 5. Đánh giá cùng tập validation
    popularity_score = danh_gia(
        popularity_rec,
        X_val,
        k=10,
        nguong=4.0,
    )

    knn_score = danh_gia(
        knn_rec,
        X_val,
        k=10,
        nguong=4.0,
    )

    print("\nPopularity:")
    for key, value in popularity_score.items():
        print(f"  {key}: {value}")

    print("\nKNN:")
    for key, value in knn_score.items():
        print(f"  {key}: {value}")

    pop_precision = popularity_score["precision@10"]
    knn_precision = knn_score["precision@10"]

    if pop_precision > 0:
        improvement = (
            knn_precision / pop_precision - 1
        ) * 100

        print(
            f"\nKNN thay đổi {improvement:+.2f}% "
            "so với Popularity"
        )

    assert 0 <= knn_score["precision@10"] <= 1
    assert 0 <= knn_score["recall@10"] <= 1
    assert 0 <= knn_score["hitrate@10"] <= 1
    assert 0 <= knn_score["coverage"] <= 1

    print("\nPASS: KNN chạy được với hệ thống đánh giá")


if __name__ == "__main__":
    main()
