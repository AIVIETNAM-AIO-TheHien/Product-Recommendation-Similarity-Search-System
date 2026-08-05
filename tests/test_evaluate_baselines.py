import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fake_data import make_fake_data
from src.evaluate.metrics import (
    train_val_test_split_temporal,
    danh_gia,
)
from src.recommend.knn import (
    RandomRecommender,
    PopularityRecommender,
)


def main():
    # 1. Tạo fake data
    X, T, maps, items = make_fake_data(
        n_users=100,
        n_items=150,
        seed=42,
    )

    # 2. Chia theo thời gian
    X_train, X_val, X_test = train_val_test_split_temporal(X, T)

    print("Train:", X_train.nnz)
    print("Validation:", X_val.nnz)
    print("Test:", X_test.nnz)

    # 3. Baseline chỉ học từ train
    random_rec = RandomRecommender(seed=42).fit(X_train)
    popularity_rec = PopularityRecommender().fit(X_train)

    # 4. Đánh giá trên validation
    random_score = danh_gia(
        random_rec,
        X_val,
        k=10,
        nguong=4.0,
    )

    popularity_score = danh_gia(
        popularity_rec,
        X_val,
        k=10,
        nguong=4.0,
    )

    print("\nRandom:")
    for key, value in random_score.items():
        print(f"  {key}: {value}")

    print("\nPopularity:")
    for key, value in popularity_score.items():
        print(f"  {key}: {value}")

    # 5. Kiểm tra metric nằm trong khoảng hợp lệ
    for result in [random_score, popularity_score]:
        assert 0 <= result["precision@10"] <= 1
        assert 0 <= result["recall@10"] <= 1
        assert 0 <= result["hitrate@10"] <= 1
        assert 0 <= result["coverage"] <= 1
        assert result["n_users_danh_gia"] > 0

    print("\nPASS: Đánh giá hai baseline thành công trên validation")


if __name__ == "__main__":
    main()
