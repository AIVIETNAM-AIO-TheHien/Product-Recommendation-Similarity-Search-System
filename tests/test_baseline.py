import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.data.fake_data import make_fake_data
from src.evaluate.metrics import train_val_test_split_temporal
from src.recommend.knn import RandomRecommender, PopularityRecommender


def main():
    # Tạo dữ liệu giả
    X, T, maps, items = make_fake_data(
        n_users=100,
        n_items=150,
        seed=42,
    )

    # Chia dữ liệu theo thời gian
    X_train, X_val, X_test = train_val_test_split_temporal(X, T)

    print("Tổng:", X.nnz)
    print("Train:", X_train.nnz)
    print("Validation:", X_val.nnz)
    print("Test:", X_test.nnz)

    # Baseline chỉ được học từ train
    random_rec = RandomRecommender(seed=42).fit(X_train)
    popularity_rec = PopularityRecommender().fit(X_train)

    user_idx = 0

    random_result = random_rec.recommend(user_idx, 10)
    popularity_result = popularity_rec.recommend(user_idx, 10)

    print("\nRandom:", random_result)
    print("\nPopularity:", popularity_result)

    # Kiểm tra
    da_mua_train = set(X_train[user_idx].indices)

    assert len(random_result) == 10
    assert len(popularity_result) == 10

    assert len({item for item, _ in random_result}) == 10
    assert len({item for item, _ in popularity_result}) == 10

    assert not {item for item, _ in random_result} & da_mua_train
    assert not {item for item, _ in popularity_result} & da_mua_train

    print("\nPASS: Hai baseline chạy đúng trên X_train")


main()
