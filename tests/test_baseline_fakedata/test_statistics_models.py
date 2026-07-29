import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fake_data import make_fake_data
from src.evaluate.metrics import (
    train_val_test_split_temporal,
    danh_gia,
    so_sanh_hai_mo_hinh,
)
from src.recommend.knn import (
    PopularityRecommender,
    KNNRecommender,
)


BEST_CONFIG = {
    "mode": "user_based",
    "metric": "cosine",
    "norm": "none",
    "k": 10,
}

def main():
    # 1. Tạo và chia fake data
    X, T, maps, items = make_fake_data(
        n_users=100,
        n_items=150,
        seed=42,
    )

    X_train, X_val, X_test = train_val_test_split_temporal(X, T)

    # 2. Fit hai model bằng train
    popularity_rec = PopularityRecommender().fit(X_train)

    knn_rec = KNNRecommender(
        **BEST_CONFIG
    ).fit(X_train)

    # 3. Lấy Precision của từng user
    popularity_result = danh_gia(
        popularity_rec,
        X_val,
        k=10,
        nguong=4.0,
        tra_ve_tung_nguoi=True,
    )

    knn_result = danh_gia(
        knn_rec,
        X_val,
        k=10,
        nguong=4.0,
        tra_ve_tung_nguoi=True,
    )

    popularity_per_user = popularity_result[
        "_precision_tung_nguoi"
    ]

    knn_per_user = knn_result[
        "_precision_tung_nguoi"
    ]

    print("Số user Popularity:", len(popularity_per_user))
    print("Số user KNN:", len(knn_per_user))

    # 4. Paired t-test
    comparison = so_sanh_hai_mo_hinh(
        knn_per_user,
        popularity_per_user,
        ten_a="KNN",
        ten_b="Popularity",
    )

    print("\n===== KẾT QUẢ THỐNG KÊ =====")

    for key, value in comparison.items():
        print(f"{key}: {value}")

    # 5. Kiểm tra hai mảng thực sự ghép cặp được
    assert len(knn_per_user) == len(popularity_per_user)
    assert comparison["n_users"] == len(knn_per_user)

    print("\nPASS: Kiểm định mô hình trên validation thành công")


if __name__ == "__main__":
    main()
