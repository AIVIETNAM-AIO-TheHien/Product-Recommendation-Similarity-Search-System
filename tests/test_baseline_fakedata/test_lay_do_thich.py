import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fake_data import make_fake_data
from src.evaluate.metrics import (
    train_val_test_split_temporal,
    lay_do_thich,
)


def main():
    # Tạo và chia fake data
    X, T, maps, items = make_fake_data(
        n_users=100,
        n_items=150,
        seed=42,
    )

    X_train, X_val, X_test = train_val_test_split_temporal(X, T)

    user_idx = 0

    # Các item trong validation
    hang_val = X_val[user_idx]

    print("Các tương tác validation:")

    for item_idx, rating in zip(hang_val.indices, hang_val.data):
        print(
            f"item={item_idx}, "
            f"rating={rating}, "
            f"thích={rating >= 4}"
        )

    # Chỉ lấy item có rating >= 4
    thich = lay_do_thich(
        X_val,
        user_idx,
        nguong=4.0,
    )

    print("\nCác item được xem là thích:", thich)

    # Kiểm tra
    for item_idx in thich:
        assert X_val[user_idx, item_idx] >= 4

    expected = {
        int(item_idx)
        for item_idx, rating
        in zip(hang_val.indices, hang_val.data)
        if rating >= 4
    }

    assert thich == expected

    print("\nPASS: lay_do_thich hoạt động đúng")


if __name__ == "__main__":
    main()
