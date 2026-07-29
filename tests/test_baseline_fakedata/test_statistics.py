import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate.metrics import (
    khoang_tin_cay,
    so_sanh_hai_mo_hinh,
)


def main():
    # Precision từng user của hai mô hình giả định
    popularity = [0.1, 0.2, 0.1, 0.3, 0.2, 0.4]
    knn = [0.3, 0.4, 0.2, 0.5, 0.4, 0.6]

    ci = khoang_tin_cay(knn)

    print("KTC 95% của KNN:", ci)

    result = so_sanh_hai_mo_hinh(
        knn,
        popularity,
        ten_a="KNN",
        ten_b="Popularity",
    )

    print("\nKết quả kiểm định:")

    for key, value in result.items():
        print(f"  {key}: {value}")

    assert result["n_users"] == 6
    assert result["chenh_lech"] > 0
    assert result["p_value"] < 0.05
    assert result["cohen_d"] > 0

    print("\nPASS: Phần thống kê hoạt động đúng")


if __name__ == "__main__":
    main()
