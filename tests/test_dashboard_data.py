"""Contract tests for the Streamlit dashboard artifact layer."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.demo.dashboard_data import (
    DashboardDataError,
    best_fold_frame,
    load_dashboard_bundle,
    read_csv_checked,
    read_json_checked,
    recommendation_frame,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_real_dashboard_bundle_is_consistent():
    bundle = load_dashboard_bundle(PROJECT_ROOT)

    assert len(bundle.trials) == 30
    assert len(bundle.folds) == 90
    assert len(bundle.blocks) == 5
    assert bundle.metadata["locked_test_evaluated"] is True
    assert bundle.metadata["best_trial"] == 16
    assert (
        PROJECT_ROOT / "reports/optuna_real/test_results.csv"
    ).is_file()
    assert (
        PROJECT_ROOT / "reports/optuna_real/locked_test_marker.json"
    ).is_file()


def test_derived_frames_match_saved_studies():
    bundle = load_dashboard_bundle(PROJECT_ROOT)

    folds = best_fold_frame(bundle)

    assert folds["fold"].tolist() == [1, 2, 3]
    assert folds["trial"].nunique() == 1
    assert int(folds["trial"].iloc[0]) == 16


def test_csv_reader_rejects_missing_columns(tmp_path):
    path = tmp_path / "artifact.csv"
    pd.DataFrame({"trial": [0]}).to_csv(path, index=False)

    with pytest.raises(DashboardDataError, match="thiếu cột"):
        read_csv_checked(path, {"trial", "objective"})


def test_csv_reader_rejects_empty_artifact(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("trial,objective\n", encoding="utf-8")

    with pytest.raises(DashboardDataError, match="không có dữ liệu"):
        read_csv_checked(path, {"trial", "objective"})


def test_json_reader_rejects_missing_key(tmp_path):
    path = tmp_path / "metadata.json"
    path.write_text('{"total_trials": 50}', encoding="utf-8")

    with pytest.raises(DashboardDataError, match="thiếu key"):
        read_json_checked(path, {"total_trials", "best_trial"})


def test_json_reader_rejects_malformed_payload(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(DashboardDataError, match="Không đọc được JSON"):
        read_json_checked(path, {"total_trials"})


def test_recommendation_frame_maps_item_score_pairs():
    frame = recommendation_frame(
        [(np.int64(2), np.float64(0.75)), (0, 0.5)],
        {0: "A", 2: "C"},
    )

    assert frame.to_dict("records") == [
        {"Hạng": 1, "StockCode": "C", "Điểm gợi ý": 0.75},
        {"Hạng": 2, "StockCode": "A", "Điểm gợi ý": 0.5},
    ]


def test_recommendation_frame_keeps_empty_schema():
    frame = recommendation_frame([], {})

    assert frame.empty
    assert frame.columns.tolist() == ["Hạng", "StockCode", "Điểm gợi ý"]


@pytest.mark.parametrize(
    "candidate",
    [
        2,
        (0,),
        (True, 0.2),
        (9, 0.2),
        (0, np.nan),
        (0, np.inf),
    ],
)
def test_recommendation_frame_rejects_invalid_candidates(candidate):
    with pytest.raises(DashboardDataError):
        recommendation_frame([candidate], {0: "A"})
