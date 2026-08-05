"""Validated data access for the Streamlit recommender dashboard."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


class DashboardDataError(RuntimeError):
    """Raised when a saved dashboard artifact is missing or inconsistent."""


TRIAL_COLUMNS = {
    "trial",
    "state",
    "objective",
    "mode",
    "metric",
    "norm",
    "neighbors",
    "shrinkage",
    "mean_precision",
    "mean_recall",
    "mean_hitrate",
    "mean_coverage",
    "duration_seconds",
}
FOLD_COLUMNS = {
    "trial",
    "state",
    "fold",
    "precision",
    "recall",
    "hitrate",
    "coverage",
    "n_users",
    "seconds",
}
BLOCK_COLUMNS = {
    "block",
    "interactions",
    "users",
    "start",
    "end",
    "n_users_warm",
    "n_users_cold",
}
LOCKED_TEST_COLUMNS = {
    "recommender",
    "precision@10",
    "recall@10",
    "hitrate@10",
    "coverage",
    "n_users_danh_gia",
    "seconds",
}
GRID_COMPARISON_COLUMNS = {
    "method",
    "scheduled_evaluations",
    "unique_configurations",
    "cv_fits",
    "best_cv_precision",
    "test_precision",
    "test_recall",
    "test_hitrate",
    "test_coverage",
    "search_seconds",
}


@dataclass(frozen=True)
class DashboardBundle:
    """All validated artifacts consumed by the dashboard."""

    project_root: Path
    metadata: dict[str, Any]
    best_params: dict[str, Any]
    trials: pd.DataFrame
    folds: pd.DataFrame
    blocks: pd.DataFrame
    locked_test: pd.DataFrame
    grid_comparison: pd.DataFrame


def read_json_checked(
    path: Path,
    required_keys: Iterable[str],
) -> dict[str, Any]:
    """Read a JSON object and require its high-value contract keys."""

    if not path.is_file():
        raise DashboardDataError(f"Thiếu artifact JSON: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DashboardDataError(f"Không đọc được JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DashboardDataError(f"JSON phải là object: {path}")

    missing = sorted(set(required_keys) - set(payload))
    if missing:
        raise DashboardDataError(
            f"JSON {path} thiếu key bắt buộc: {', '.join(missing)}"
        )
    return payload


def read_csv_checked(
    path: Path,
    required_columns: Iterable[str],
) -> pd.DataFrame:
    """Read a non-empty CSV and validate its required columns."""

    if not path.is_file():
        raise DashboardDataError(f"Thiếu artifact CSV: {path}")
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError) as exc:
        raise DashboardDataError(f"Không đọc được CSV {path}: {exc}") from exc
    if frame.empty:
        raise DashboardDataError(f"CSV không có dữ liệu: {path}")

    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise DashboardDataError(
            f"CSV {path} thiếu cột bắt buộc: {', '.join(missing)}"
        )
    return frame


def _numeric(
    frame: pd.DataFrame,
    columns: Iterable[str],
    path: Path,
) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        try:
            result[column] = pd.to_numeric(result[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise DashboardDataError(
                f"Cột {column!r} trong {path} không phải số hợp lệ."
            ) from exc
        values = result[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise DashboardDataError(
                f"Cột {column!r} trong {path} chứa NaN hoặc vô cực."
            )
    return result


def _validate_metric_range(
    frame: pd.DataFrame,
    columns: Iterable[str],
    path: Path,
) -> None:
    for column in columns:
        invalid = (frame[column] < 0) | (frame[column] > 1)
        if invalid.any():
            raise DashboardDataError(
                f"Metric {column!r} trong {path} nằm ngoài [0, 1]."
            )


def load_dashboard_bundle(project_root: str | Path) -> DashboardBundle:
    """Load and cross-check all saved evidence used by the UI."""

    root = Path(project_root).resolve()
    report_root = root / "reports"
    study = report_root / "optuna_real"
    grid_root = report_root / "grid_vs_optuna_real"

    metadata = read_json_checked(
        study / "run_metadata.json",
        {
            "n_users",
            "n_items",
            "n_interactions",
            "total_trials",
            "complete_trials",
            "unique_configurations",
            "best_trial",
            "best_cv_precision",
            "elapsed_seconds",
            "locked_test_evaluated",
        },
    )
    best_params = read_json_checked(
        study / "best_params.json",
        {
            "mode",
            "metric",
            "norm",
            "k",
            "shrinkage",
        },
    )

    trial_path = study / "cv_trials.csv"
    fold_path = study / "cv_fold_results.csv"
    block_path = study / "temporal_blocks.csv"
    test_path = study / "test_results.csv"
    grid_path = grid_root / "comparison.csv"

    trials = read_csv_checked(trial_path, TRIAL_COLUMNS)
    folds = read_csv_checked(fold_path, FOLD_COLUMNS)
    blocks = read_csv_checked(block_path, BLOCK_COLUMNS)
    locked_test = read_csv_checked(test_path, LOCKED_TEST_COLUMNS)
    grid_comparison = read_csv_checked(
        grid_path,
        GRID_COMPARISON_COLUMNS,
    )

    trials = _numeric(
        trials,
        {
            "trial",
            "objective",
            "neighbors",
            "shrinkage",
            "mean_precision",
            "mean_recall",
            "mean_hitrate",
            "mean_coverage",
            "duration_seconds",
        },
        trial_path,
    )
    folds = _numeric(
        folds,
        {
            "trial",
            "fold",
            "precision",
            "recall",
            "hitrate",
            "coverage",
            "n_users",
            "seconds",
        },
        fold_path,
    )
    blocks = _numeric(
        blocks,
        {
            "interactions",
            "users",
            "n_users_warm",
            "n_users_cold",
        },
        block_path,
    )
    locked_test = _numeric(
        locked_test,
        {
            "precision@10",
            "recall@10",
            "hitrate@10",
            "coverage",
            "n_users_danh_gia",
            "seconds",
        },
        test_path,
    )
    grid_comparison = _numeric(
        grid_comparison,
        {
            "scheduled_evaluations",
            "unique_configurations",
            "cv_fits",
            "best_cv_precision",
            "test_precision",
            "test_recall",
            "test_hitrate",
            "test_coverage",
            "search_seconds",
        },
        grid_path,
    )

    _validate_metric_range(
        trials,
        {
            "objective",
            "mean_precision",
            "mean_recall",
            "mean_hitrate",
            "mean_coverage",
        },
        trial_path,
    )
    _validate_metric_range(
        folds,
        {"precision", "recall", "hitrate", "coverage"},
        fold_path,
    )
    _validate_metric_range(
        locked_test,
        {"precision@10", "recall@10", "hitrate@10", "coverage"},
        test_path,
    )

    if trials["trial"].duplicated().any():
        raise DashboardDataError("cv_trials.csv có trial bị trùng.")
    if folds[["trial", "fold"]].duplicated().any():
        raise DashboardDataError("cv_fold_results.csv có cặp trial/fold bị trùng.")

    complete = trials[trials["state"] == "COMPLETE"]
    if len(complete) != int(metadata["complete_trials"]):
        raise DashboardDataError(
            "Số trial COMPLETE không khớp run_metadata.json."
        )
    if len(trials) != int(metadata["total_trials"]):
        raise DashboardDataError(
            "Tổng số trial không khớp run_metadata.json."
        )

    fold_counts = folds.groupby("trial")["fold"].nunique()
    if not (fold_counts == 3).all():
        raise DashboardDataError("Mỗi trial phải có đúng ba temporal fold.")
    if int(blocks["interactions"].sum()) != int(
        metadata["n_interactions"]
    ):
        raise DashboardDataError(
            "Tổng tương tác theo block không khớp metadata."
        )

    best_row = complete.loc[complete["objective"].idxmax()]
    if int(best_row["trial"]) != int(metadata["best_trial"]):
        raise DashboardDataError("Best trial không khớp metadata.")
    if not np.isclose(
        float(best_row["objective"]),
        float(metadata["best_cv_precision"]),
    ):
        raise DashboardDataError("Best objective không khớp metadata.")

    if not bool(metadata["locked_test_evaluated"]):
        raise DashboardDataError(
            "Study 30-trial phải có locked-test đã được đánh giá."
        )

    return DashboardBundle(
        project_root=root,
        metadata=metadata,
        best_params=best_params,
        trials=trials,
        folds=folds,
        blocks=blocks,
        locked_test=locked_test,
        grid_comparison=grid_comparison,
    )


def best_fold_frame(bundle: DashboardBundle) -> pd.DataFrame:
    """Return the three fold rows belonging to the 30-trial winner."""

    best_trial = int(bundle.metadata["best_trial"])
    return (
        bundle.folds[bundle.folds["trial"] == best_trial]
        .sort_values("fold")
        .reset_index(drop=True)
    )


def recommendation_frame(
    recommendations: Iterable[tuple[Any, Any]],
    idx2item: dict[int, Any],
) -> pd.DataFrame:
    """Convert public KNN ``(item_idx, score)`` results into display rows."""

    rows: list[dict[str, Any]] = []
    for rank, candidate in enumerate(recommendations, start=1):
        try:
            raw_index, raw_score = candidate
        except (TypeError, ValueError) as exc:
            raise DashboardDataError(
                f"Gợi ý hạng {rank} phải là cặp (item_idx, score)."
            ) from exc

        if isinstance(raw_index, (bool, np.bool_)) or not isinstance(
            raw_index, (int, np.integer)
        ):
            raise DashboardDataError(
                f"item_idx của gợi ý hạng {rank} không hợp lệ."
            )
        item_index = int(raw_index)
        try:
            score = float(raw_score)
        except (TypeError, ValueError, OverflowError) as exc:
            raise DashboardDataError(
                f"score của gợi ý hạng {rank} không hợp lệ."
            ) from exc
        if item_index not in idx2item or not np.isfinite(score):
            raise DashboardDataError(
                f"Gợi ý hạng {rank} có index hoặc score không hợp lệ."
            )
        rows.append(
            {
                "Hạng": rank,
                "StockCode": str(idx2item[item_index]),
                "Điểm gợi ý": score,
            }
        )

    return pd.DataFrame(
        rows,
        columns=["Hạng", "StockCode", "Điểm gợi ý"],
    )
