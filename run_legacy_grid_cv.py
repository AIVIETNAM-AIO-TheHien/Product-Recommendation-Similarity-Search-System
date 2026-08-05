"""Retrospectively compare the legacy staged grid with Optuna.

This runner preserves the 20-entry schedule returned by
``run_experiments.bang_cau_hinh(False)`` (including duplicate entries), but
evaluates every entry on the same three leakage-safe temporal folds used by
Optuna.  The winner is selected on B1-B4 before the fixed comparison on B5.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_experiments import bang_cau_hinh
from src.data.loader import load_processed
from src.evaluate.metrics import danh_gia, so_sanh_hai_mo_hinh
from src.evaluate.temporal_cv import (
    count_warm_cold_users,
    make_expanding_window_folds,
    make_global_temporal_blocks,
)
from src.recommend.knn import (
    KNNRecommender,
    PopularityRecommender,
    RandomRecommender,
)


CONFIG_COLUMNS = ("mode", "metric", "norm", "k")
OPTUNA_CONFIG_COLUMNS = (
    "mode",
    "metric",
    "norm",
    "neighbors",
    "shrinkage",
    "similarity_transform",
)


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run the exact legacy staged grid on the strict temporal folds "
            "and compare it retrospectively with Optuna."
        )
    )
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--output", default="reports/grid_vs_optuna_real")
    parser.add_argument("--optuna-dir", default="reports/optuna_real")
    parser.add_argument("--recommend-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.recommend_k <= 0:
        parser.error("--recommend-k must be positive")
    return args


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path, value):
    path.write_text(
        json.dumps(
            _json_safe(value),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _markdown_table(frame):
    if frame.empty:
        return "_No data._"

    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for record in frame.to_dict(orient="records"):
        cells = []
        for column in columns:
            value = record[column]
            rendered = f"{value:.6g}" if isinstance(value, float) else str(value)
            cells.append(rendered.replace("|", r"\|").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _config_without_group(entry):
    return {key: entry[key] for key in CONFIG_COLUMNS}


def _config_key(config):
    return tuple(config[column] for column in CONFIG_COLUMNS)


def _evaluate_grid(folds, schedule, recommend_k, output_dir):
    precision_key = f"precision@{recommend_k}"
    recall_key = f"recall@{recommend_k}"
    hitrate_key = f"hitrate@{recommend_k}"
    summary_rows = []
    fold_rows = []
    search_started = time.perf_counter()

    for schedule_index, scheduled_config in enumerate(schedule):
        config = _config_without_group(scheduled_config)
        metrics_by_fold = []
        config_started = time.perf_counter()

        for fold in folds:
            fold_started = time.perf_counter()
            model = KNNRecommender(**config).fit(fold.train)
            result = danh_gia(
                model,
                fold.validation,
                k=recommend_k,
                nguong=None,
            )
            metrics = {
                "precision": float(result[precision_key]),
                "recall": float(result[recall_key]),
                "hitrate": float(result[hitrate_key]),
                "coverage": float(result["coverage"]),
                "n_users": int(result["n_users_danh_gia"]),
                "seconds": float(time.perf_counter() - fold_started),
            }
            metrics_by_fold.append(metrics)
            fold_rows.append(
                {
                    "schedule_index": schedule_index,
                    "experiment_group": scheduled_config["nhom_tn"],
                    **config,
                    "fold": fold.number,
                    **metrics,
                }
            )
            del model
            gc.collect()

        row = {
            "schedule_index": schedule_index,
            "experiment_group": scheduled_config["nhom_tn"],
            **config,
            "mean_precision": float(
                np.mean([item["precision"] for item in metrics_by_fold])
            ),
            "std_precision": float(
                np.std([item["precision"] for item in metrics_by_fold])
            ),
            "mean_recall": float(
                np.mean([item["recall"] for item in metrics_by_fold])
            ),
            "std_recall": float(
                np.std([item["recall"] for item in metrics_by_fold])
            ),
            "mean_hitrate": float(
                np.mean([item["hitrate"] for item in metrics_by_fold])
            ),
            "std_hitrate": float(
                np.std([item["hitrate"] for item in metrics_by_fold])
            ),
            "mean_coverage": float(
                np.mean([item["coverage"] for item in metrics_by_fold])
            ),
            "std_coverage": float(
                np.std([item["coverage"] for item in metrics_by_fold])
            ),
            "seconds": float(time.perf_counter() - config_started),
        }
        summary_rows.append(row)

        pd.DataFrame(summary_rows).to_csv(
            output_dir / "grid_cv_results.csv",
            index=False,
        )
        pd.DataFrame(fold_rows).to_csv(
            output_dir / "grid_fold_results.csv",
            index=False,
        )
        print(
            f"[{schedule_index + 1:02d}/{len(schedule):02d}] "
            f"{config} mean Precision@{recommend_k}="
            f"{row['mean_precision']:.8f} "
            f"({row['seconds']:.1f}s)"
        )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(fold_rows),
        float(time.perf_counter() - search_started),
    )


def _evaluate_test_models(
    X_dev,
    X_test,
    grid_config,
    optuna_config,
    recommend_k,
    seed,
):
    model_specs = [
        ("random", {}, RandomRecommender(seed=seed)),
        ("popularity", {}, PopularityRecommender()),
        ("legacy_grid", grid_config, KNNRecommender(**grid_config)),
        ("optuna", optuna_config, KNNRecommender(**optuna_config)),
    ]
    rows = []
    per_user = {}

    for selection_method, config, model in model_specs:
        started = time.perf_counter()
        model.fit(X_dev)
        result = danh_gia(
            model,
            X_test,
            k=recommend_k,
            nguong=None,
            tra_ve_tung_nguoi=True,
        )
        per_user[selection_method] = result.pop("_precision_tung_nguoi")
        rows.append(
            {
                "selection_method": selection_method,
                "config": json.dumps(
                    config,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                **result,
                "seconds": float(time.perf_counter() - started),
            }
        )

    comparisons = {
        "grid_vs_optuna": so_sanh_hai_mo_hinh(
            per_user["legacy_grid"],
            per_user["optuna"],
            ten_a="Legacy grid KNN",
            ten_b="Optuna KNN",
        ),
        "grid_vs_popularity": so_sanh_hai_mo_hinh(
            per_user["legacy_grid"],
            per_user["popularity"],
            ten_a="Legacy grid KNN",
            ten_b="Popularity",
        ),
        "optuna_vs_popularity": so_sanh_hai_mo_hinh(
            per_user["optuna"],
            per_user["popularity"],
            ten_a="Optuna KNN",
            ten_b="Popularity",
        ),
    }
    return pd.DataFrame(rows), comparisons


def _load_optuna_comparison(optuna_dir, grid_budget):
    trials = pd.read_csv(optuna_dir / "cv_trials.csv")
    if "similarity_transform" not in trials:
        trials["similarity_transform"] = "inverse_plus_one"
    complete = trials[trials["state"] == "COMPLETE"].copy()
    equal_budget = complete[complete["trial"] < grid_budget].copy()
    if len(equal_budget) != grid_budget:
        raise ValueError(
            f"Expected {grid_budget} complete Optuna trials for equal-budget "
            f"comparison; found {len(equal_budget)}."
        )

    equal_winner = equal_budget.loc[equal_budget["objective"].idxmax()]
    full_winner = complete.loc[complete["objective"].idxmax()]
    optuna_config = json.loads(
        (optuna_dir / "best_params.json").read_text(encoding="utf-8")
    )
    optuna_config.setdefault(
        "similarity_transform",
        "inverse_plus_one",
    )
    if int(equal_winner["trial"]) != int(full_winner["trial"]):
        raise ValueError(
            "The final Optuna winner was not available within the legacy "
            "20-evaluation budget, so the existing locked-test artifact is "
            "not an equal-budget comparison."
        )

    unique_equal = equal_budget[
        list(OPTUNA_CONFIG_COLUMNS)
    ].drop_duplicates().shape[0]
    unique_full = complete[
        list(OPTUNA_CONFIG_COLUMNS)
    ].drop_duplicates().shape[0]
    return {
        "trials": complete,
        "equal_winner": equal_winner,
        "full_winner": full_winner,
        "unique_equal": int(unique_equal),
        "unique_full": int(unique_full),
        "config": optuna_config,
    }


def _comparison_frame(
    grid_results,
    grid_search_seconds,
    optuna_info,
    test_results,
):
    grid_winner = grid_results.loc[grid_results["mean_precision"].idxmax()]
    grid_unique = grid_results[
        ["mode", "metric", "norm", "k"]
    ].drop_duplicates().shape[0]
    optuna_trials = optuna_info["trials"]

    grid_test = test_results[
        test_results["selection_method"] == "legacy_grid"
    ].iloc[0]
    optuna_test = test_results[
        test_results["selection_method"] == "optuna"
    ].iloc[0]
    precision_column = next(
        column for column in test_results if column.startswith("precision@")
    )
    recall_column = next(
        column for column in test_results if column.startswith("recall@")
    )
    hitrate_column = next(
        column for column in test_results if column.startswith("hitrate@")
    )

    return pd.DataFrame(
        [
            {
                "method": "legacy_grid_20",
                "scheduled_evaluations": len(grid_results),
                "unique_configurations": int(grid_unique),
                "cv_fits": len(grid_results) * 3,
                "best_cv_precision": float(grid_winner["mean_precision"]),
                "winner_index": int(grid_winner["schedule_index"]),
                "test_precision": float(grid_test[precision_column]),
                "test_recall": float(grid_test[recall_column]),
                "test_hitrate": float(grid_test[hitrate_column]),
                "test_coverage": float(grid_test["coverage"]),
                "search_seconds": grid_search_seconds,
            },
            {
                "method": "optuna_first_20",
                "scheduled_evaluations": 20,
                "unique_configurations": optuna_info["unique_equal"],
                "cv_fits": 60,
                "best_cv_precision": float(
                    optuna_info["equal_winner"]["objective"]
                ),
                "winner_index": int(optuna_info["equal_winner"]["trial"]),
                "test_precision": float(optuna_test[precision_column]),
                "test_recall": float(optuna_test[recall_column]),
                "test_hitrate": float(optuna_test[hitrate_column]),
                "test_coverage": float(optuna_test["coverage"]),
                "search_seconds": float(
                    optuna_trials[
                        optuna_trials["trial"] < 20
                    ]["duration_seconds"].sum()
                ),
            },
            {
                "method": f"optuna_all_{len(optuna_trials)}",
                "scheduled_evaluations": len(optuna_trials),
                "unique_configurations": optuna_info["unique_full"],
                "cv_fits": len(optuna_trials) * 3,
                "best_cv_precision": float(
                    optuna_info["full_winner"]["objective"]
                ),
                "winner_index": int(optuna_info["full_winner"]["trial"]),
                "test_precision": float(optuna_test[precision_column]),
                "test_recall": float(optuna_test[recall_column]),
                "test_hitrate": float(optuna_test[hitrate_column]),
                "test_coverage": float(optuna_test["coverage"]),
                "search_seconds": float(
                    optuna_trials["duration_seconds"].sum()
                ),
            },
        ]
    )


def _write_report(
    path,
    X,
    grid_results,
    comparison,
    test_results,
    comparisons,
    grid_config,
    optuna_config,
    recommend_k,
):
    grid_best = comparison[comparison["method"] == "legacy_grid_20"].iloc[0]
    optuna_best = comparison[comparison["method"] == "optuna_first_20"].iloc[0]
    relative_test = (
        optuna_best["test_precision"] / grid_best["test_precision"] - 1.0
        if grid_best["test_precision"] != 0
        else float("nan")
    )
    relative_cv = (
        optuna_best["best_cv_precision"]
        / grid_best["best_cv_precision"]
        - 1.0
    )
    relative_recall = (
        optuna_best["test_recall"] / grid_best["test_recall"] - 1.0
    )
    relative_hitrate = (
        optuna_best["test_hitrate"] / grid_best["test_hitrate"] - 1.0
    )
    relative_coverage = (
        optuna_best["test_coverage"] / grid_best["test_coverage"] - 1.0
    )
    speedup = (
        grid_best["search_seconds"] / optuna_best["search_seconds"]
    )
    popularity_precision = float(
        test_results[
            test_results["selection_method"] == "popularity"
        ][f"precision@{recommend_k}"].iloc[0]
    )
    best_grid_rows = grid_results.sort_values(
        "mean_precision",
        ascending=False,
    ).head(5)
    comparison_columns = [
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
    ]
    grid_columns = [
        "schedule_index",
        "experiment_group",
        "mode",
        "metric",
        "norm",
        "k",
        "mean_precision",
        "mean_recall",
        "mean_hitrate",
        "mean_coverage",
        "seconds",
    ]
    test_columns = [
        "selection_method",
        "config",
        f"precision@{recommend_k}",
        f"recall@{recommend_k}",
        f"hitrate@{recommend_k}",
        "coverage",
        "n_users_danh_gia",
        "seconds",
    ]

    content = [
        "# Legacy grid versus Optuna on real temporal folds",
        "",
        (
            f"Data: {X.shape[0]:,} users x {X.shape[1]:,} items, "
            f"{X.nnz:,} interactions."
        ),
        "",
        "## Comparison contract",
        "",
        (
            "- Both methods use the exact same timestamp-group blocks and "
            "three expanding folds: B1->B2, B1+B2->B3, B1+B2+B3->B4."
        ),
        (
            "- Equal scheduled budget is 20 candidate evaluations = 60 CV "
            "fits per method. The legacy schedule contains only 18 unique "
            "configurations because one entry is repeated three times."
        ),
        (
            "- The legacy schedule is taken unchanged from "
            "`bang_cau_hinh(False)`, including Manhattan and normalization "
            "choices that are inefficient or weak for implicit binary data."
        ),
        (
            "- Optuna's trial-16 winner was already found inside its first 20 "
            "trials; trials 21-30 did not improve the best score."
        ),
        (
            "- B5 had already been opened by the earlier Optuna run. This is "
            "therefore a prespecified retrospective benchmark, not a new "
            "unbiased holdout."
        ),
        "",
        "## Budget-matched result",
        "",
        _markdown_table(comparison[comparison_columns]),
        "",
        f"- Legacy grid winner: `{grid_config}`",
        f"- Optuna winner: `{optuna_config}`",
        (
            f"- Optuna best CV Precision@{recommend_k} relative to legacy "
            f"grid: {relative_cv:+.1%}."
        ),
        (
            f"- Optuna test Precision@{recommend_k} relative to legacy grid: "
            f"{relative_test:+.1%}."
        ),
        (
            f"- Optuna test Recall@{recommend_k}: {relative_recall:+.1%}; "
            f"HitRate@{recommend_k}: {relative_hitrate:+.1%}; "
            f"coverage: {relative_coverage:+.1%} versus legacy grid."
        ),
        (
            f"- Under the 20-evaluation budget, Optuna search was "
            f"{speedup:.1f}x faster because the legacy schedule spent most "
            "of its time recomputing dense Manhattan distances."
        ),
        (
            f"- Popularity still has the highest test Precision@{recommend_k} "
            f"({popularity_precision:.6f}); Optuna improves the old KNN but "
            "does not beat this baseline."
        ),
        "",
        "## Test models",
        "",
        _markdown_table(test_results[test_columns]),
        "",
        "## Statistical comparison",
        "",
        comparisons["grid_vs_optuna"]["ket_luan"],
        "",
        "## Top five legacy-grid entries by CV Precision",
        "",
        _markdown_table(best_grid_rows[grid_columns]),
        "",
        "## Interpretation",
        "",
        (
            "This comparison answers whether the new Optuna search procedure "
            "beats the repository's old staged schedule under the same "
            "temporal protocol and scheduled evaluation budget. It does not "
            "isolate the search algorithm alone, because the two procedures "
            "also search different hyperparameter spaces."
        ),
        "",
    ]
    path.write_text("\n".join(content), encoding="utf-8")


def main():
    args = _parse_args()
    output_dir = Path(args.output).resolve()
    optuna_dir = Path(args.optuna_dir).resolve()
    marker_path = output_dir / "retrospective_test_marker.json"

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"{output_dir} is not empty; choose a new --output directory."
        )
    required_optuna = (
        "cv_trials.csv",
        "best_params.json",
        "test_results.csv",
    )
    missing = [
        name for name in required_optuna if not (optuna_dir / name).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing Optuna artifacts in {optuna_dir}: {missing}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    X, T, _, _ = load_processed(args.data)
    blocks = make_global_temporal_blocks(X, T, n_blocks=5)
    folds, X_dev, X_test = make_expanding_window_folds(blocks)
    schedule = bang_cau_hinh(quick=False)
    optuna_info = _load_optuna_comparison(optuna_dir, len(schedule))

    print(
        f"Real data: {X.shape[0]:,} users x {X.shape[1]:,} items, "
        f"{X.nnz:,} interactions"
    )
    print(
        f"Legacy schedule: {len(schedule)} entries, "
        f"{len({_config_key(_config_without_group(c)) for c in schedule})} "
        "unique configurations"
    )
    grid_results, grid_folds, grid_seconds = _evaluate_grid(
        folds,
        schedule,
        args.recommend_k,
        output_dir,
    )
    grid_winner = grid_results.loc[grid_results["mean_precision"].idxmax()]
    grid_config = {
        key: (
            int(grid_winner[key])
            if key == "k"
            else grid_winner[key]
        )
        for key in CONFIG_COLUMNS
    }

    marker = {
        "status": "opened",
        "purpose": "prespecified retrospective legacy-grid comparison",
        "grid_winner": grid_config,
        "optuna_winner": optuna_info["config"],
        "message": (
            "B5 was already used by the prior Optuna finalization. No "
            "hyperparameter selection in this script uses B5."
        ),
    }
    _write_json(marker_path, marker)

    test_results, comparisons = _evaluate_test_models(
        X_dev,
        X_test,
        grid_config,
        optuna_info["config"],
        args.recommend_k,
        args.seed,
    )
    comparison = _comparison_frame(
        grid_results,
        grid_seconds,
        optuna_info,
        test_results,
    )

    grid_results.to_csv(output_dir / "grid_cv_results.csv", index=False)
    grid_folds.to_csv(output_dir / "grid_fold_results.csv", index=False)
    test_results.to_csv(output_dir / "test_results.csv", index=False)
    comparison.to_csv(output_dir / "comparison.csv", index=False)
    _write_json(output_dir / "grid_best_params.json", grid_config)
    _write_json(
        output_dir / "statistical_comparisons.json",
        comparisons,
    )
    block_rows = []
    prior = None
    for index, block in enumerate(blocks, start=1):
        if prior is None:
            warm_cold = {
                "n_users_evaluation": int(
                    np.count_nonzero(
                        np.diff(block.interactions.indptr)
                    )
                ),
                "n_users_warm": 0,
                "n_users_cold": int(
                    np.count_nonzero(
                        np.diff(block.interactions.indptr)
                    )
                ),
            }
            prior = block.interactions.copy()
        else:
            warm_cold = count_warm_cold_users(
                prior,
                block.interactions,
            )
            prior = (prior + block.interactions).tocsr()
        block_rows.append(
            {
                "block": f"B{index}",
                "interactions": block.interactions.nnz,
                **warm_cold,
            }
        )
    pd.DataFrame(block_rows).to_csv(
        output_dir / "temporal_blocks.csv",
        index=False,
    )
    _write_report(
        output_dir / "report.md",
        X,
        grid_results,
        comparison,
        test_results,
        comparisons,
        grid_config,
        optuna_info["config"],
        args.recommend_k,
    )
    marker["status"] = "completed"
    marker["grid_search_seconds"] = grid_seconds
    _write_json(marker_path, marker)

    print(comparison.to_string(index=False))
    print(comparisons["grid_vs_optuna"]["ket_luan"])
    print(f"Artifacts written to {output_dir}")


if __name__ == "__main__":
    main()
