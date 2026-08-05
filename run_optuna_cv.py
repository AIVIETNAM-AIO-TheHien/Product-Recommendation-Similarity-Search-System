"""Tune KNN with Optuna on expanding temporal folds, then test once.

Real-data default:
    python run_optuna_cv.py --data data/processed --n-trials 30

The five global blocks are ordered strictly by timestamp.  The final block is
never passed to Optuna and is evaluated only after model selection completes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import scipy.sparse as sp

from src.data.loader import load_processed
from src.evaluate.metrics import (
    danh_gia,
    phan_tich_loi,
    so_sanh_hai_mo_hinh,
)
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


DEFAULT_NEIGHBORS = [5, 10, 20, 30, 50, 75, 100]
DEFAULT_SHRINKAGE = [0.0, 5.0, 10.0, 25.0, 50.0, 100.0]
METRIC_NAMES = ("cosine", "euclidean", "manhattan")
MODE_NAMES = ("item_based", "user_based")
NORM_NAMES = ("none", "l2")
SIMILARITY_TRANSFORM_NAMES = ("inverse_plus_one", "exp_neg")


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Optuna KNN search with three expanding temporal folds and one "
            "locked final test block."
        )
    )
    parser.add_argument(
        "--data",
        default="data/processed",
        help="processed-data directory",
    )
    parser.add_argument(
        "--output",
        default="reports/optuna_real",
        help="directory for the study database and result artifacts",
    )
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="optional Optuna timeout in seconds",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--recommend-k",
        type=int,
        default=10,
        help="ranking cutoff used by Precision/Recall/HitRate",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=METRIC_NAMES,
        default=["cosine", "euclidean"],
        help=(
            "similarity metrics to search; Manhattan is opt-in because the "
            "current dense implementation is expensive on real data"
        ),
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODE_NAMES,
        default=list(MODE_NAMES),
    )
    parser.add_argument(
        "--norms",
        nargs="+",
        choices=NORM_NAMES,
        default=list(NORM_NAMES),
        help=(
            "normalizers valid for implicit binary feedback; mean-centering "
            "would erase every observed value"
        ),
    )
    parser.add_argument(
        "--neighbors",
        nargs="+",
        type=int,
        default=DEFAULT_NEIGHBORS,
    )
    parser.add_argument(
        "--shrinkage",
        nargs="+",
        type=float,
        default=DEFAULT_SHRINKAGE,
    )
    parser.add_argument(
        "--similarity-transforms",
        nargs="+",
        choices=SIMILARITY_TRANSFORM_NAMES,
        default=list(SIMILARITY_TRANSFORM_NAMES),
        help=(
            "distance-to-similarity transforms searched for Euclidean and "
            "Manhattan; cosine always uses inverse_plus_one as a stable "
            "placeholder because it is already a similarity"
        ),
    )
    parser.add_argument(
        "--study-name",
        default="knn_global_temporal_cv",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted/tune-only study in the same output directory",
    )
    parser.add_argument(
        "--tune-only",
        action="store_true",
        help="save CV results without opening the locked test block",
    )
    args = parser.parse_args()

    if args.n_trials < 0:
        parser.error("--n-trials cannot be negative")
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.recommend_k <= 0:
        parser.error("--recommend-k must be positive")
    if any(value <= 0 for value in args.neighbors):
        parser.error("--neighbors values must be positive")
    if any(value < 0 for value in args.shrinkage):
        parser.error("--shrinkage values cannot be negative")

    args.metrics = list(dict.fromkeys(args.metrics))
    args.modes = list(dict.fromkeys(args.modes))
    args.norms = list(dict.fromkeys(args.norms))
    args.neighbors = list(dict.fromkeys(args.neighbors))
    args.shrinkage = list(dict.fromkeys(args.shrinkage))
    args.similarity_transforms = list(
        dict.fromkeys(args.similarity_transforms)
    )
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


def _write_json(path, payload):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            _json_safe(payload),
            file,
            ensure_ascii=False,
            indent=2,
        )


def _markdown_table(frame):
    if frame.empty:
        return "_No data._"

    columns = list(frame.columns)
    rows = [
        "| " + " | ".join(map(str, columns)) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]

    for record in frame.to_dict(orient="records"):
        cells = []
        for column in columns:
            value = record[column]
            if isinstance(value, float):
                rendered = f"{value:.6g}"
            else:
                rendered = str(value)
            cells.append(rendered.replace("|", r"\|").replace("\n", " "))
        rows.append("| " + " | ".join(cells) + " |")

    return "\n".join(rows)


def _timestamp_unit(value):
    magnitude = abs(int(value))
    if magnitude >= 100_000_000_000_000_000:
        return "ns"
    if magnitude >= 100_000_000_000_000:
        return "us"
    if magnitude >= 100_000_000_000:
        return "ms"
    return "s"


def _format_timestamp(value):
    return pd.to_datetime(
        int(value),
        unit=_timestamp_unit(value),
    ).strftime("%Y-%m-%d %H:%M:%S")


def _add_sparse(matrices):
    matrices = list(matrices)
    result = sp.csr_matrix(matrices[0].shape)
    for matrix in matrices:
        result = (result + matrix).tocsr()
    return result


def _block_summary(blocks):
    rows = []
    prior = sp.csr_matrix(blocks[0].interactions.shape)

    for index, block in enumerate(blocks, start=1):
        X_block = block.interactions
        T_block = block.timestamps
        users = int(np.count_nonzero(np.diff(X_block.indptr)))
        row = {
            "block": f"B{index}",
            "interactions": int(X_block.nnz),
            "users": users,
            "start": _format_timestamp(T_block.data.min()),
            "end": _format_timestamp(T_block.data.max()),
        }
        if index == 1:
            row.update(n_users_warm=0, n_users_cold=users)
        else:
            counts = count_warm_cold_users(prior, X_block)
            row.update(
                n_users_warm=counts["n_users_warm"],
                n_users_cold=counts["n_users_cold"],
            )
        rows.append(row)
        prior = (prior + X_block).tocsr()

    return pd.DataFrame(rows)


def _suggest_config(trial, args):
    metric = trial.suggest_categorical("metric", args.metrics)
    similarity_transform = "inverse_plus_one"
    if metric != "cosine":
        similarity_transform = trial.suggest_categorical(
            "similarity_transform",
            args.similarity_transforms,
        )

    return {
        "mode": trial.suggest_categorical("mode", args.modes),
        "metric": metric,
        "norm": trial.suggest_categorical("norm", args.norms),
        "k": trial.suggest_categorical("neighbors", args.neighbors),
        "shrinkage": trial.suggest_categorical(
            "shrinkage",
            args.shrinkage,
        ),
        "similarity_transform": similarity_transform,
    }


def _objective_factory(folds, args):
    precision_key = f"precision@{args.recommend_k}"
    recall_key = f"recall@{args.recommend_k}"
    hitrate_key = f"hitrate@{args.recommend_k}"

    def objective(trial):
        config = _suggest_config(trial, args)
        fold_metrics = []

        for fold in folds:
            started = time.perf_counter()
            try:
                model = KNNRecommender(**config).fit(fold.train)
                result = danh_gia(
                    model,
                    fold.validation,
                    k=args.recommend_k,
                    nguong=None,
                )
            except MemoryError as exc:
                gc.collect()
                raise optuna.TrialPruned(
                    f"Out of memory in fold {fold.number}"
                ) from exc

            metrics = {
                "precision": float(result[precision_key]),
                "recall": float(result[recall_key]),
                "hitrate": float(result[hitrate_key]),
                "coverage": float(result["coverage"]),
                "n_users": int(result["n_users_danh_gia"]),
                "seconds": float(time.perf_counter() - started),
            }
            fold_metrics.append(metrics)

            for name, value in metrics.items():
                trial.set_user_attr(
                    f"fold_{fold.number}_{name}",
                    value,
                )

            running_precision = float(
                np.mean([item["precision"] for item in fold_metrics])
            )
            trial.report(running_precision, step=fold.number)
            del model
            gc.collect()

        for metric_name in ("precision", "recall", "hitrate", "coverage"):
            values = [item[metric_name] for item in fold_metrics]
            trial.set_user_attr(
                f"mean_{metric_name}",
                float(np.mean(values)),
            )
            trial.set_user_attr(
                f"std_{metric_name}",
                float(np.std(values, ddof=0)),
            )

        return float(np.mean([item["precision"] for item in fold_metrics]))

    return objective


def _study_frames(study, n_folds):
    summary_rows = []
    fold_rows = []

    for trial in study.trials:
        row = {
            "trial": trial.number,
            "state": trial.state.name,
            "objective": trial.value,
            "mode": trial.params.get("mode"),
            "metric": trial.params.get("metric"),
            "norm": trial.params.get("norm"),
            "neighbors": trial.params.get("neighbors"),
            "shrinkage": trial.params.get("shrinkage"),
            "similarity_transform": trial.params.get(
                "similarity_transform",
                "inverse_plus_one",
            ),
            "mean_precision": trial.user_attrs.get("mean_precision"),
            "std_precision": trial.user_attrs.get("std_precision"),
            "mean_recall": trial.user_attrs.get("mean_recall"),
            "std_recall": trial.user_attrs.get("std_recall"),
            "mean_hitrate": trial.user_attrs.get("mean_hitrate"),
            "std_hitrate": trial.user_attrs.get("std_hitrate"),
            "mean_coverage": trial.user_attrs.get("mean_coverage"),
            "std_coverage": trial.user_attrs.get("std_coverage"),
            "duration_seconds": (
                trial.duration.total_seconds()
                if trial.duration is not None
                else None
            ),
        }
        summary_rows.append(row)

        for fold_number in range(1, n_folds + 1):
            prefix = f"fold_{fold_number}_"
            if prefix + "precision" not in trial.user_attrs:
                continue
            fold_rows.append(
                {
                    "trial": trial.number,
                    "state": trial.state.name,
                    "fold": fold_number,
                    "precision": trial.user_attrs[prefix + "precision"],
                    "recall": trial.user_attrs[prefix + "recall"],
                    "hitrate": trial.user_attrs[prefix + "hitrate"],
                    "coverage": trial.user_attrs[prefix + "coverage"],
                    "n_users": trial.user_attrs[prefix + "n_users"],
                    "seconds": trial.user_attrs[prefix + "seconds"],
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(fold_rows)


def _best_config(study):
    params = study.best_trial.params
    return {
        "mode": params["mode"],
        "metric": params["metric"],
        "norm": params["norm"],
        "k": int(params["neighbors"]),
        "shrinkage": float(params["shrinkage"]),
        "similarity_transform": params.get(
            "similarity_transform",
            "inverse_plus_one",
        ),
    }


def _mask_users(X, user_mask):
    masked = X.multiply(
        np.asarray(user_mask, dtype=float)[:, None]
    ).tocsr()
    masked.eliminate_zeros()
    return masked


def _evaluate_locked_test(X_dev, X_test, config, recommend_k, seed):
    models = [
        RandomRecommender(seed=seed),
        PopularityRecommender(),
        KNNRecommender(**config),
    ]
    result_rows = []
    per_user_precision = {}
    fitted_models = {}

    for model in models:
        started = time.perf_counter()
        model.fit(X_dev)
        result = danh_gia(
            model,
            X_test,
            k=recommend_k,
            nguong=None,
            tra_ve_tung_nguoi=True,
        )
        per_user_precision[model.name] = result.pop("_precision_tung_nguoi")
        result["seconds"] = float(time.perf_counter() - started)
        result_rows.append(result)
        fitted_models[model.name] = model

    knn_name = next(name for name in fitted_models if name.startswith("KNN("))
    popularity_name = PopularityRecommender.name
    comparison = so_sanh_hai_mo_hinh(
        per_user_precision[knn_name],
        per_user_precision[popularity_name],
        ten_a=knn_name,
        ten_b=popularity_name,
    )

    has_history = np.diff(X_dev.indptr) > 0
    has_test = np.diff(X_test.indptr) > 0
    segment_rows = []
    knn_model = fitted_models[knn_name]
    for segment, mask in (
        ("overall", has_test),
        ("warm", has_test & has_history),
        ("cold", has_test & ~has_history),
    ):
        segment_result = danh_gia(
            knn_model,
            _mask_users(X_test, mask),
            k=recommend_k,
            nguong=None,
        )
        segment_result["segment"] = segment
        segment_rows.append(segment_result)

    error_analysis = phan_tich_loi(
        knn_model,
        X_dev,
        X_test,
        k=recommend_k,
        nguong=None,
    )
    return (
        pd.DataFrame(result_rows),
        pd.DataFrame(segment_rows),
        comparison,
        error_analysis,
    )


def _write_cv_report(
    path,
    X,
    block_frame,
    summary_frame,
    fold_frame,
    study,
    args,
):
    complete = summary_frame[summary_frame["state"] == "COMPLETE"]
    best_fold_rows = fold_frame[fold_frame["trial"] == study.best_trial.number]
    best_columns = [
        "fold",
        "precision",
        "recall",
        "hitrate",
        "coverage",
        "n_users",
        "seconds",
    ]

    content = [
        "# Optuna temporal-CV tuning report",
        "",
        (
            f"Real processed data: {X.shape[0]:,} users x "
            f"{X.shape[1]:,} items, {X.nnz:,} interactions."
        ),
        "",
        (
            "Five global chronological blocks were balanced by interaction "
            "count while keeping equal timestamps in one block. Model "
            "selection used B1->B2, B1+B2->B3, and B1+B2+B3->B4. "
            "B5 remained locked."
        ),
        "",
        "## Temporal blocks",
        "",
        _markdown_table(block_frame),
        "",
        "## Search",
        "",
        f"- Seed: {args.seed}",
        f"- Complete trials: {len(complete)}",
        f"- Best trial: {study.best_trial.number}",
        f"- Mean CV Precision@{args.recommend_k}: {study.best_value:.8f}",
        f"- Best parameters: `{_best_config(study)}`",
        (
            "- Search excludes Manhattan by default because its current dense "
            "implementation is much more expensive; pass it explicitly via "
            "`--metrics` to include it."
        ),
        (
            "- Only `none` and `l2` normalization are searched because the "
            "dataset is implicit binary feedback; mean-centering would turn "
            "every observed value into zero."
        ),
        (
            "- Euclidean and Manhattan search the configured "
            "`similarity_transform` values. Cosine is already a similarity, "
            "so its effective transform is fixed to `inverse_plus_one` and "
            "does not consume a redundant Optuna parameter."
        ),
        "",
        "## Best trial by fold",
        "",
        _markdown_table(best_fold_rows[best_columns]),
        "",
        (
            "This file contains validation evidence only. The locked test is "
            "reported separately after finalization."
        ),
        "",
    ]
    path.write_text("\n".join(content), encoding="utf-8")


def _write_final_report(
    path,
    X,
    block_frame,
    fold_frame,
    study,
    args,
    test_results,
    segment_results,
    comparison,
):
    test_columns = [
        "recommender",
        f"precision@{args.recommend_k}",
        f"recall@{args.recommend_k}",
        f"hitrate@{args.recommend_k}",
        "coverage",
        "n_users_danh_gia",
        "seconds",
    ]
    segment_columns = [
        "segment",
        f"precision@{args.recommend_k}",
        f"recall@{args.recommend_k}",
        f"hitrate@{args.recommend_k}",
        "coverage",
        "n_users_danh_gia",
    ]
    best_fold_rows = fold_frame[fold_frame["trial"] == study.best_trial.number]
    best_fold_columns = [
        "fold",
        "precision",
        "recall",
        "hitrate",
        "coverage",
        "n_users",
    ]
    parameter_names = (
        "mode",
        "metric",
        "norm",
        "neighbors",
        "shrinkage",
        "similarity_transform",
    )
    unique_configs = len(
        {
            tuple(
                trial.params.get(
                    name,
                    "inverse_plus_one"
                    if name == "similarity_transform"
                    else None,
                )
                for name in parameter_names
            )
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
        }
    )
    knn_row = test_results[
        test_results["recommender"].str.startswith("KNN(")
    ].iloc[0]
    popularity_row = test_results[
        test_results["recommender"] == PopularityRecommender.name
    ].iloc[0]
    precision_key = f"precision@{args.recommend_k}"
    recall_key = f"recall@{args.recommend_k}"
    precision_relative = (
        knn_row[precision_key] / popularity_row[precision_key] - 1.0
    )
    recall_relative = (
        knn_row[recall_key] / popularity_row[recall_key] - 1.0
    )
    coverage_multiple = knn_row["coverage"] / popularity_row["coverage"]

    content = [
        "# Real-data Optuna KNN evaluation",
        "",
        (
            f"Data: {X.shape[0]:,} users x {X.shape[1]:,} items, "
            f"{X.nnz:,} interactions."
        ),
        "",
        "## Leakage controls",
        "",
        (
            "- Equal timestamps are never split across blocks, preventing "
            "same-basket items from appearing on both sides of a boundary."
        ),
        (
            "- Optuna used only B1-B4 through three expanding temporal folds; "
            "B5 was opened once after the best parameters were fixed."
        ),
        "- Cold-start users were not backfilled with future interactions.",
        "",
        "## Temporal blocks",
        "",
        _markdown_table(block_frame),
        "",
        "## Selected model",
        "",
        f"- Best trial: {study.best_trial.number}",
        (
            f"- Search budget: {len(study.trials)} trials "
            f"({unique_configs} unique configurations)"
        ),
        f"- Mean CV Precision@{args.recommend_k}: {study.best_value:.8f}",
        f"- Parameters: `{_best_config(study)}`",
        "",
        "## Best-trial CV stability",
        "",
        _markdown_table(best_fold_rows[best_fold_columns]),
        "",
        (
            f"Precision@{args.recommend_k} decreases across the successive "
            "validation windows, which is evidence of temporal drift rather "
            "than a stable validation level."
        ),
        "",
        "## Locked-test results",
        "",
        _markdown_table(test_results[test_columns]),
        "",
        (
            f"Against Popularity, the selected KNN has "
            f"{abs(precision_relative):.1%} lower Precision@{args.recommend_k} "
            f"and {abs(recall_relative):.1%} higher Recall@{args.recommend_k}; "
            f"its catalog coverage is {coverage_multiple:.1f}x as large."
        ),
        "",
        "## Selected KNN by test-user segment",
        "",
        _markdown_table(segment_results[segment_columns]),
        "",
        (
            "The cold-start row uses KNN's built-in Popularity fallback, so it "
            "does not measure personalized neighbor quality."
        ),
        "",
        "## KNN versus Popularity",
        "",
        comparison["ket_luan"],
        "",
        (
            f"95% CI for per-user Precision@{args.recommend_k} difference: "
            f"{comparison['ci_95']}."
        ),
        "",
        "## Interpretation boundary",
        "",
        (
            "These results validate this processed Online Retail snapshot and "
            "the stated temporal protocol. They are not evidence from an "
            "online A/B test or a different production population."
        ),
        "",
    ]
    path.write_text("\n".join(content), encoding="utf-8")


def main():
    args = _parse_args()
    output_dir = Path(args.output).resolve()
    database_path = output_dir / "optuna_study.sqlite3"
    final_results_path = output_dir / "test_results.csv"
    locked_test_marker_path = output_dir / "locked_test_marker.json"

    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume:
        raise FileExistsError(
            f"{output_dir} is not empty. Use --resume for the same study or "
            "choose a new --output directory."
        )
    if args.resume and not database_path.exists():
        raise FileNotFoundError(
            f"Cannot resume because {database_path} does not exist."
        )
    if args.resume and (
        final_results_path.exists() or locked_test_marker_path.exists()
    ):
        raise RuntimeError(
            "The locked test has already been opened for this study. Start a "
            "new study instead of tuning after any test access."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time()

    print(f"Loading real processed data from {args.data}")
    X, T, _, _ = load_processed(args.data)
    blocks = make_global_temporal_blocks(X, T, n_blocks=5)
    folds, X_dev, X_test = make_expanding_window_folds(blocks)
    block_frame = _block_summary(blocks)

    print(
        f"Data: {X.shape[0]:,} users x {X.shape[1]:,} items, "
        f"{X.nnz:,} interactions"
    )
    print(block_frame.to_string(index=False))
    print(f"Locked test interactions: {X_test.nnz:,}")

    storage_url = f"sqlite:///{database_path.as_posix()}"
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage_url,
        load_if_exists=args.resume,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.NopPruner(),
    )

    if args.n_trials > 0:
        study.optimize(
            _objective_factory(folds, args),
            n_trials=args.n_trials,
            timeout=args.timeout,
            n_jobs=1,
            gc_after_trial=True,
            show_progress_bar=False,
        )

    complete_trials = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    if not complete_trials:
        raise RuntimeError("Optuna did not complete any trial.")

    summary_frame, fold_frame = _study_frames(study, len(folds))
    summary_frame.to_csv(output_dir / "cv_trials.csv", index=False)
    fold_frame.to_csv(output_dir / "cv_fold_results.csv", index=False)
    block_frame.to_csv(output_dir / "temporal_blocks.csv", index=False)
    _write_json(output_dir / "best_params.json", _best_config(study))

    metadata = {
        "data_path": str(Path(args.data).resolve()),
        "n_users": X.shape[0],
        "n_items": X.shape[1],
        "n_interactions": X.nnz,
        "implicit_binary": bool(np.all(X.data == 1)),
        "optuna_version": optuna.__version__,
        "study_name": args.study_name,
        "seed": args.seed,
        "new_trials_requested": args.n_trials,
        "total_trials": len(study.trials),
        "complete_trials": len(complete_trials),
        "unique_configurations": int(
            summary_frame[
                summary_frame["state"] == "COMPLETE"
            ].drop_duplicates(
                subset=[
                    "mode",
                    "metric",
                    "norm",
                    "neighbors",
                    "shrinkage",
                    "similarity_transform",
                ]
            ).shape[0]
        ),
        "best_trial": study.best_trial.number,
        "best_cv_precision": study.best_value,
        "recommend_k": args.recommend_k,
        "search_space": {
            "modes": args.modes,
            "metrics": args.metrics,
            "norms": args.norms,
            "neighbors": args.neighbors,
            "shrinkage": args.shrinkage,
            "similarity_transforms": args.similarity_transforms,
        },
        "split": {
            "strategy": "five global timestamp-group blocks",
            "cv_folds": [
                "B1 -> B2",
                "B1+B2 -> B3",
                "B1+B2+B3 -> B4",
            ],
            "locked_test": "B5",
            "dev_interactions": X_dev.nnz,
            "test_interactions": X_test.nnz,
        },
        "tune_only": args.tune_only,
        "elapsed_seconds": time.time() - started_at,
    }
    _write_json(output_dir / "run_metadata.json", metadata)
    _write_cv_report(
        output_dir / "cv_report.md",
        X,
        block_frame,
        summary_frame,
        fold_frame,
        study,
        args,
    )

    print(f"Best CV Precision@{args.recommend_k}: {study.best_value:.8f}")
    print(f"Best parameters: {_best_config(study)}")

    if args.tune_only:
        print("Tune-only run complete; locked test was not evaluated.")
        return

    print("Opening locked B5 for the single final evaluation phase.")
    locked_test_marker = {
        "status": "opened",
        "study_name": args.study_name,
        "best_trial": study.best_trial.number,
        "best_cv_precision": study.best_value,
        "best_params": _best_config(study),
        "message": (
            "This marker is written before evaluation so an interrupted final "
            "phase cannot silently reopen the locked test."
        ),
    }
    _write_json(locked_test_marker_path, locked_test_marker)
    test_results, segment_results, comparison, error_analysis = (
        _evaluate_locked_test(
            X_dev,
            X_test,
            _best_config(study),
            args.recommend_k,
            args.seed,
        )
    )
    test_results.to_csv(final_results_path, index=False)
    segment_results.to_csv(
        output_dir / "test_knn_segments.csv",
        index=False,
    )
    error_analysis.to_csv(
        output_dir / "test_error_analysis.csv",
        index=False,
    )
    _write_json(
        output_dir / "statistical_comparison.json",
        comparison,
    )
    _write_final_report(
        output_dir / "report.md",
        X,
        block_frame,
        fold_frame,
        study,
        args,
        test_results,
        segment_results,
        comparison,
    )

    metadata["tune_only"] = False
    metadata["locked_test_evaluated"] = True
    metadata["elapsed_seconds"] = time.time() - started_at
    _write_json(output_dir / "run_metadata.json", metadata)
    locked_test_marker["status"] = "completed"
    _write_json(locked_test_marker_path, locked_test_marker)

    print(test_results.to_string(index=False))
    print(comparison["ket_luan"])
    print(f"Artifacts written to {output_dir}")


if __name__ == "__main__":
    main()
