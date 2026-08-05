"""Direct tests for leakage-safe temporal CV (no pytest dependency required)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate.temporal_cv import (
    count_warm_cold_users,
    make_expanding_window_folds,
    make_global_temporal_blocks,
)
from run_optuna_cv import (
    SIMILARITY_TRANSFORM_NAMES,
    _best_config,
    _suggest_config,
)


class _FakeTrial:
    def __init__(self, selections):
        self.selections = selections
        self.calls = []

    def suggest_categorical(self, name, choices):
        self.calls.append(name)
        value = self.selections.get(name, choices[0])
        assert value in choices
        return value


def _search_args():
    return SimpleNamespace(
        modes=["item_based", "user_based"],
        metrics=["cosine", "euclidean"],
        norms=["none", "l2"],
        neighbors=[5, 10],
        shrinkage=[0.0, 100.0],
        similarity_transforms=list(SIMILARITY_TRANSFORM_NAMES),
    )


def _fixture():
    rows = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    cols = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    values = np.ones(rows.size)
    # Timestamp 20 is deliberately tied across users and items.
    times = np.array([10, 20, 20, 40, 50, 10, 20, 30, 40, 50])
    shape = (2, 5)
    X = sp.csr_matrix((values, (rows, cols)), shape=shape)
    T = sp.csr_matrix((times, (rows, cols)), shape=shape)
    return X, T


def test_timestamp_ties_stay_together_and_blocks_are_exhaustive():
    X, T = _fixture()
    blocks = make_global_temporal_blocks(X, T, n_blocks=5)

    assert len(blocks) == 5
    assert sum(block.interactions.nnz for block in blocks) == X.nnz

    reconstructed = sum(
        (block.interactions for block in blocks),
        start=sp.csr_matrix(X.shape),
    )
    assert (reconstructed != X).nnz == 0

    timestamp_to_block = {}
    for block_index, block in enumerate(blocks):
        for timestamp in np.unique(block.timestamps.data):
            assert timestamp not in timestamp_to_block
            timestamp_to_block[int(timestamp)] = block_index

    assert set(timestamp_to_block) == {10, 20, 30, 40, 50}
    assert timestamp_to_block[20] == 1

    for earlier, later in zip(blocks, blocks[1:]):
        assert earlier.timestamps.data.max() < later.timestamps.data.min()


def test_expanding_folds_never_touch_locked_test():
    X, T = _fixture()
    blocks = make_global_temporal_blocks(X, T, n_blocks=5)
    folds, dev, test = make_expanding_window_folds(blocks)

    assert len(folds) == 3
    assert [fold.train.nnz for fold in folds] == [2, 5, 6]
    assert [fold.validation.nnz for fold in folds] == [3, 1, 2]
    assert dev.nnz == 8
    assert test.nnz == 2
    assert (dev.multiply(test)).nnz == 0
    assert ((dev + test) != X).nnz == 0

    for fold in folds:
        assert (fold.train.multiply(fold.validation)).nnz == 0
        assert (fold.train.multiply(test)).nnz == 0
        assert (fold.validation.multiply(test)).nnz == 0
        assert (
            fold.train_timestamps.data.max()
            < fold.validation_timestamps.data.min()
        )


def test_cold_start_users_are_counted_without_future_backfill():
    rows = np.array([0, 0, 1])
    cols = np.array([0, 1, 1])
    train = sp.csr_matrix(
        (np.ones(1), (rows[:1], cols[:1])),
        shape=(2, 2),
    )
    validation = sp.csr_matrix(
        (np.ones(2), (rows[1:], cols[1:])),
        shape=(2, 2),
    )

    counts = count_warm_cold_users(train, validation)
    assert counts == {
        "n_users_evaluation": 2,
        "n_users_warm": 1,
        "n_users_cold": 1,
    }
    assert train[1].nnz == 0


def test_invalid_support_is_rejected():
    X, T = _fixture()
    bad_T = T.copy().tolil()
    bad_T[0, 0] = 0

    try:
        make_global_temporal_blocks(X, bad_T.tocsr(), n_blocks=5)
    except ValueError as exc:
        assert "same user-item positions" in str(exc)
    else:
        raise AssertionError("Expected a support mismatch to be rejected.")


def test_cosine_does_not_spend_a_transform_trial_parameter():
    trial = _FakeTrial({"metric": "cosine"})
    config = _suggest_config(trial, _search_args())

    assert config["similarity_transform"] == "inverse_plus_one"
    assert "similarity_transform" not in trial.calls


def test_distance_metric_can_select_exp_neg_transform():
    trial = _FakeTrial(
        {
            "metric": "euclidean",
            "similarity_transform": "exp_neg",
        }
    )
    config = _suggest_config(trial, _search_args())

    assert config["similarity_transform"] == "exp_neg"
    assert "similarity_transform" in trial.calls
    assert "negative" not in SIMILARITY_TRANSFORM_NAMES


def test_legacy_trial_defaults_to_inverse_transform():
    study = SimpleNamespace(
        best_trial=SimpleNamespace(
            params={
                "mode": "item_based",
                "metric": "euclidean",
                "norm": "none",
                "neighbors": 5,
                "shrinkage": 100.0,
            }
        )
    )

    config = _best_config(study)
    assert config["similarity_transform"] == "inverse_plus_one"


def main():
    test_timestamp_ties_stay_together_and_blocks_are_exhaustive()
    test_expanding_folds_never_touch_locked_test()
    test_cold_start_users_are_counted_without_future_backfill()
    test_invalid_support_is_rejected()
    test_cosine_does_not_spend_a_transform_trial_parameter()
    test_distance_metric_can_select_exp_neg_transform()
    test_legacy_trial_defaults_to_inverse_transform()
    print("PASS: temporal blocks, locked test, and cold-start accounting")


if __name__ == "__main__":
    main()
