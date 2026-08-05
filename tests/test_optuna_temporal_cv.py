"""Direct tests for leakage-safe temporal CV (no pytest dependency required)."""

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate.temporal_cv import (
    count_warm_cold_users,
    make_expanding_window_folds,
    make_global_temporal_blocks,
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


def main():
    test_timestamp_ties_stay_together_and_blocks_are_exhaustive()
    test_expanding_folds_never_touch_locked_test()
    test_cold_start_users_are_counted_without_future_backfill()
    test_invalid_support_is_rejected()
    print("PASS: temporal blocks, locked test, and cold-start accounting")


if __name__ == "__main__":
    main()
