"""Leakage-safe temporal blocks for recommender model selection.

The processed Online Retail data contains many products bought at exactly the
same timestamp (usually one basket/invoice).  A positional split can put items
from the same basket on both sides of a boundary.  The helpers in this module
therefore assign complete timestamp groups to global chronological blocks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class TemporalBlock:
    """One globally ordered block of interactions and matching timestamps."""

    interactions: sp.csr_matrix
    timestamps: sp.csr_matrix


@dataclass(frozen=True)
class TemporalFold:
    """One expanding-window train/validation pair."""

    number: int
    train: sp.csr_matrix
    validation: sp.csr_matrix
    train_timestamps: sp.csr_matrix
    validation_timestamps: sp.csr_matrix


def _aligned_csr(X, T):
    """Return copied CSR matrices and verify that their sparse supports match."""

    X_csr = sp.csr_matrix(X, copy=True)
    T_csr = sp.csr_matrix(T, copy=True)
    X_csr.eliminate_zeros()
    T_csr.eliminate_zeros()
    X_csr.sort_indices()
    T_csr.sort_indices()

    if X_csr.ndim != 2 or T_csr.ndim != 2:
        raise ValueError("X and T must be two-dimensional matrices.")
    if X_csr.shape != T_csr.shape:
        raise ValueError(
            "X and T must have the same shape; "
            f"received {X_csr.shape} and {T_csr.shape}."
        )
    if not (
        np.array_equal(X_csr.indptr, T_csr.indptr)
        and np.array_equal(X_csr.indices, T_csr.indices)
    ):
        raise ValueError(
            "X and T must contain values at exactly the same user-item positions."
        )
    if X_csr.nnz == 0:
        raise ValueError("Cannot create temporal blocks from an empty matrix.")
    if not np.isfinite(T_csr.data).all():
        raise ValueError("T contains a non-finite timestamp.")

    return X_csr, T_csr


def _balanced_timestamp_cutoffs(timestamps, n_blocks):
    """Choose group boundaries close to equal interaction-count targets."""

    unique_times, counts = np.unique(timestamps, return_counts=True)
    if unique_times.size < n_blocks:
        raise ValueError(
            f"Need at least {n_blocks} distinct timestamps; "
            f"received {unique_times.size}."
        )

    cumulative = np.cumsum(counts)
    targets = (
        np.arange(1, n_blocks, dtype=float)
        * timestamps.size
        / n_blocks
    )
    cutoff_indices = []
    previous = -1

    for boundary_number, target in enumerate(targets, start=1):
        candidate = int(np.searchsorted(cumulative, target, side="left"))
        minimum = previous + 1
        groups_still_needed = n_blocks - boundary_number
        maximum = unique_times.size - groups_still_needed - 1
        candidate = min(max(candidate, minimum), maximum)
        cutoff_indices.append(candidate)
        previous = candidate

    return unique_times[np.asarray(cutoff_indices, dtype=int)]


def make_global_temporal_blocks(X, T, n_blocks=5):
    """Split interactions into global chronological blocks without tie leakage.

    Blocks are balanced by interaction count as closely as timestamp groups
    allow.  Every interaction with the same timestamp is assigned to the same
    block, so all times in block ``i`` are strictly earlier than all times in
    block ``i + 1``.
    """

    if not isinstance(n_blocks, (int, np.integer)) or n_blocks < 3:
        raise ValueError("n_blocks must be an integer greater than or equal to 3.")

    X_csr, T_csr = _aligned_csr(X, T)
    cutoffs = _balanced_timestamp_cutoffs(T_csr.data, int(n_blocks))
    block_ids = np.searchsorted(cutoffs, T_csr.data, side="left")

    rows = np.repeat(
        np.arange(X_csr.shape[0], dtype=np.int64),
        np.diff(X_csr.indptr),
    )
    cols = X_csr.indices
    shape = X_csr.shape
    blocks = []

    for block_id in range(int(n_blocks)):
        mask = block_ids == block_id
        interactions = sp.csr_matrix(
            (X_csr.data[mask], (rows[mask], cols[mask])),
            shape=shape,
        )
        timestamps = sp.csr_matrix(
            (T_csr.data[mask], (rows[mask], cols[mask])),
            shape=shape,
        )
        blocks.append(TemporalBlock(interactions, timestamps))

    return blocks


def make_expanding_window_folds(blocks):
    """Build expanding folds and reserve the final block as locked test.

    For five blocks this returns three folds:
    B1 -> B2, B1+B2 -> B3, and B1+B2+B3 -> B4.  B5 is never included in a
    model-selection fold.
    """

    blocks = list(blocks)
    if len(blocks) < 3:
        raise ValueError("At least three temporal blocks are required.")

    shape = blocks[0].interactions.shape
    for block in blocks:
        if block.interactions.shape != shape or block.timestamps.shape != shape:
            raise ValueError("All temporal blocks must have the same shape.")

    folds = []
    train = blocks[0].interactions.copy().tocsr()
    train_timestamps = blocks[0].timestamps.copy().tocsr()

    for fold_index, validation_block in enumerate(blocks[1:-1], start=1):
        folds.append(
            TemporalFold(
                number=fold_index,
                train=train.copy(),
                validation=validation_block.interactions.copy(),
                train_timestamps=train_timestamps.copy(),
                validation_timestamps=validation_block.timestamps.copy(),
            )
        )
        train = (train + validation_block.interactions).tocsr()
        train_timestamps = (
            train_timestamps + validation_block.timestamps
        ).tocsr()

    dev = train
    test = blocks[-1].interactions.copy().tocsr()
    return folds, dev, test


def count_warm_cold_users(X_train, X_evaluation):
    """Count evaluation users with and without prior training interactions."""

    X_train = sp.csr_matrix(X_train)
    X_evaluation = sp.csr_matrix(X_evaluation)
    if X_train.shape != X_evaluation.shape:
        raise ValueError("Training and evaluation matrices must have the same shape.")

    has_history = np.diff(X_train.indptr) > 0
    is_evaluated = np.diff(X_evaluation.indptr) > 0
    warm = int(np.count_nonzero(has_history & is_evaluated))
    cold = int(np.count_nonzero(~has_history & is_evaluated))
    return {
        "n_users_evaluation": int(np.count_nonzero(is_evaluated)),
        "n_users_warm": warm,
        "n_users_cold": cold,
    }
