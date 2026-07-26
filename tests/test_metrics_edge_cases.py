"""Các edge case bổ sung; không thay đổi bộ test gốc của project."""

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics.pairwise import (
    cosine_similarity as sk_cosine,
    euclidean_distances as sk_euclidean,
    manhattan_distances as sk_manhattan,
)

from src.similarity.metrics import (
    AVAILABLE_METRICS,
    AVAILABLE_NORMALIZERS,
    cosine_similarity,
    euclidean_distance,
    get_similarity,
    manhattan_distance,
    normalize,
)


def test_normalize_constant_columns_and_zero_rows_are_finite():
    X = np.array([[2, 5, 0], [2, 5, 0], [2, 5, 0]], dtype=np.int32)

    for method in AVAILABLE_NORMALIZERS:
        result = normalize(X, method)
        assert result.dtype == np.float64
        assert np.isfinite(result).all()

    np.testing.assert_array_equal(normalize(X, "minmax"), np.zeros_like(X))
    np.testing.assert_array_equal(normalize(X, "zscore"), np.zeros_like(X))
    np.testing.assert_array_equal(
        normalize(np.zeros((2, 3)), "l2"), np.zeros((2, 3))
    )


def test_mean_center_ignores_zeros_and_handles_all_zero_row():
    X = np.array([[5.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, -3.0]])
    expected = np.array([[2.0, 0.0, -2.0], [0.0, 0.0, 0.0], [1.0, 0.0, -1.0]])
    np.testing.assert_allclose(normalize(X, "mean_center"), expected)


@pytest.mark.parametrize(
    ("function", "reference"),
    [
        (euclidean_distance, sk_euclidean),
        (manhattan_distance, sk_manhattan),
        (cosine_similarity, sk_cosine),
    ],
)
def test_metrics_with_negative_values_match_sklearn(function, reference):
    X = np.array([[1.0, -2.0, 3.0], [0.0, 0.0, 0.0], [-4.0, 2.0, 1.0]])
    Y = np.array([[-1.0, 2.0, -3.0], [4.0, 0.0, -2.0]])
    result = function(X, Y)

    assert result.shape == (3, 2)
    assert result.dtype == np.float64
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, reference(X, Y), atol=1e-8)


@pytest.mark.parametrize("metric", AVAILABLE_METRICS)
def test_get_similarity_supports_sparse_and_mixed_input(metric):
    dense_X = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [3.0, 1.0, 0.0]])
    dense_Y = np.array([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])

    expected = get_similarity(dense_X, dense_Y, metric)
    sparse_result = get_similarity(sp.csr_matrix(dense_X), sp.csc_matrix(dense_Y), metric)
    mixed_result = get_similarity(sp.csr_matrix(dense_X), dense_Y, metric)

    np.testing.assert_allclose(sparse_result, expected)
    np.testing.assert_allclose(mixed_result, expected)
    assert np.isfinite(sparse_result).all()


def test_empty_matrices_return_correct_shapes():
    X = np.empty((0, 3))
    Y = np.empty((2, 3))
    for function in (euclidean_distance, manhattan_distance, cosine_similarity):
        result = function(X, Y)
        assert result.shape == (0, 2)
        assert result.dtype == np.float64

    for method in AVAILABLE_NORMALIZERS:
        assert normalize(X, method).shape == (0, 3)


@pytest.mark.parametrize(
    "function",
    [euclidean_distance, manhattan_distance, cosine_similarity],
)
def test_pairwise_metrics_reject_non_2d_and_feature_mismatch(function):
    with pytest.raises(ValueError, match="2D"):
        function(np.array([1.0, 2.0]), np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="same number of features"):
        function(np.ones((2, 3)), np.ones((2, 4)))


def test_invalid_names_raise_clear_value_errors():
    with pytest.raises(ValueError, match="Available methods"):
        normalize(np.ones((2, 2)), "unknown")
    with pytest.raises(ValueError, match="Available metrics"):
        get_similarity(np.ones((2, 2)), metric="unknown")


def test_functions_do_not_mutate_inputs():
    X = np.array([[1.0, 0.0], [-2.0, 3.0]])
    Y = np.array([[4.0, -1.0]])
    X_before = X.copy()
    Y_before = Y.copy()

    for method in AVAILABLE_NORMALIZERS:
        normalize(X, method)
    for function in (euclidean_distance, manhattan_distance, cosine_similarity):
        function(X, Y)
    for metric in AVAILABLE_METRICS:
        get_similarity(X, Y, metric)

    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(Y, Y_before)


def test_floating_point_noise_does_not_create_negative_distance_or_nan():
    X = np.array([[1e8, 1e8 + 1.0], [1e-12, -1e-12]], dtype=np.float64)
    distances = euclidean_distance(X, X)

    assert np.isfinite(distances).all()
    assert (distances >= 0.0).all()
    np.testing.assert_allclose(np.diag(distances), 0.0, atol=1e-8)
