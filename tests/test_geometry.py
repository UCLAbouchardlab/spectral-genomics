"""Signed factorization, cluster boundaries, and invariant geometry checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from spectral_genomics.geometry import centered_gram, gram_alignment, spectral_embedding


def test_signed_factorization_reconstructs_indefinite_matrix():
    rng = np.random.default_rng(30719)
    orthogonal, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    eigenvalues = np.array([5.0, -5.0, 2.0, 2.0, -1.0, 0.2, 1e-14, 0.0])
    matrix = (orthogonal * eigenvalues) @ orthogonal.T
    full = spectral_embedding(matrix)
    assert full.eligible_rank == 6
    assert_allclose(full.signed_reconstruction(), matrix, atol=2e-13)
    assert_allclose(full.gram(), (orthogonal * abs(eigenvalues)) @ orthogonal.T, atol=2e-13)
    assert_allclose(
        full.squared_distances(),
        ((full.coordinates[:, None] - full.coordinates[None, :]) ** 2).sum(axis=-1),
        atol=2e-13,
    )
    reduced = spectral_embedding(matrix, rank=1)
    assert reduced.coordinates.shape[1] == 2
    assert reduced.clusters == ((0, 2),)
    assert_allclose(
        reduced.relative_residual,
        np.linalg.norm(matrix - reduced.signed_reconstruction()) / np.linalg.norm(matrix),
    )
    with pytest.raises(ValueError, match="cluster"):
        spectral_embedding(matrix, rank=1, cluster_policy="strict")


def test_support_is_explicit_and_never_imputes_missing_associations():
    matrix = np.array([[1, -1, np.nan], [-1, 1, np.nan], [np.nan, np.nan, np.nan]])
    result = spectral_embedding(matrix, support=np.array([True, True, False]))
    assert_allclose(result.indices, [0, 1])
    assert_allclose(result.signed_reconstruction(), matrix[:2, :2], atol=2e-14)
    with pytest.raises(ValueError):
        spectral_embedding(matrix)
    assert spectral_embedding(matrix, support=np.zeros(3, bool)).coordinates.shape == (0, 0)
    assert spectral_embedding(np.zeros((4, 4))).coordinates.shape == (4, 0)


def test_circle_gram_rotation_reflection_translation_and_scale_invariance():
    theta = 2 * np.pi * np.arange(12) / 12
    coordinates = np.column_stack((np.cos(theta), np.sin(theta)))
    matrix = np.cos(theta[:, None] - theta)
    result = spectral_embedding(matrix, rank=1)
    assert result.coordinates.shape[1] == 2
    assert_allclose(result.gram(), matrix, atol=2e-14)
    transformed = 7 * coordinates[:, ::-1] + [3, -2]
    assert_allclose(gram_alignment(coordinates, transformed), 1)
    assert_allclose(centered_gram(transformed), 49 * matrix, atol=2e-12)
    assert np.isnan(gram_alignment(np.ones((3, 2)), np.ones((3, 5))))


def test_cluster_straddling_numerical_cutoff_is_discarded_whole():
    result = spectral_embedding(
        np.diag([2.0, 0.1, 0.099999999, 0]), rtol=0.0499999998, cluster_rtol=1e-6
    )
    assert result.eligible_rank == 1
