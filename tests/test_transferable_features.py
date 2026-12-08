"""Recurring directions are selected on development maps and frozen."""

import numpy as np
import pytest
from scipy.linalg import orth
from spectral_genomics.features import FrozenMotifFeatures


def centered_basis(n=10):
    raw = np.random.default_rng(21).normal(size=(n, n - 1))
    return orth(raw - raw.mean(axis=0))


def association(basis):
    return (basis * np.array([8, 7, 6, 5])) @ basis.T


def test_three_common_modes_selected_from_two_four_direction_maps():
    basis = centered_basis()
    left = association(basis[:, :4])
    right = association(basis[:, [0, 1, 2, 4]])
    features = FrozenMotifFeatures.from_comparison(left, right)
    assert features.factors.shape == (10, 3)
    expected = basis[:, :3] @ basis[:, :3].T
    np.testing.assert_allclose(features.factors @ features.factors.T, expected, atol=1e-12)
    np.testing.assert_allclose(features.factors.T @ features.factors, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(features.factors.mean(axis=0), 0, atol=1e-12)
    largest = np.argmax(np.abs(features.factors), axis=0)
    assert np.all(features.factors[largest, np.arange(3)] > 0)
    assert not features.factors.flags.writeable


def test_projection_uses_frozen_development_factors_and_joint_support():
    basis = centered_basis(9)
    left, right = np.full((10, 10), np.nan), np.full((10, 10), np.nan)
    mask = np.array([True] * 9 + [False])
    left[np.ix_(mask, mask)] = association(basis[:, :4])
    right[np.ix_(mask, mask)] = association(basis[:, [0, 1, 2, 4]])
    features = FrozenMotifFeatures.from_comparison(left, right, support=mask)
    np.testing.assert_array_equal(features.support, mask)
    np.testing.assert_array_equal(features.factors[~mask], 0)
    frozen = features.factors.copy()
    histograms = np.zeros((2, 10))
    histograms[0, :9] = 1 / 9
    histograms[1, 2] = 1
    prediction_features = features.transform(histograms)
    np.testing.assert_allclose(prediction_features, histograms @ frozen)
    np.testing.assert_allclose(prediction_features[0], 0, atol=1e-12)
    np.testing.assert_array_equal(features.factors, frozen)
    with pytest.raises(ValueError, match="outside the fitted support"):
        features.transform(np.eye(10)[-1])


def test_no_common_modes_or_invalid_design_is_rejected():
    basis = centered_basis()
    left = association(basis[:, :4])
    right = association(basis[:, 4:8])
    with pytest.raises(ValueError, match="no recurring"):
        FrozenMotifFeatures.from_comparison(left, right)
    for angle in (-1, 91, np.nan, True):
        with pytest.raises(ValueError, match="finite angle"):
            FrozenMotifFeatures.from_comparison(left, left, max_angle_degrees=angle)
    with pytest.raises(ValueError, match="matching vocabularies"):
        FrozenMotifFeatures.from_comparison(left, np.eye(9))
