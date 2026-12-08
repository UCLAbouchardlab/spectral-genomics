"""Independent finite-DFT and spectral support checks."""

import itertools

import numpy as np
import pytest
from numpy.testing import assert_allclose
from spectral_genomics.spectral import (
    angular_frequencies,
    array_source,
    estimate_spectrum,
    iid_lag_covariances,
    iid_spectrum,
    lag_transform,
    spectral_modes,
    zero_lag_reference,
)


def _dense_transform(windows, vocab, taper, center):
    indicators = np.eye(vocab)[windows]
    mean = (
        indicators.mean(axis=1, keepdims=True)
        if center == "local"
        else indicators.mean(axis=(0, 1))
    )
    centered = (indicators - mean) * taper[None, :, None]
    width = windows.shape[1]
    transform = np.exp(2j * np.pi * np.arange(width)[:, None] * np.arange(width) / width)
    z = np.einsum("jt,btv->bjv", transform, centered)
    spectrum = np.einsum("bji,bjk->jik", z, z.conj()) / (len(windows) * (taper @ taper))
    reference = np.einsum("bti,btk->ik", centered, centered) / (len(windows) * (taper @ taper))
    return spectrum, reference


@pytest.mark.parametrize("width", [1, 3, 4, 8, 17])
@pytest.mark.parametrize("center", ["global", "local"])
@pytest.mark.parametrize("method", ["direct", "fft"])
def test_spatial_spectrum_matches_dense_dft_and_parseval(width, center, method):
    rng = np.random.default_rng(30719)
    windows = rng.integers(4, size=(7, width))
    taper = rng.uniform(0.1, 1, size=width)
    expected, reference = _dense_transform(windows, 4, taper, center)
    source = array_source(windows, batch_size=3)
    result = estimate_spectrum(
        source,
        width=width,
        vocab=4,
        bins=range(width),
        center=center,
        taper=taper,
        method=method,
        matrices=True,
        batch_size=2,
    )
    assert_allclose(result.matrices, expected, atol=2e-12)
    assert_allclose(result.trace, np.trace(expected, axis1=1, axis2=2).real, atol=2e-12)
    assert_allclose(result.matrices.mean(axis=0), reference, atol=2e-12)
    assert_allclose(
        zero_lag_reference(source, width=width, vocab=4, center=center, taper=taper),
        reference,
        atol=2e-12,
    )
    assert_allclose(result.matrices @ np.ones(4), 0, atol=2e-12)
    assert np.linalg.eigvalsh(result.matrices).min() >= -2e-12


def test_positive_exponent_and_frequency_units():
    result = estimate_spectrum(
        array_source([[0, 1, 2, 3]]), width=4, vocab=4, bins=[1, 3, 2], matrices=True
    )
    assert_allclose(result.q, [np.pi / 2, -np.pi / 2, np.pi])
    assert_allclose(result.matrices[0, 0, 1], -0.25j)
    assert_allclose(result.matrices[1, 0, 1], 0.25j)
    assert_allclose(angular_frequencies(5, range(5)), 2 * np.pi * np.array([0, 1, 2, -2, -1]) / 5)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_iid_overlap_covariances_by_enumeration(k):
    p = np.array([0.1, 0.2, 0.3, 0.4])
    expected = iid_lag_covariances(k, p)
    vocab = 4**k
    for lag in range(k + 1):
        words = np.array(list(itertools.product(range(4), repeat=k + lag)))
        probability = np.prod(p[words], axis=1)
        left = words[:, :k] @ 4 ** np.arange(k - 1, -1, -1)
        right = words[:, lag : lag + k] @ 4 ** np.arange(k - 1, -1, -1)
        joint = np.zeros((vocab, vocab))
        np.add.at(joint, (left, right), probability)
        covariance = joint - np.outer(joint.sum(axis=1), joint.sum(axis=0))
        assert_allclose(expected[lag] if lag < k else np.zeros_like(joint), covariance, atol=2e-14)
    for q in [-np.pi, 0, 0.77, np.pi]:
        assert np.linalg.eigvalsh(iid_spectrum(k, p, q)).min() >= -2e-12


def test_spectral_modes_whiten_only_supported_reference():
    z = np.array([1, 1j, -1, -1j]) / 2
    spectrum = np.outer(z, z.conj())
    reference = (np.eye(4) - np.ones((4, 4)) / 4) / 4
    real = spectral_modes(spectrum, reference, kind="real")
    complex_ = spectral_modes(spectrum, reference)
    assert_allclose(real.eigenvalues, [2, 2])
    assert_allclose(complex_.eigenvalues, [4])
    for result, numerator in [(real, spectrum.real), (complex_, spectrum)]:
        scores = result.scores
        assert_allclose(scores.conj().T @ reference @ scores, np.eye(result.mode_rank), atol=2e-13)
        assert_allclose(numerator @ scores, (reference @ scores) * result.eigenvalues, atol=2e-13)
    outside = spectral_modes(np.ones((4, 4)), reference)
    assert outside.mode_rank == 0
    assert outside.largest == 0
    assert_allclose(outside.unsupported_fraction, 1)
    assert spectral_modes(np.zeros((4, 4)), np.zeros((4, 4))).largest is None


def test_lag_transform_is_diagnostic_and_can_be_indefinite():
    covariance = np.array([[0.25, -0.25], [-0.25, 0.25]])
    assert np.linalg.eigvalsh(lag_transform([covariance, covariance], np.pi)).min() < -0.1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bins": [0, 0]},
        {"bins": [4]},
        {"bins": [1.5]},
        {"taper": [0, 0, 0, 0]},
        {"taper": [1j, 1, 1, 1]},
        {"center": "local", "mean": [0.25] * 4},
        {"mean": [1, 1, 1, 1]},
        {"method": "bad"},
    ],
)
def test_spectrum_rejects_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        estimate_spectrum(array_source([[0, 1, 2, 3]]), width=4, vocab=4, **kwargs)


def test_spectrum_memory_limits_and_changing_source_length():
    source = array_source([[0, 1, 2, 3]])
    with pytest.raises(MemoryError):
        estimate_spectrum(source, width=4, vocab=4, matrices=True, max_matrix_bytes=1)
    with pytest.raises(MemoryError):
        estimate_spectrum(source, width=4, vocab=4, max_work_bytes=1)
    batches = iter([np.zeros((1, 4), int), np.zeros((2, 4), int)])
    with pytest.raises(ValueError, match="changed length"):
        estimate_spectrum(lambda: [next(batches)], width=4, vocab=4)
