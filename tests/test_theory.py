"""Finite-ensemble references independent of analytical lag formulas."""

import itertools

import numpy as np
import pytest
from numpy.testing import assert_allclose
from spectral_genomics.theory import (
    effective_lag_weights,
    expected_window_spectrum,
    motif_covariances,
    periodic_base_covariances,
    refresh_transition,
)


def _enumerated_spectrum(k, p, transition, width, starts, q, taper, center):
    length = max(starts) + width + k - 1
    sequences = np.array(list(itertools.product(range(4), repeat=length)))
    probability = p[sequences[:, 0]] * np.prod(
        transition[sequences[:, :-1], sequences[:, 1:]], axis=1
    )
    codes = np.stack(
        [sequences[:, i : i + k] @ 4 ** np.arange(k - 1, -1, -1) for i in range(length - k + 1)],
        axis=1,
    )
    indicators = np.eye(4**k)[codes[:, np.array(starts)[:, None] + np.arange(width)]]
    if center == "global":
        mean = indicators.mean(axis=(1, 2), keepdims=True)
    elif center == "local":
        mean = indicators.mean(axis=2, keepdims=True)
    else:
        mean, _ = motif_covariances(k, p, transition, 0)
    weights = taper * np.exp(1j * q * np.arange(width))
    z = np.einsum("t,ebtv->ebv", weights, indicators - mean)
    return np.einsum("e,ebi,ebj->ij", probability, z, z.conj()) / (len(starts) * (taper @ taper))


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("center", ["known", "local", "global"])
def test_expected_spectrum_matches_exhaustive_markov_ensemble(k, center):
    p = np.full(4, 0.25)
    # This nonreversible chain tests the sign of imaginary cross spectra.
    transition = np.array(
        [[0.4, 0.4, 0.1, 0.1], [0.1, 0.4, 0.4, 0.1], [0.1, 0.1, 0.4, 0.4], [0.4, 0.1, 0.1, 0.4]]
    )
    width, starts, q = 3, [0, 1], 0.77
    taper = np.array([0.2, 1.0, 0.6])
    _, covariance = motif_covariances(k, p, transition, max(starts) + width - 1)
    result = expected_window_spectrum(covariance, width, starts, q, taper, center)
    expected = _enumerated_spectrum(k, p, transition, width, starts, q, taper, center)
    assert_allclose(result, expected, atol=2e-14)
    assert_allclose(result, result.conj().T, atol=2e-14)


def test_refresh_transition_stationarity_and_periodic_zero_amplitude():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    transition = refresh_transition(p)
    assert_allclose(p @ transition, p)
    covariance = periodic_base_covariances(p, 0, 2 * np.pi / 3, 5)
    assert_allclose(covariance[0], np.diag(p) - np.outer(p, p))
    assert_allclose(covariance[1:], 0)


def test_theory_bounds_and_validation():
    with pytest.raises(ValueError):
        motif_covariances(2, [0.25] * 4, np.ones((4, 4)), 3)
    with pytest.raises(ValueError):
        periodic_base_covariances([0.25] * 4, 0.3, 1, 3)
    with pytest.raises(MemoryError):
        motif_covariances(3, [0.25] * 4, np.ones((4, 4)) * 0.25, 3, max_work_bytes=1)
    with pytest.raises(MemoryError):
        effective_lag_weights(3, [0, 100000000], 1, center="global", max_work_bytes=1000)
    with pytest.raises(ValueError):
        expected_window_spectrum(np.eye(4)[None], 3, [0], 1)
