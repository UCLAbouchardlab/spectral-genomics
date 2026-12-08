"""Analytical sequence controls and finite-window spectral expectations.

These small-vocabulary references account for overlapping motifs and fitted
mean subtraction. They are useful for validating a sequence-analysis workflow;
they do not fit the position-dependent Alu models used by the manuscript.
Definitions are adapted from Louis's independent synthetic references.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy import fft

from .spectral import DEFAULT_BYTES, _int, lag_transform, taper_vector

__all__ = [
    "effective_lag_weights",
    "expected_window_spectrum",
    "motif_covariances",
    "periodic_base_covariances",
    "refresh_transition",
]


def _probabilities(values):
    if np.iscomplexobj(values):
        raise ValueError("probabilities must be real")
    p = np.asarray(values, dtype=float)
    if (
        p.shape != (4,)
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.isclose(p.sum(), 1.0, rtol=0, atol=1e-12)
    ):
        raise ValueError("expected four finite normalized base probabilities")
    return p


def _nonnegative_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def refresh_transition(probabilities, rho=0.65):
    """Transition matrix that retains a base with probability ``rho``.

    Otherwise the next base is drawn from ``probabilities``. The resulting
    first-order chain has that distribution as its stationary distribution.
    """
    p = _probabilities(probabilities)
    rho = float(rho)
    if not np.isfinite(rho) or not 0 <= rho <= 1:
        raise ValueError("rho must be a finite probability")
    return rho * np.eye(4) + (1 - rho) * np.tile(p, (4, 1))


def motif_covariances(k, probabilities, transition, maxlag, *, max_work_bytes=DEFAULT_BYTES):
    """Return motif frequencies and exact directed covariances C(0)..C(maxlag).

    Motifs use A/C/G/T radix-four order and ``k`` is restricted to 1..3.
    The first-order base chain must be stationary. Covariances include the
    mechanical dependence from overlapping motifs; C(-r) = C(r).T.
    ``max_work_bytes`` bounds the returned dense covariance array.
    """
    k = _int(k, "k")
    if k > 3:
        raise ValueError("analytical Markov references require k <= 3")
    maxlag = _nonnegative_int(maxlag, "maxlag")
    p = _probabilities(probabilities)
    if np.iscomplexobj(transition):
        raise ValueError("transition probabilities must be real")
    matrix = np.asarray(transition, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or np.any(matrix < 0)
        or not np.allclose(matrix.sum(axis=1), 1, rtol=0, atol=1e-12)
        or not np.allclose(p @ matrix, p, rtol=0, atol=1e-12)
    ):
        raise ValueError("a stationary normalized Markov model is required")
    vocab = 4**k
    cap = _int(max_work_bytes, "max_work_bytes")
    if (maxlag + 1) * vocab * vocab * 8 > cap:
        raise MemoryError("analytical covariance array exceeds memory limit")
    digits = np.array(list(itertools.product(range(4), repeat=k)))
    internal = np.prod(matrix[digits[:, :-1], digits[:, 1:]], axis=1)
    frequency = p[digits[:, 0]] * internal
    independence = np.outer(frequency, frequency)
    covariance = np.empty((maxlag + 1, vocab, vocab))
    covariance[0] = np.diag(frequency) - independence
    for lag in range(1, min(k, maxlag + 1)):
        compatible = np.all(digits[:, None, lag:] == digits[None, :, : k - lag], axis=2)
        extra = np.prod(matrix[digits[:, k - lag - 1 : -1], digits[:, k - lag :]], axis=1)
        covariance[lag] = compatible * frequency[:, None] * extra[None, :] - independence
    power = matrix.copy()
    for lag in range(k, maxlag + 1):
        covariance[lag] = (
            frequency[:, None] * power[digits[:, -1, None], digits[None, :, 0]] * internal[None, :]
            - independence
        )
        power = power @ matrix
    return frequency, covariance


def effective_lag_weights(
    width, starts, q, taper="rectangular", center="known", *, max_work_bytes=DEFAULT_BYTES
):
    """Return exact lag weights for the window-and-centering operator.

    ``starts`` are nonnegative motif-start coordinates from a single record.
    Duplicated/overlapping windows are allowed. ``known`` uses the population
    mean, ``local`` estimates a mean in each window, and ``global`` estimates
    a mean over selected windows with multiplicity. Only the global case
    depends on the spacing between windows. It allocates arrays proportional
    to the spanned record length and obeys an approximate working-memory cap.
    """
    width = _int(width, "width")
    cap = _int(max_work_bytes, "max_work_bytes")
    raw = np.asarray(starts)
    if (
        raw.ndim != 1
        or not len(raw)
        or raw.dtype.kind not in "iu"
        or np.any(raw < 0)
        or np.any(raw > np.iinfo(np.int64).max)
        or np.ndim(q) != 0
        or np.iscomplexobj(q)
        or not np.isfinite(q)
    ):
        raise ValueError("invalid window starts or real angular frequency")
    starts = raw.astype(np.int64, copy=True)
    starts -= starts.min()
    h = taper_vector(width, taper)
    if width * 64 > cap:
        raise MemoryError("window coefficient array exceeds memory limit")
    weights = h * np.exp(1j * float(q) * np.arange(width))
    coefficient_sum = weights.sum()
    energy = h @ h
    if center in ("known", "local"):
        if center == "local":
            weights = weights - coefficient_sum / width
        return (
            np.array([np.vdot(weights[lag:], weights[: width - lag]) for lag in range(width)])
            / energy
        )
    if center != "global":
        raise ValueError("center must be known, local or global")
    length = int(starts.max()) + width
    nfft = fft.next_fast_len(2 * length - 1)
    if nfft * 160 > cap:
        raise MemoryError("spanned-record coefficient arrays exceed memory limit")
    impulse = np.bincount(starts, minlength=length).astype(float)
    transformed_weights = fft.fft(weights, nfft)
    transformed_impulse = fft.fft(impulse, nfft)
    mean = transformed_impulse * fft.fft(np.ones(width), nfft) / (len(starts) * width)
    average_window = transformed_weights * transformed_impulse / len(starts)
    power = (
        np.abs(transformed_weights) ** 2
        - 2 * np.real(average_window * np.conj(coefficient_sum * mean))
        + np.abs(coefficient_sum * mean) ** 2
    )
    return fft.ifft(power)[:length].conj() / energy


def expected_window_spectrum(
    covariances,
    width,
    starts,
    q,
    taper="rectangular",
    center="known",
    *,
    max_work_bytes=DEFAULT_BYTES,
):
    """Expected Hermitian cross spectrum from all required directed covariances.

    The return value follows :func:`spectral_genomics.spectral.estimate_spectrum`
    with the positive-exponent DFT, including finite-window centering effects.
    The covariance sequence must cover the whole coefficient support.
    """
    if np.iscomplexobj(covariances):
        raise ValueError("covariances must be real")
    covariance = np.asarray(covariances, dtype=float)
    if covariance.ndim != 3:
        raise ValueError("covariances must be a three-dimensional lag array")
    # Validate lag-array dimensions and symmetry of C(0) through the shared
    # diagnostic transform without making an additional dense array.
    lag_transform(covariance[:1], 0.0)
    if not np.isfinite(covariance).all():
        raise ValueError("covariances must be finite")
    weights = effective_lag_weights(width, starts, q, taper, center, max_work_bytes=max_work_bytes)
    if len(covariance) < len(weights):
        raise ValueError("reference requires all lags through coefficient support")
    spectrum = weights[0].real * covariance[0].astype(complex)
    term = np.einsum("r,rij->ij", weights[1:], covariance[1 : len(weights)], optimize=True)
    return spectrum + term + term.conj().T


def periodic_base_covariances(
    probabilities, amplitude, omega, maxlag, *, max_work_bytes=DEFAULT_BYTES
):
    """Phase-averaged base covariances for a sinusoidal conditional IID process.

    Given a uniformly distributed phase, probabilities at position t are
    p + amplitude * (u*cos(omega*t+phase) + v*sin(omega*t+phase)), with
    u=(1,-1,0,0) and v=(0,0,1,-1). No periodic pattern is inferred from data.
    """
    p = _probabilities(probabilities)
    maxlag = _nonnegative_int(maxlag, "maxlag")
    amplitude = float(amplitude)
    omega = float(omega)
    if not np.isfinite(amplitude) or not 0 <= amplitude <= p.min() or not np.isfinite(omega):
        raise ValueError("invalid periodic probability model")
    if (maxlag + 1) * 4 * 4 * 8 > _int(max_work_bytes, "max_work_bytes"):
        raise MemoryError("periodic covariance array exceeds memory limit")
    u = np.array([1.0, -1.0, 0.0, 0.0])
    v = np.array([0.0, 0.0, 1.0, -1.0])
    angles = np.arange(maxlag + 1) * omega
    covariance = (
        0.5
        * amplitude**2
        * (
            np.cos(angles)[:, None, None] * (np.outer(u, u) + np.outer(v, v))
            + np.sin(angles)[:, None, None] * (np.outer(u, v) - np.outer(v, u))
        )
    )
    covariance[0] = np.diag(p) - np.outer(p, p)
    return covariance
