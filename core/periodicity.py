"""Base-indicator periodicity and matched spatial sequence controls.

Defaults follow the manuscript: 252 base windows, arithmetic local centering,
symmetric Hann taper, target bins 84 and 24 (3 and 10.5 bp), and background
offsets -6,-5,-4,-3,3,4,5,6. This module computes block statistics; chromosome
selection, cross-assembly matching, and decision thresholds remain explicit
study-design choices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._validation import finite_array, positive_int
from .sequence import EncodedSequence, encode_sequence
from .spectral import Spectrum, estimate_spectrum
from .windows import window_batches

BACKGROUND_OFFSETS = (-6, -5, -4, -3, 3, 4, 5, 6)


@dataclass(frozen=True)
class PeriodicityResult:
    spectrum: Spectrum
    target_bins: np.ndarray
    periods_bp: np.ndarray
    target_power: np.ndarray
    background_power: np.ndarray
    log_contrast: np.ndarray


def periodicity_score(
    sequence: str | EncodedSequence,
    *,
    width: int = 252,
    target_bins=(84, 24),
    offsets=BACKGROUND_OFFSETS,
    batch_size: int = 64,
) -> PeriodicityResult:
    """Compute pooled-window log(target power / mean nearby-bin power).

    Windows never cross runs or interval boundaries. Undefined zero-power
    contrasts are NaN. Pass a k=1 EncodedSequence to retain include/exclude masks.
    For large external window stores, use estimate_spectrum directly with a
    repeatable batch source. No one-sided doubling is applied.
    """
    encoded = encode_sequence(sequence, 1) if isinstance(sequence, str) else sequence
    if not isinstance(encoded, EncodedSequence) or encoded.k != 1:
        raise ValueError("periodicity requires raw DNA or a k=1 EncodedSequence")
    width = positive_int(width, "width")
    targets = np.asarray(target_bins)
    off = np.asarray(offsets)
    if (
        targets.ndim != 1
        or off.ndim != 1
        or not targets.size
        or not off.size
        or targets.dtype.kind not in "iu"
        or off.dtype.kind not in "iu"
        or len(np.unique(targets)) != len(targets)
        or len(np.unique(off)) != len(off)
        or np.any(off == 0)
    ):
        raise ValueError("target bins and nonzero offsets must be unique integer vectors")
    targets = targets.astype(np.int64)
    nearby = targets[:, None] + off.astype(np.int64)[None, :]
    bins = np.unique(np.r_[targets, nearby.ravel()])
    if np.any(targets <= 0) or np.any(bins < 0) or np.any(bins > width // 2):
        raise ValueError("target and background bins must be on the nonnegative Fourier grid")

    def source():
        return window_batches(encoded, width=width, step=width, batch_size=batch_size)

    spectrum = estimate_spectrum(
        source, width=width, vocab=4, bins=bins, taper="hann", center="local", batch_size=batch_size
    )
    signal = spectrum.trace[np.searchsorted(bins, targets)]
    background = spectrum.trace[np.searchsorted(bins, nearby)].mean(axis=1)
    contrast = np.full(len(targets), np.nan)
    good = (signal > 0) & (background > 0)
    contrast[good] = np.log(signal[good]) - np.log(background[good])
    return PeriodicityResult(spectrum, targets, width / targets, signal, background, contrast)


def stationary_fit(counts, transitions) -> tuple[np.ndarray, np.ndarray]:
    """Unsmoothed transition MLE and unique stationary law on observed support.

    Reject absent rows or reducible observed support rather than inventing a
    stationary law. Unused base states have self loops, as in Louis's interface.
    This is the spatial Markov control, distinct from alignment-aware controls.
    """
    counts = finite_array(counts, "counts", ndim=1)
    transitions = finite_array(transitions, "transitions", ndim=2)
    if (
        counts.shape != (4,)
        or transitions.shape != (4, 4)
        or np.any(counts < 0)
        or np.any(transitions < 0)
    ):
        raise ValueError("counts and transitions must be nonnegative base counts and 4x4 pairs")
    active = np.flatnonzero(counts > 0)
    if not len(active):
        raise ValueError("empty base support")
    inactive = counts == 0
    if np.any(transitions[inactive]) or np.any(transitions[:, inactive]):
        raise ValueError("transitions include a base absent from counts")
    n = transitions[np.ix_(active, active)]
    if np.any(n.sum(axis=1) == 0):
        raise ValueError("undefined transition row on observed support")
    t = n / n.sum(axis=1, keepdims=True)
    reach = (t > 0) | np.eye(len(t), dtype=bool)
    for j in range(len(t)):
        reach |= reach[:, j, None] & reach[None, j, :]
    if not reach.all():
        raise ValueError("reducible fitted Markov support")
    a = np.vstack([t.T - np.eye(len(t)), np.ones(len(t))])
    p, _, rank, _ = np.linalg.lstsq(a, np.r_[np.zeros(len(t)), 1.0], rcond=None)
    if rank != len(t) or np.any(p <= 0) or not np.allclose(p @ t, p, rtol=1e-10, atol=1e-12):
        raise ValueError("stationary distribution not resolved")
    initial, matrix = np.zeros(4), np.eye(4)
    initial[active] = p / p.sum()
    matrix[active] = 0
    matrix[np.ix_(active, active)] = t
    return initial, matrix


def resample_spatial(
    encoded: EncodedSequence, *, mode: str, seed: int, origin: int = 0, shuffle_width: int = 1000
) -> EncodedSequence:
    """Draw IID, stationary Markov, or exact local-shuffle sequence controls.

    Modes are ``iid``, ``markov``, and ``local_shuffle``. Fit on all eligible
    bases/pairs of this block, preserving every observed run and window grid.
    Local shuffles preserve counts separately in each intersection of a run
    and a global coordinate bin of shuffle_width bases. Outside-run positions
    remain ineligible. NumPy RNG streams differ from the historical C RNG.
    """
    from .pairs import count_pairs

    if not isinstance(encoded, EncodedSequence) or encoded.k != 1:
        raise ValueError("spatial resampling requires a k=1 EncodedSequence")
    if mode not in ("iid", "markov", "local_shuffle"):
        raise ValueError("unknown spatial control")
    if (
        isinstance(origin, (bool, np.bool_))
        or not isinstance(origin, (int, np.integer))
        or origin < 0
    ):
        raise ValueError("origin must be a nonnegative integer")
    shuffle_width = positive_int(shuffle_width, "shuffle_width")
    if not encoded.valid_starts:
        raise ValueError("no eligible bases")
    bases = encoded.codes.copy()
    rng = np.random.default_rng(seed)
    p = encoded.counts / float(encoded.valid_starts)
    transition = None
    if mode == "markov":
        pairs = count_pairs(encoded, lags=(1,)).lag(1).counts
        p, transition = stationary_fit(encoded.counts, pairs)
    for a, b in encoded.runs:
        if mode == "local_shuffle":
            while a < b:
                end = min(b, a + shuffle_width - (int(origin) + a) % shuffle_width)
                rng.shuffle(bases[a:end])
                a = end
        elif mode == "iid":
            bases[a:b] = rng.choice(4, size=b - a, p=p)
        else:
            bases[a] = rng.choice(4, p=p)
            for j in range(a + 1, b):
                bases[j] = rng.choice(4, p=transition[bases[j - 1]])
    letters = np.full(encoded.length, ord("N"), dtype=np.uint8)
    valid = bases < 4
    letters[valid] = np.frombuffer(b"ACGT", dtype=np.uint8)[bases[valid]]
    return encode_sequence(letters.tobytes().decode("ascii"), 1, include=encoded.runs)
