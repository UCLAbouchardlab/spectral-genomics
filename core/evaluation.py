"""Explicit evaluation units, Monte Carlo tails, and multiple-test adjustment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._validation import finite_array, positive_int


def binary_log_loss(fraction, probabilities, *, clip: float = 1e-15) -> np.ndarray:
    """Per-unit Bernoulli loss in nats, allowing positive fractions at loci.

    Average these values to weight loci equally. Weighting by molecule depth is
    a different estimand and must be chosen explicitly by the caller.
    """
    y = finite_array(fraction, "fraction")
    p = finite_array(probabilities, "probabilities")
    if y.shape != p.shape or np.any((y < 0) | (y > 1)) or np.any((p < 0) | (p > 1)):
        raise ValueError("fraction and probabilities must have equal shapes with values in [0, 1]")
    if not np.isfinite(clip) or not 0 < clip < 0.5 or 1 - clip == 1:
        raise ValueError("clip must be between zero and one half and representable near one")
    p = np.clip(p, clip, 1 - clip)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def tail_probability(observed: float, simulated) -> float:
    """One-sided Monte Carlo tail (1 + count(sim >= obs)) / (draws + 1).

    Undefined inputs return NaN so missing hypotheses can retain their slot in
    a prespecified family. Ties count toward the upper tail.
    """
    x = np.asarray(simulated, dtype=float)
    if x.ndim != 1:
        raise ValueError("simulated must be a vector")
    if not np.isfinite(observed) or not x.size or not np.isfinite(x).all():
        return float("nan")
    return (1 + int(np.count_nonzero(x >= observed))) / (len(x) + 1)


def holm_adjust(probabilities) -> np.ndarray:
    """Holm adjustment retaining undefined slots in the full family size.

    NaN denotes an undefined hypothesis, treated as 1 during adjustment and
    restored to NaN afterward. Infinite and out-of-range inputs are rejected.
    """
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or not p.size or np.isinf(p).any() or np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be a nonempty vector in [0, 1] or NaN")
    defined = np.isfinite(p)
    x = np.where(defined, p, 1)
    order = np.argsort(x, kind="stable")
    q = np.empty_like(x)
    q[order] = np.minimum(1, np.maximum.accumulate(x[order] * np.arange(len(x), 0, -1)))
    q[~defined] = np.nan
    return q


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    interval: tuple[float, float]
    replicates: np.ndarray
    groups: int


def bootstrap_mean(
    values,
    groups,
    *,
    draws: int = 2000,
    confidence: float = 0.95,
    seed: int | None = 0,
    batch_size: int = 64,
) -> BootstrapResult:
    """Bootstrap groups and retain the observation-weighted mean in each draw.

    ``values`` can be paired baseline-minus-augmented log losses. Sampling each
    group uniformly and including all its observations follows Stage 7's copy
    grouping bootstrap. Choose spatial blocks instead when that is the unit of
    replication. This is a descriptive interval, not a test of biological cause.
    Working memory is O(batch_size * number_of_groups), independent of draws.
    """
    x = finite_array(values, "values", ndim=1)
    g = np.asarray(groups)
    if g.shape != x.shape:
        raise ValueError("groups must have one label per value")
    if g.dtype.kind in "fc" and not np.isfinite(g).all():
        raise ValueError("group labels must be finite")
    draws, batch_size = positive_int(draws, "draws"), positive_int(batch_size, "batch_size")
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must lie between zero and one")
    _, labels = np.unique(g, return_inverse=True)
    sizes, sums = np.bincount(labels), np.bincount(labels, weights=x)
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for start in range(0, draws, batch_size):
        n = min(batch_size, draws - start)
        indices = rng.integers(0, len(sizes), size=(n, len(sizes)))
        out[start : start + n] = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    interval = tuple(
        float(a) for a in np.quantile(out, [(1 - confidence) / 2, (1 + confidence) / 2])
    )
    return BootstrapResult(float(x.mean()), interval, out, len(sizes))
