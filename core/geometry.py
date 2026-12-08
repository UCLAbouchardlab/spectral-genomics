"""Signed spectral factorization and invariant comparisons in motif space.

Eigenvectors describe associations among motif identities. Their coordinates
are statistical representations and do not represent physical DNA locations.
Definitions follow Louis's manuscript implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from .spectral import _hermitian, _tols

__all__ = ["Embedding", "centered_gram", "gram_alignment", "spectral_embedding"]


@dataclass(frozen=True)
class Embedding:
    """Signed factorization restricted to the explicitly supported motif rows.

    Coordinates scale eigenvectors by the square root of absolute eigenvalues.
    ``indices`` maps coordinate rows back to the input association matrix.
    """

    indices: np.ndarray
    eigenvalues: np.ndarray  # retained, signed; order by decreasing magnitude
    eigenvectors: np.ndarray
    coordinates: np.ndarray  # Euclidean representation W
    spectrum: np.ndarray  # all eigenvalues on supported principal submatrix
    clusters: tuple  # half-open ranges in retained order, |lambda| clusters
    cutoff: float
    eligible_rank: int
    requested_rank: int | None
    relative_residual: float

    def gram(self, *, centered=False):
        w = self.coordinates
        if centered:
            w = w - w.mean(axis=0, keepdims=True) if len(w) else w
        return w @ w.T

    def signed_reconstruction(self):
        return (self.coordinates * np.sign(self.eigenvalues)) @ self.coordinates.T

    def squared_distances(self, *, centered=False):
        g = self.gram(centered=centered)
        d = g.diagonal()
        out = d[:, None] + d[None, :] - 2 * g
        # Only remove roundoff negatives of a theoretically nonnegative metric.
        np.maximum(out, 0, out=out)
        np.fill_diagonal(out, 0)
        return out


def _clusters(mag, rtol, atol):
    start = 0
    out = []
    for i in range(1, len(mag)):
        if mag[i - 1] - mag[i] > max(atol, rtol * max(mag[i - 1], mag[i])):
            out.append((start, i))
            start = i
    if len(mag):
        out.append((start, len(mag)))
    return tuple(out)


def spectral_embedding(
    M,
    *,
    support=None,
    rank=None,
    rtol=1e-10,
    atol=0.0,
    cluster_rtol=1e-8,
    cluster_atol=0.0,
    cluster_policy="expand",
):
    """Principal submatrix on explicit motif support; no NaN imputation.

    Retain signed eigenvalues above magnitude cutoff, ordered by |lambda|.
    Absolute-magnitude clusters use adjacent gaps. A cluster straddling the
    numerical cutoff is discarded as a whole. Requested rank expands to the
    end of a cluster by default or raises with cluster_policy='strict'.
    Opposite signs can share a magnitude cluster; their signed eigenspaces
    are distinct. No orientation of individual degenerate eigenvectors is fixed.
    """
    rtol, atol = _tols(rtol, atol)
    cluster_rtol, cluster_atol = _tols(cluster_rtol, cluster_atol)
    if cluster_policy not in ("expand", "strict"):
        raise ValueError("invalid cluster policy")
    a = np.asarray(M)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not len(a):
        raise ValueError("expected square association matrix")
    if support is None:
        idx = np.arange(len(a))
    else:
        s = np.asarray(support)
        if s.shape != (len(a),) or s.dtype.kind != "b":
            raise ValueError("support must be a boolean motif vector")
        idx = np.flatnonzero(s)
    if rank is not None and (
        isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)) or rank < 0
    ):
        raise ValueError("rank must be a nonnegative integer or None")
    if not len(idx):
        return Embedding(
            idx, np.empty(0), np.empty((0, 0)), np.empty((0, 0)), np.empty(0), (), 0.0, 0, rank, 0.0
        )
    x = _hermitian(a[np.ix_(idx, idx)], real=True, rtol=rtol, atol=atol)
    v, U = linalg.eigh(x, check_finite=False)
    order = np.argsort(-np.abs(v), kind="stable")
    v = v[order]
    U = U[:, order]
    mag = np.abs(v)
    cutoff = max(atol, rtol * float(mag[0]))
    groups = _clusters(mag, cluster_rtol, cluster_atol)
    eligible = 0
    for lo, hi in groups:
        if mag[hi - 1] <= cutoff:
            break
        eligible = hi
    d = eligible if rank is None else min(int(rank), eligible)
    for lo, hi in groups:
        if lo < d < hi:
            if cluster_policy == "strict":
                raise ValueError("requested rank splits a spectral magnitude cluster")
            d = hi
            break
    retained = v[:d]
    u = U[:, :d]
    w = u * np.sqrt(np.abs(retained))
    # Frobenius residual from spectrum, with stable scaling.
    den = linalg.norm(v)
    residual = float(linalg.norm(v[d:]) / den) if den else 0.0
    return Embedding(
        idx,
        retained,
        u,
        w,
        v,
        tuple((lo, hi) for lo, hi in groups if hi <= d),
        cutoff,
        eligible,
        rank,
        residual,
    )


def centered_gram(coordinates):
    """Return the Gram matrix after centering finite real coordinate columns.

    A shared rotation or reflection of the columns leaves this matrix unchanged.
    Empty row sets return an empty matrix; zero-dimensional coordinates give
    an all-zero matrix.
    """
    raw = np.asarray(coordinates)
    if raw.ndim != 2 or np.iscomplexobj(raw):
        raise ValueError("coordinates must be a two-dimensional real array")
    w = np.asarray(raw, dtype=float)
    if not np.isfinite(w).all():
        raise ValueError("coordinates must be finite")
    if not len(w):
        return np.empty((0, 0), dtype=float)
    w = w - w.mean(axis=0, keepdims=True)
    return w @ w.T


def gram_alignment(left, right):
    """Frobenius cosine between the centered Grams of two coordinate arrays.

    The arrays must identify the same motifs in the same row order, but may
    contain different numbers of columns. Return NaN if either centered Gram
    has zero norm; this is an agreement measure, not a prediction accuracy.
    """
    g = centered_gram(left)
    h = centered_gram(right)
    if g.shape != h.shape:
        raise ValueError("coordinate arrays must contain the same number of rows")
    g_norm = linalg.norm(g, "fro")
    h_norm = linalg.norm(h, "fro")
    if not g_norm or not h_norm:
        return float("nan")
    value = np.sum((g / g_norm) * (h / h_norm))
    return float(np.clip(value, -1.0, 1.0))
