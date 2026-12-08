"""Residual motif associations after pooling simulated *counts*.

The association transform is nonlinear: averaging transformed simulated matrices
does not give the association of their pooled counts. This module follows the
Stage 6B/6C count-pooling convention, then subtracts before eigendecomposition.
Unsupported motif entries remain NaN and are excluded using explicit support.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .pairs import Estimate, block_from_counts, estimate


@dataclass(frozen=True)
class ResidualAssociation:
    observed: Estimate
    reference: Estimate
    association: np.ndarray
    support: np.ndarray
    draws: int


@dataclass(frozen=True)
class ResidualComparison:
    """Rotation-invariant map agreement on a common motif support."""

    cosine: float
    support: np.ndarray
    ranks: tuple[int, int]
    principal_angles_degrees: np.ndarray


def _references(observed, reference_draws):
    obs = block_from_counts(observed)
    refs = np.asarray(reference_draws)
    if refs.ndim != 3 or refs.shape[1:] != obs.counts.shape or not len(refs):
        raise ValueError("reference_draws must have shape (draws, vocabulary, vocabulary)")
    total = np.zeros(obs.counts.shape, dtype=np.uint64)
    mass = 0
    for counts in refs:
        block = block_from_counts(counts)
        mass += block.total
        if mass > np.iinfo(np.uint64).max:
            raise OverflowError("pooled reference count exceeds uint64")
        total += block.counts.astype(np.uint64)
    return obs, refs, total


def residual_association(observed, reference_draws) -> ResidualAssociation:
    """Subtract the pooled-null symmetric association from observed association.

    Counts are directed positive-lag counts. Symmetrization precedes computation
    of the marginal independence reference. Empty populations are rejected;
    motifs absent from either population are marked unsupported.
    """
    obs, refs, total = _references(observed, reference_draws)
    ref = block_from_counts(total)
    if not obs.total or not ref.total:
        raise ValueError("observed and pooled reference populations must have eligible pairs")
    a, b = estimate(obs, symmetric=True), estimate(ref, symmetric=True)
    support = np.diag(a.support) & np.diag(b.support)
    return ResidualAssociation(a, b, a.association - b.association, support, len(refs))


def pseudo_residuals(reference_draws):
    """Yield one simulated draw minus the pooled other draws (leave one out).

    No observed data enter these residuals. At least two draws are required.
    """
    refs = np.asarray(reference_draws)
    if refs.ndim != 3 or len(refs) < 2:
        raise ValueError("at least two reference draws are required")
    _, refs, total = _references(refs[0], refs)
    for counts in refs:
        result = residual_association(counts, (total - counts.astype(np.uint64))[None, ...])
        yield replace(result, draws=len(refs) - 1)


def compare_residuals(
    left: ResidualAssociation, right: ResidualAssociation, *, rank=4
) -> ResidualComparison:
    """Compare centered Gram matrices and subspaces on shared support.

    Rank expands across tied absolute eigenvalues. Undefined agreement (a zero
    centered map) returns NaN; it must not be interpreted as a failed or passed
    biological hypothesis. Chromosome/block selection belongs to the caller.
    """
    from scipy.linalg import orth, subspace_angles

    from .geometry import spectral_embedding

    if left.association.shape != right.association.shape:
        raise ValueError("residual vocabularies differ")
    support = left.support & right.support
    a, b = (spectral_embedding(x.association, support=support, rank=rank) for x in (left, right))
    x, y = a.coordinates, b.coordinates
    x, y = x - x.mean(axis=0) if len(x) else x, y - y.mean(axis=0) if len(y) else y
    ga, gb = x @ x.T, y @ y.T
    na, nb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
    cosine = float(np.sum((ga / na) * (gb / nb))) if na and nb else float("nan")
    u, v = orth(x), orth(y)
    angles = (
        np.sort(np.degrees(subspace_angles(u, v))) if u.shape[1] and v.shape[1] else np.empty(0)
    )
    return ResidualComparison(cosine, support, (x.shape[1], y.shape[1]), angles)
