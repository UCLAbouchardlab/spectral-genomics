"""Fixed motif-map features for downstream sequence models.

Fit a map using development data, freeze it, then transform held-out histograms
without refitting. These features summarize existing DNA sequence information;
their utility must be compared against a suitable sequence baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._validation import finite_array, positive_int
from .sequence import encode_sequence


def motif_histogram(sequence: str, k: int = 3, *, normalize: bool = True) -> np.ndarray:
    """Count eligible overlapping k-mers, excluding noncanonical-base windows.

    Returns A/C/G/T base-4 vocabulary order. Normalization requires at least one
    valid start; the count form can represent an empty population with zeros.
    """
    counts = np.asarray(encode_sequence(sequence, k).counts).copy()
    if not normalize:
        return counts
    mass = counts.sum()
    if not mass:
        raise ValueError("sequence has no eligible k-mer starts")
    return counts / float(mass)


@dataclass(frozen=True)
class FrozenMotifFeatures:
    """An immutable vocabulary-by-feature projection with explicit motif support."""

    factors: np.ndarray
    support: np.ndarray

    def __post_init__(self):
        factors = finite_array(self.factors, "factors", ndim=2)
        support = np.asarray(self.support)
        if support.shape != (factors.shape[0],) or support.dtype.kind != "b" or not support.any():
            raise ValueError("support must be a nonempty boolean motif mask")
        if not factors.shape[1]:
            raise ValueError("at least one feature is required")
        factors, support = factors.copy(), support.copy()
        factors.setflags(write=False)
        support.setflags(write=False)
        object.__setattr__(self, "factors", factors)
        object.__setattr__(self, "support", support)

    @classmethod
    def from_association(
        cls, association, *, support=None, rank: int = 4, orthonormal: bool = True
    ):
        """Freeze a centered spectral map on development data.

        ``orthonormal=True`` uses a basis of the centered map, following the
        Stage 7 feature construction. Basis rotations leave its span unchanged.
        Tied clusters may increase the number of retained features.
        """
        from scipy.linalg import orth

        from .geometry import spectral_embedding

        positive_int(rank, "rank")
        fit = spectral_embedding(association, support=support, rank=rank)
        if not len(fit.indices) or not fit.coordinates.shape[1]:
            raise ValueError("association has no supported spectral features")
        z = fit.coordinates - fit.coordinates.mean(axis=0)
        if orthonormal:
            z = orth(z)
        if not z.shape[1] or not np.linalg.norm(z):
            raise ValueError("centered map has no nonzero features")
        mask = np.zeros(len(association), dtype=bool)
        mask[fit.indices] = True
        factors = np.zeros((len(association), z.shape[1]))
        factors[fit.indices] = z
        return cls(factors, mask)

    @classmethod
    def from_comparison(
        cls,
        left_association,
        right_association,
        *,
        support=None,
        rank: int = 4,
        max_angle_degrees: float = 25,
    ):
        """Freeze recurring directions from two independent development maps.

        Following Stage 7, center each signed spectral map, orthonormalize its
        columns, then use the SVD of their cross-basis product to find principal
        vectors. Keep left-map vectors whose principal angles are at most the
        fixed threshold. ``support`` is the joint boolean motif support of both
        maps; unsupported factors are zero. Tied spectral clusters can expand
        the requested rank. Signs follow the largest absolute loading; vectors
        within a degenerate principal-angle space may still rotate together.

        Both inputs must be development maps reserved for feature selection.
        This method neither scores held-out outcomes nor chooses the angle
        threshold. Freeze that choice and these factors before evaluation.
        """
        from scipy.linalg import orth

        from .geometry import spectral_embedding

        positive_int(rank, "rank")
        angle = np.asarray(max_angle_degrees)
        if (
            angle.ndim != 0
            or angle.dtype.kind not in "iuf"
            or not np.isfinite(angle)
            or not 0 <= angle <= 90
        ):
            raise ValueError("max_angle_degrees must be a finite angle in [0, 90]")
        left, right = np.asarray(left_association), np.asarray(right_association)
        if left.ndim != 2 or left.shape[0] != left.shape[1] or left.shape != right.shape:
            raise ValueError("development associations must be square with matching vocabularies")
        fits = [spectral_embedding(a, support=support, rank=rank) for a in (left, right)]
        bases = []
        for fit in fits:
            coordinates = fit.coordinates
            if not len(coordinates) or not coordinates.shape[1]:
                raise ValueError("development maps must have supported spectral features")
            basis = orth(coordinates - coordinates.mean(axis=0))
            if not basis.shape[1]:
                raise ValueError("development maps must have nonzero centered features")
            bases.append(basis)
        principal_left, singular_values, _ = np.linalg.svd(
            bases[0].T @ bases[1], full_matrices=False
        )
        angles = np.degrees(np.arccos(np.clip(singular_values, 0, 1)))
        selected = angles <= float(angle)
        if not np.any(selected):
            raise ValueError("no recurring development directions meet the angle threshold")
        chosen = bases[0] @ principal_left[:, selected]
        for column in range(chosen.shape[1]):
            largest = np.argmax(np.abs(chosen[:, column]))
            chosen[:, column] *= np.sign(chosen[largest, column])
        mask = np.zeros(len(left), dtype=bool)
        mask[fits[0].indices] = True
        factors = np.zeros((len(left), chosen.shape[1]))
        factors[fits[0].indices] = chosen
        return cls(factors, mask)

    def transform(self, histograms) -> np.ndarray:
        """Project normalized motif histograms without learning from them.

        Positive mass on unsupported motifs is rejected instead of silently
        dropping it or renormalizing it. A single histogram yields one vector.
        """
        x = finite_array(histograms, "histograms")
        if x.ndim not in (1, 2) or x.shape[-1] != len(self.factors) or np.any(x < 0):
            raise ValueError("histograms must be nonnegative with the fitted vocabulary")
        if not np.allclose(x.sum(axis=-1), 1, rtol=1e-10, atol=1e-12):
            raise ValueError("histograms must sum to one")
        if np.any(x[..., ~self.support] > 0):
            raise ValueError("histogram contains motifs outside the fitted support")
        return x @ self.factors
