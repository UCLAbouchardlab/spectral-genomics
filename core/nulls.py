"""Alignment-aware sequence controls adapted from Louis's Stage 6B/6C models.

Fit these models on a training partition only. Evaluation copies supply their
subfamily and observed alignment paths, never bases for parameter fitting.
Position, adjacent and order-two controls share the fitted single-base laws;
the latter two also share the fitted adjacent-pair laws. These are sequence
controls, not models establishing biological function or independence.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

__all__ = [
    "AlignedCopy",
    "iter_aligned_copies",
    "alignment_path",
    "balanced_joint",
    "triplet_joint",
    "ArchitectureModel",
]


def _state(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value == 0:
        raise ValueError(
            "alignment states must be nonzero integers; map insertion labels with alignment_path"
        )
    return int(value)


@dataclass(frozen=True)
class AlignedCopy:
    """An oriented canonical copy and one consensus label per native base.

    Positive labels are one-based consensus positions in strictly increasing
    order. Zero marks an inserted query base; deleted consensus positions have
    no query entry. Orient reverse-strand copies toward the consensus first.
    The optional identifier is metadata and does not affect model fitting.
    """

    sequence: str
    subfamily: str
    positions: tuple[int, ...]
    identifier: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.sequence, str) or not self.sequence:
            raise ValueError("sequence must be a nonempty canonical DNA string")
        sequence = self.sequence.upper()
        if set(sequence) - set("ACGT"):
            raise ValueError("aligned copies require only A, C, G and T")
        if not isinstance(self.subfamily, str) or not self.subfamily:
            raise ValueError("subfamily must be a nonempty string")
        if not isinstance(self.identifier, str):
            raise ValueError("identifier must be a string")
        positions = tuple(self.positions)
        if len(positions) != len(sequence):
            raise ValueError("one consensus position is required per native base")
        if any(
            isinstance(p, (bool, np.bool_)) or not isinstance(p, Integral) or p < 0
            for p in positions
        ):
            raise ValueError("consensus positions must be nonnegative integers")
        mapped = [int(p) for p in positions if p]
        if any(a >= b for a, b in zip(mapped, mapped[1:])):
            raise ValueError("mapped consensus positions must be strictly increasing")
        object.__setattr__(self, "sequence", sequence)
        object.__setattr__(self, "positions", tuple(map(int, positions)))


def iter_aligned_copies(path: str | Path) -> Iterator[AlignedCopy]:
    """Stream validated aligned copies from JSON Lines, optionally gzip (.gz).

    Each line must be an object with ``sequence``, ``subfamily`` and
    ``positions``; ``identifier`` is optional. Additional fields in Louis's Alu
    records (strand, genomic coordinates, core and partition) are accepted but
    are not stored in this minimal model record. The reader applies no cohort,
    chromosome, family or eligibility filtering. Invalid or blank lines raise
    a ValueError identifying their source path and one-based line number.
    """
    source = Path(path)
    opener = gzip.open if source.suffix.lower() == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("expected a JSON object")
                yield AlignedCopy(
                    sequence=record["sequence"],
                    subfamily=record["subfamily"],
                    positions=record["positions"],
                    identifier=record.get("identifier", ""),
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"{source}:{line_number}: invalid aligned copy: {error}"
                ) from error


def alignment_path(positions: Iterable[int]) -> np.ndarray:
    """Map insertion labels to ``-preceding_consensus_position-1`` states.

    Leading insertions use state -1. Multiple inserted bases after one mapped
    position share a state. Deletions remain jumps between positive labels.
    """
    labels = tuple(positions)
    if any(isinstance(p, (bool, np.bool_)) or not isinstance(p, Integral) or p < 0 for p in labels):
        raise ValueError("consensus positions must be nonnegative integers")
    mapped = [p for p in labels if p]
    if any(a >= b for a, b in zip(mapped, mapped[1:])):
        raise ValueError("mapped consensus positions must be strictly increasing")
    labels = np.asarray(labels, dtype=np.int64)
    if not len(labels):
        return labels
    return np.where(labels, labels, -np.maximum.accumulate(labels) - 1)


def balanced_joint(
    counts: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    *,
    tolerance: float = 1e-11,
    max_iterations: int = 1000,
) -> np.ndarray:
    """Scale a positive table to specified normalized row/column marginals.

    Alternating scaling preserves all table odds ratios. Strictly positive
    counts and marginals match the smoothed architecture model; sparse tables
    require a separate support-aware procedure and are rejected here.
    """
    result = np.array(counts, dtype=float, copy=True)
    p, q = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if result.ndim != 2 or p.shape != (result.shape[0],) or q.shape != (result.shape[1],):
        raise ValueError("table and marginal dimensions do not match")
    if not result.size or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("counts must be finite and strictly positive")
    if any(
        not np.isfinite(v).all() or np.any(v <= 0) or not np.isclose(v.sum(), 1, rtol=0, atol=1e-12)
        for v in (p, q)
    ):
        raise ValueError("marginals must be finite, positive and sum to one")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, Integral)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer")
    # Dividing by a common scale protects against intermediate overflow without
    # changing the odds ratios or final balanced table.
    result /= result.max()
    for _ in range(max_iterations):
        result *= p[:, None] / result.sum(axis=1, keepdims=True)
        result *= q / result.sum(axis=0)
        if np.max(np.abs(result.sum(axis=1) - p)) < tolerance:
            return result
    raise RuntimeError("marginal balancing failed to converge")


def triplet_joint(raw: np.ndarray, left_pair: np.ndarray, right_pair: np.ndarray) -> np.ndarray:
    """Fit a four-base triplet law preserving both specified adjacent joints.

    Balance each fixed-middle-base slice of ``raw``. The two pair laws must
    share their middle marginal; all entries must be strictly positive.
    """
    raw = np.asarray(raw, dtype=float)
    ab, bc = np.asarray(left_pair, dtype=float), np.asarray(right_pair, dtype=float)
    if raw.shape != (4, 4, 4) or ab.shape != (4, 4) or bc.shape != (4, 4):
        raise ValueError("expected a (4,4,4) triplet table and two (4,4) pair laws")
    for value in (raw, ab, bc):
        if not np.isfinite(value).all() or np.any(value <= 0):
            raise ValueError("triplet counts and pair laws must be finite and positive")
    if not np.isclose(ab.sum(), 1, rtol=0, atol=1e-11) or not np.isclose(
        bc.sum(), 1, rtol=0, atol=1e-11
    ):
        raise ValueError("pair laws must sum to one")
    if not np.allclose(ab.sum(axis=0), bc.sum(axis=1), rtol=0, atol=2e-11):
        raise ValueError("pair laws have inconsistent middle marginals")
    result = np.empty_like(raw)
    for b in range(4):
        p, q = ab[:, b], bc[b, :]
        result[:, b, :] = balanced_joint(raw[:, b, :], p / p.sum(), q / q.sum()) * p.sum()
    return result


class ArchitectureModel:
    """Fitted subfamily/position controls of order zero, one or two.

    Use :meth:`fit` with training copies, then :meth:`sample` on held-out paths.
    Count tables receive one pseudocount per cell by default. Unseen positions,
    edges and triplets fall back to pooled counts from the same training
    subfamily; unseen subfamilies are rejected. Sampling one copy at a time
    avoids the original padded tensors across an entire genomic cohort.

    Probability methods return copies, protecting the fitted model from caller
    mutation. A fixed NumPy generator seed reproduces this API's output; it
    does not reproduce the original script's batched random-number ordering.
    """

    @classmethod
    def fit(
        cls, copies: Iterable[AlignedCopy], *, order: int = 2, pseudocount: float = 1.0
    ) -> "ArchitectureModel":
        """Accumulate training counts in one pass without retaining copies."""
        if (
            isinstance(order, (bool, np.bool_))
            or not isinstance(order, Integral)
            or order not in (0, 1, 2)
        ):
            raise ValueError("order must be 0, 1 or 2")
        if not np.isfinite(pseudocount) or pseudocount <= 0:
            raise ValueError("pseudocount must be finite and positive")
        model = cls()
        model.order = int(order)
        model.pseudocount = float(pseudocount)
        base = defaultdict(lambda: np.full(4, float(pseudocount)))
        pair = defaultdict(lambda: np.full((4, 4), float(pseudocount)))
        third = defaultdict(lambda: np.full((4, 4, 4), float(pseudocount)))
        families = set()
        n = 0
        for copy in copies:
            if not isinstance(copy, AlignedCopy):
                raise TypeError("training copies must be AlignedCopy instances")
            n += 1
            f = copy.subfamily
            families.add(f)
            states = alignment_path(copy.positions)
            bases = np.fromiter(("ACGT".index(x) for x in copy.sequence), dtype=np.uint8)
            np.add.at(base[f, None], bases, 1)
            if order >= 1:
                np.add.at(pair[f, None, None], (bases[:-1], bases[1:]), 1)
            if order == 2:
                np.add.at(third[f, None, None, None], (bases[:-2], bases[1:-1], bases[2:]), 1)
            for j, (state, b) in enumerate(zip(states, bases)):
                base[f, int(state)][b] += 1
                if order >= 1 and j:
                    pair[f, int(states[j - 1]), int(state)][bases[j - 1], b] += 1
                if order == 2 and j >= 2:
                    third[f, int(states[j - 2]), int(states[j - 1]), int(state)][
                        bases[j - 2], bases[j - 1], b
                    ] += 1
        if not n:
            raise ValueError("at least one training copy is required")
        model.families = frozenset(families)
        model.training_copies = n
        model._base, model._pair, model._third = dict(base), dict(pair), dict(third)
        model._probabilities, model._transitions, model._transitions2 = {}, {}, {}
        return model

    def _check_family(self, family: str) -> None:
        if family not in self.families:
            raise ValueError(f"subfamily {family!r} was not present in training")

    def _p(self, family: str, state: int) -> np.ndarray:
        self._check_family(family)
        key = family, state
        if key not in self._probabilities:
            counts = self._base.get(key, self._base[family, None])
            self._probabilities[key] = counts / counts.sum()
        return self._probabilities[key]

    def probabilities(self, family: str, state: int) -> np.ndarray:
        """Single-base probabilities in A,C,G,T order at an alignment state."""
        return self._p(family, _state(state)).copy()

    def _transition(self, family: str, left: int, right: int) -> np.ndarray:
        if self.order < 1:
            raise ValueError("adjacent transitions require a model fit with order >= 1")
        self._check_family(family)
        key = family, left, right
        if key not in self._transitions:
            p, q = self._p(family, left), self._p(family, right)
            raw = self._pair.get(key, self._pair[family, None, None])
            self._transitions[key] = balanced_joint(raw, p, q) / p[:, None]
        return self._transitions[key]

    def transition(self, family: str, left: int, right: int) -> np.ndarray:
        """Conditional next-base law whose joint preserves both base marginals."""
        return self._transition(family, _state(left), _state(right)).copy()

    def _transition2(self, family: str, first: int, middle: int, last: int) -> np.ndarray:
        if self.order < 2:
            raise ValueError("triplet transitions require a model fit with order = 2")
        self._check_family(family)
        key = family, first, middle, last
        if key not in self._transitions2:
            ab = self._p(family, first)[:, None] * self._transition(family, first, middle)
            bc = self._p(family, middle)[:, None] * self._transition(family, middle, last)
            raw = self._third.get(key, self._third[family, None, None, None])
            self._transitions2[key] = triplet_joint(raw, ab, bc) / ab[:, :, None]
        return self._transitions2[key]

    def transition2(self, family: str, first: int, middle: int, last: int) -> np.ndarray:
        """Conditional next-base law preserving both fitted adjacent pair laws."""
        return self._transition2(family, _state(first), _state(middle), _state(last)).copy()

    def sample(self, copy: AlignedCopy, *, rng: int | np.random.Generator) -> str:
        """Sample one canonical sequence with the copy's observed length/path.

        ``copy.sequence`` supplies length only. Its observed bases are ignored.
        Supply a seed or an existing Generator explicitly for reproducibility.
        """
        if not isinstance(copy, AlignedCopy):
            raise TypeError("copy must be an AlignedCopy instance")
        self._check_family(copy.subfamily)
        generator = np.random.default_rng(rng)
        keys = alignment_path(copy.positions)
        draws = generator.random(len(keys))
        out = np.empty(len(keys), dtype=np.uint8)
        family = copy.subfamily
        for j, state in enumerate(keys):
            if self.order == 0 or j == 0:
                p = self._p(family, int(state))
            elif self.order == 1 or j == 1:
                p = self._transition(family, int(keys[j - 1]), int(state))[out[j - 1]]
            else:
                p = self._transition2(family, int(keys[j - 2]), int(keys[j - 1]), int(state))[
                    out[j - 2], out[j - 1]
                ]
            cumulative = np.cumsum(p)
            cumulative[-1] = 1.0
            out[j] = np.searchsorted(cumulative, draws[j], side="left")
        return bytes(np.frombuffer(b"ACGT", dtype=np.uint8)[out]).decode("ascii")

    def sample_many(
        self, copies: Iterable[AlignedCopy], *, rng: int | np.random.Generator
    ) -> Iterator[str]:
        """Yield independent copy draws from a shared explicit random stream."""
        generator = np.random.default_rng(rng)
        for copy in copies:
            yield self.sample(copy, rng=generator)
