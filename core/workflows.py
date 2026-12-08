"""Composable repeat workflows with explicit training and evaluation inputs.

No genome downloads, historical result directories, or manuscript decisions are
implicit. Fit ArchitectureModel on development copies first, choose the design,
then call analyze_repeats on each evaluation chromosome or block. The workflow
accepts a one-pass stream and stores only count matrices plus one repeat copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from ._validation import positive_int
from .nulls import AlignedCopy, ArchitectureModel
from .pairs import block_from_counts, count_pairs
from .provenance import stable_seed
from .residuals import ResidualAssociation, residual_association
from .sequence import _kmer_size


@dataclass(frozen=True)
class RepeatAnalysis:
    observed_counts: np.ndarray
    reference_counts: np.ndarray
    residual: ResidualAssociation
    copies: int
    k: int
    lags: tuple[int, ...]
    seed: int
    model_order: int


def analyze_repeats(
    copies: Iterable[AlignedCopy],
    *,
    model: ArchitectureModel,
    k: int = 3,
    lags=range(8, 17),
    draws: int = 12,
    seed: int = 0,
    max_matrix_bytes: int = 512 * 1024**2,
) -> RepeatAnalysis:
    """Count observations and independent architecture-control draws per copy.

    Counts are pooled over positive start separations within each copy. Motifs
    must not overlap. Every simulated copy retains length, family and alignment
    path, and must contribute exactly as many eligible pairs as its observation.
    Seeds depend on record order, identifier, and draw; preserve input order for
    repeatability. Output memory is capped before allocation; no concatenation
    of full chromosomes or padded all-copy probability arrays is needed.

    The caller must exclude training-related copy groups from evaluation and
    freeze rank/lag/model choices before comparing held-out residuals. The
    returned result is a sequence statistic, not evidence of predictive utility.
    """
    if not isinstance(model, ArchitectureModel):
        raise TypeError("model must be an ArchitectureModel fitted on development data")
    k, draws = _kmer_size(k), positive_int(draws, "draws")
    cap = positive_int(max_matrix_bytes, "max_matrix_bytes")
    stable_seed(seed)  # Validate before processing the source.
    lag_values = tuple(lags)
    if (
        not lag_values
        or any(
            isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x < k
            for x in lag_values
        )
        or len(set(lag_values)) != len(lag_values)
    ):
        raise ValueError("lags must be distinct integer start separations >= k")
    lag_values = tuple(sorted(map(int, lag_values)))
    vocab = 4**k
    # Retained counts + current pair output + pooled-reference scratch and the
    # floating association results. The budget is an array estimate, not RSS.
    required = (draws + 30) * vocab * vocab * 8 + 32 * vocab
    if required > cap:
        raise MemoryError(
            f"repeat workflow estimates {required} array bytes, above max_matrix_bytes={cap}"
        )
    observed = np.zeros((vocab, vocab), dtype=np.uint64)
    refs = np.zeros((draws, vocab, vocab), dtype=np.uint64)
    records, pair_mass = 0, 0
    for index, copy in enumerate(copies):
        if not isinstance(copy, AlignedCopy):
            raise TypeError("copies must contain AlignedCopy instances")
        raw = count_pairs(
            copy.sequence, k=k, lags=lag_values, pooled=True, max_matrix_bytes=cap
        ).pool()
        pair_mass += raw.total
        if pair_mass * draws > np.iinfo(np.uint64).max:
            raise OverflowError("pooled simulated pair total exceeds uint64")
        observed += raw.counts
        for draw in range(draws):
            stream_seed = stable_seed(seed, "repeat", index, copy.identifier, draw)
            simulated = model.sample(copy, rng=stream_seed)
            control = count_pairs(
                simulated, k=k, lags=lag_values, pooled=True, max_matrix_bytes=cap
            ).pool()
            if control.total != raw.total:
                raise RuntimeError("simulated and observed eligibility differ")
            refs[draw] += control.counts
        records += 1
    if not records or not block_from_counts(observed).total:
        raise ValueError("no copies with eligible motif pairs")
    residual = residual_association(observed, refs)
    return RepeatAnalysis(observed, refs, residual, records, k, lag_values, seed, model.order)
