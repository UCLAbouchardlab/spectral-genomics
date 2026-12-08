"""DNA encoding with explicit, zero-based half-open interval boundaries.

Motif codes use the manuscript's A=0, C=1, G=2, T=3 base-four order.
Noncanonical ASCII letters and ``-.`` are missing bases, splitting valid runs.
This module operates on one supplied sequence; use :mod:`.io` for streaming.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

BASES = "ACGT"
INVALID_CODE = 65535
MAX_K = 6
_LOOKUP = np.full(256, 255, dtype=np.uint8)
for _i, _base in enumerate(BASES):
    _LOOKUP[ord(_base)] = _LOOKUP[ord(_base.lower())] = _i


def _integer(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _kmer_size(k: int) -> int:
    k = _integer(k, "k", 1)
    if k > MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}")
    return k


def _sequence_bytes(sequence: str) -> np.ndarray:
    if not isinstance(sequence, str):
        raise TypeError("sequence must be an unwrapped DNA string")
    try:
        raw = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    except UnicodeEncodeError as exc:
        raise ValueError("sequence must contain ASCII letters, '-' or '.'") from exc
    valid = ((raw >= 65) & (raw <= 90)) | ((raw >= 97) & (raw <= 122)) | (raw == 45) | (raw == 46)
    if not np.all(valid):
        raise ValueError("sequence must contain ASCII letters, '-' or '.'")
    return _LOOKUP[raw]


def _intervals(values, length: int, *, disjoint: bool) -> tuple[tuple[int, int], ...]:
    rows = []
    for row in values:
        try:
            a, b = row
        except (TypeError, ValueError) as exc:
            raise ValueError("intervals must contain (start, end) pairs") from exc
        a, b = _integer(a, "interval start"), _integer(b, "interval end")
        if not a < b <= length:
            raise ValueError(f"invalid interval [{a}, {b}) for sequence length {length}")
        rows.append((a, b))
    rows.sort()
    if disjoint and any(b > c for (_, b), (c, _) in zip(rows, rows[1:])):
        raise ValueError("include intervals must not overlap")
    return tuple(rows)


@dataclass(frozen=True)
class EncodedSequence:
    """One encoded sequence; arrays are read-only and independent of input.

    ``codes`` has ``max(0, length-k+1)`` entries; invalid starts are 65535.
    ``runs`` contains canonical base spans, keeping adjacent include intervals
    separate. ``selected_bases`` includes selected ambiguous bases; ``eligible``
    counts only selected canonical bases. Memory is linear in sequence length.
    """

    k: int
    length: int
    codes: np.ndarray
    runs: tuple[tuple[int, int], ...]
    counts: np.ndarray
    raw: np.ndarray
    eligible: np.ndarray
    selected_bases: int
    valid_starts: int

    @property
    def vocab(self) -> int:
        return 4**self.k

    @property
    def nruns(self) -> int:
        return len(self.runs)


def encode_sequence(sequence: str, k: int, *, include=None, exclude=()) -> EncodedSequence:
    """Encode DNA without bridging missing bases, masks, or include boundaries.

    Includes and excludes are sorted internally. Includes must be disjoint;
    adjacent includes remain separate even when both contain canonical DNA.
    Overlapping excludes are allowed. ``include=None`` selects the whole
    sequence; an empty iterable selects nothing. Coordinates refer to the
    supplied, already unwrapped string. ``1 <= k <= 6`` matches Louis's code.
    """
    k = _kmer_size(k)
    bases = _sequence_bytes(sequence)
    length = len(bases)
    inc = (
        ((0, length),)
        if include is None and length
        else (() if include is None else _intervals(include, length, disjoint=True))
    )
    exc = _intervals(exclude, length, disjoint=False)
    selected = np.zeros(length, dtype=bool)
    for a, b in inc:
        selected[a:b] = True
    for a, b in exc:
        selected[a:b] = False
    raw = np.bincount(np.minimum(bases, 4), minlength=5).astype(np.uint64)
    eligible = np.bincount(bases[selected & (bases < 4)], minlength=4).astype(np.uint64)
    codes = np.full(max(0, length - k + 1), INVALID_CODE, dtype=np.uint16)
    runs = []
    for a, b in inc:
        valid = selected[a:b] & (bases[a:b] < 4)
        edges = np.flatnonzero(np.diff(np.r_[False, valid, False])) + a
        for lo, hi in zip(edges[::2], edges[1::2]):
            lo, hi = int(lo), int(hi)
            runs.append((lo, hi))
            n = hi - lo - k + 1
            if n > 0:
                target = codes[lo : lo + n]
                target[:] = 0
                for j in range(k):
                    target <<= 2
                    target |= bases[lo + j : lo + j + n]
    counts = np.bincount(codes[codes != INVALID_CODE], minlength=4**k).astype(np.uint64)
    for array in (codes, counts, raw, eligible):
        array.flags.writeable = False
    return EncodedSequence(
        k,
        length,
        codes,
        tuple(runs),
        counts,
        raw,
        eligible,
        int(np.count_nonzero(selected)),
        int(counts.sum()),
    )


def motif_code(motif: str) -> int:
    """Return a canonical motif's base-four integer code (case insensitive)."""
    _kmer_size(len(motif))
    bases = _sequence_bytes(motif)
    if np.any(bases > 3):
        raise ValueError("motif must contain only A, C, G and T")
    code = 0
    for base in bases:
        code = 4 * code + int(base)
    return code


def decode_motif(code: int, k: int) -> str:
    """Decode a motif code in lexicographic ACGT order."""
    k = _kmer_size(k)
    code = _integer(code, "code")
    if code >= 4**k:
        raise ValueError("code is outside the motif vocabulary")
    return "".join(BASES[(code >> (2 * j)) & 3] for j in range(k - 1, -1, -1))


def reverse_complement(sequence: str) -> str:
    """Reverse-complement canonical DNA and preserve other ASCII symbols.

    As in the original reference, noncanonical symbols are reversed unchanged;
    they remain missing bases when encoded. The result is uppercase.
    """
    _sequence_bytes(sequence)
    return sequence.upper().translate(str.maketrans("ACGT", "TGCA"))[::-1]


def reverse_complement_code(code: int, k: int) -> int:
    """Reverse-complement a canonical motif code."""
    return motif_code(reverse_complement(decode_motif(code, k)))
