"""Exact motif-pair counts and floating-point association estimators.

No spectral PSD claim is made for the lag-specific covariance sequence.
"""

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .sequence import EncodedSequence, _integer, _kmer_size, encode_sequence

U64_MAX = 2**64 - 1
HEADER = struct.Struct("<8s5Q")


def exact_sum(a):
    """Return Python integer, avoiding uint64 wrap even for malformed files."""
    a = np.asarray(a)
    if not a.size:
        return 0
    m = int(a.max())
    if m * a.size <= U64_MAX:
        return int(a.sum(dtype=np.uint64))
    # Split into 32-bit limbs in bounded chunks. Each reduction is safe,
    # even if a single matrix entry is close to UINT64_MAX.
    flat = a.ravel()
    total = 0
    step = 1 << 20
    for i in range(0, flat.size, step):
        x = flat[i : i + step].astype(np.uint64, copy=False)
        total += int((x & np.uint64(0xFFFFFFFF)).sum(dtype=np.uint64))
        total += int((x >> np.uint64(32)).sum(dtype=np.uint64)) << 32
    return total


@dataclass(frozen=True)
class PairBlock:
    counts: np.ndarray
    left: np.ndarray
    right: np.ndarray
    total: int

    def transpose(self):
        return PairBlock(self.counts.T, self.right, self.left, self.total)


def block_from_counts(counts):
    c = np.asarray(counts)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or not c.size or c.dtype.kind not in "iu":
        raise ValueError("counts must be a nonempty square integer matrix")
    if c.dtype.kind == "i" and np.any(c < 0):
        raise ValueError("negative count")
    n = exact_sum(c)
    if n > U64_MAX:
        raise OverflowError("pair total exceeds uint64")
    return PairBlock(c, c.sum(axis=1, dtype=np.uint64), c.sum(axis=0, dtype=np.uint64), n)


class PairFile:
    """Read GSPAIR01 as read-only, memory-mapped blocks. Validate on access.

    Compatible with Louis's original C output. Retain input checksums and record
    metadata separately; structural validation does not establish provenance.
    """

    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as f:
            raw = f.read(HEADER.size)
            if len(raw) != HEADER.size:
                raise ValueError("truncated header")
            magic, k, mode, nl, nb, nr = HEADER.unpack(raw)
            if (
                magic != b"GSPAIR01"
                or not 1 <= k <= 6
                or mode not in (0, 1)
                or not 1 <= nl <= 65536
                or nb != (1 if mode else nl)
                or nr == 0
            ):
                raise ValueError("invalid pair file header")
            raw = f.read(8 * nl)
            if len(raw) != 8 * nl:
                raise ValueError("truncated lag list")
            lags = struct.unpack(f"<{nl}Q", raw)
            if any(b <= a for a, b in zip(lags, lags[1:])) or (mode and lags[0] == 0):
                raise ValueError("invalid lag metadata")
            V = 4**k
            length = 1 + 2 * V + V * V
            offset = HEADER.size + 8 * nl
            if self.path.stat().st_size != offset + 8 * nb * length:
                raise ValueError("incorrect binary file length")
        self.k, self.vocab, self.lags, self.nrecords = k, V, lags, nr
        self.pooled = bool(mode)
        self._index = {r: i for i, r in enumerate(lags)}
        self._data = np.memmap(self.path, dtype="<u8", mode="r", offset=offset, shape=(nb, length))

    def _block(self, i, validate=True):
        raw = self._data[i]
        V = self.vocab
        b = PairBlock(
            raw[1 + 2 * V :].reshape(V, V), raw[1 : 1 + V], raw[1 + V : 1 + 2 * V], int(raw[0])
        )
        if validate:
            expected = block_from_counts(b.counts)
            if (
                expected.total != b.total
                or not np.array_equal(expected.left, b.left)
                or not np.array_equal(expected.right, b.right)
            ):
                raise ValueError("inconsistent counts, marginals or total")
        return b

    def lag(self, r, validate=True):
        if self.pooled:
            raise ValueError("individual lags unavailable in pooled file")
        if isinstance(r, (bool, np.bool_)) or not isinstance(r, (int, np.integer)):
            raise TypeError("lag must be an integer")
        r = int(r)
        b = self._block(self._index[abs(r)], validate)
        return b.transpose() if r < 0 else b

    def pool(self, lags=None):
        """Exact uniform oriented pool. Default: all recorded positive lags."""
        if self.pooled:
            if lags is not None and tuple(lags) != self.lags:
                raise ValueError("cannot subset a directly pooled file")
            return self._block(0)
        lags = tuple(r for r in self.lags if r > 0) if lags is None else tuple(lags)
        if (
            not lags
            or any(
                not isinstance(r, (int, np.integer)) or isinstance(r, (bool, np.bool_)) or r <= 0
                for r in lags
            )
            or len(set(lags)) != len(lags)
        ):
            raise ValueError("pool requires unique positive integer lags")
        out = np.zeros((self.vocab, self.vocab), dtype=np.uint64)
        total = 0
        for r in lags:
            b = self.lag(r)
            total += b.total
            if total > U64_MAX:
                raise OverflowError("pooled total exceeds uint64")
            out += b.counts
        return block_from_counts(out)

    def validate(self):
        for i in range(self._data.shape[0]):
            self._block(i)

    def close(self):
        """Release the memory map, including its Windows file handle.

        Borrowed blocks must no longer be used after closing the file.
        """
        mmap = getattr(self._data, "_mmap", None)
        if mmap is not None:
            mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@dataclass(frozen=True)
class Estimate:
    joint: np.ndarray  # raw or shrinkage-adjusted joint
    left: np.ndarray
    right: np.ndarray
    independence: np.ndarray
    covariance: np.ndarray
    association: np.ndarray
    expected_counts: np.ndarray  # oriented count mass, not independent sample size
    support: np.ndarray  # positive margins on both sides
    total: int | float
    alpha: float


def _estimate(p, total, alpha, symmetric=False):
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if not total:
        p = np.full(p.shape, np.nan)
        a = np.full(p.shape[0], np.nan)
        return Estimate(
            p,
            a,
            a.copy(),
            p.copy(),
            p.copy(),
            p.copy(),
            p.copy(),
            np.zeros(p.shape, bool),
            total,
            alpha,
        )
    a = p.sum(axis=1)
    b = a.copy() if symmetric else p.sum(axis=0)
    q = np.outer(a, b)
    support = (a[:, None] > 0) & (b[None, :] > 0)
    if alpha:
        # Stable even when alpha approaches the largest finite float.
        w = 1 / (1 + alpha / float(total))
        p = w * p + (1 - w) * q
    c = p - q
    m = np.full(p.shape, np.nan)
    np.divide(2 * c, p + q, out=m, where=support & ((p + q) > 0))
    return Estimate(p, a, b, q, c, m, float(total) * q, support, total, alpha)


def estimate(block, *, symmetric=False, alpha=0):
    """Pairwise covariance and M=2(P-Q)/(P+Q).

    For context pools, symmetric=True forms J=(P+P.T)/2 before estimating
    marginals. Absent-marginal associations and empty distributions are NaN.
    Counts stay exact as uint64; probability calculations are float64.
    """
    p = block.counts.astype(np.float64)
    if block.total:
        p /= float(block.total)
        if symmetric:
            p = (p + p.T) * 0.5
    return _estimate(p, block.total, alpha, symmetric)


def _lags(lags):
    values = tuple(_integer(r, "lag") for r in lags)
    if not values or len(set(values)) != len(values):
        raise ValueError("lags must be nonempty unique nonnegative integers")
    return tuple(sorted(values))


@dataclass(frozen=True)
class PairCounts:
    """In-memory counterpart of :class:`PairFile`.

    Lags are motif-start distances in bases. Counts are oriented left to right;
    a negative lag returns the positive-lag transpose. Uniform context pooling
    sums counts before normalization. ``pooled`` saves memory when only the
    aggregate across positive lags is needed.
    """

    k: int
    lags: tuple
    blocks: tuple
    nrecords: int
    pooled: bool = False

    @property
    def vocab(self):
        return 4**self.k

    def lag(self, lag, validate=True):
        if self.pooled:
            raise ValueError("individual lags unavailable in pooled counts")
        if isinstance(lag, (bool, np.bool_)) or not isinstance(lag, (int, np.integer)):
            raise TypeError("lag must be an integer")
        try:
            block = self.blocks[self.lags.index(abs(int(lag)))]
        except ValueError as exc:
            raise KeyError(abs(int(lag))) from exc
        return block.transpose() if lag < 0 else block

    def pool(self, lags=None):
        if self.pooled:
            if lags is not None and tuple(lags) != self.lags:
                raise ValueError("cannot subset directly pooled counts")
            return self.blocks[0]
        selected = tuple(r for r in self.lags if r > 0) if lags is None else _lags(lags)
        if not selected or any(r <= 0 for r in selected):
            raise ValueError("pool requires positive lags")
        out = np.zeros((self.vocab, self.vocab), dtype=np.uint64)
        total = 0
        for lag in selected:
            block = self.lag(lag)
            total += block.total
            if total > U64_MAX:
                raise OverflowError("pooled total exceeds uint64")
            out += block.counts
        return block_from_counts(out)


def _accumulators(k, lags, pooled, max_matrix_bytes):
    k = _kmer_size(k)
    lags = _lags(lags)
    if pooled and 0 in lags:
        raise ValueError("direct pooling requires strictly positive lags")
    cap = _integer(max_matrix_bytes, "max_matrix_bytes", 1)
    vocab = 4**k
    nblocks = 1 if pooled else len(lags)
    # Count matrices and their returned left/right margins. Integer-index
    # scratch is separately bounded to at most 2 MiB per counting chunk.
    required = nblocks * (8 * vocab * vocab + 16 * vocab)
    if required > cap:
        raise MemoryError(
            f"pair output requires {required} bytes, exceeding max_matrix_bytes={cap}"
        )
    return k, lags, [np.zeros((vocab, vocab), dtype=np.uint64) for _ in range(nblocks)]


def _add_encoded(encoded, lags, matrices, pooled, totals, *, new_boundary=0):
    """Add pairs whose right motif ends strictly after new_boundary."""
    vocab = encoded.vocab
    for j, lag in enumerate(lags):
        slot = 0 if pooled else j
        n = sum(
            max(0, b - encoded.k + 1 - lag - max(a, new_boundary - lag - encoded.k + 1))
            for a, b in encoded.runs
        )
        if totals[slot] + n > U64_MAX:
            raise OverflowError("aggregate pair count exceeds uint64")
        for a, b in encoded.runs:
            first = max(a, new_boundary - lag - encoded.k + 1)
            stop = b - encoded.k + 1 - lag
            for start in range(first, max(first, stop), 131072):
                end = min(start + 131072, stop)
                left = encoded.codes[start:end].astype(np.int64)
                right = encoded.codes[start + lag : end + lag]
                np.add.at(matrices[slot].ravel(), left * vocab + right, np.uint64(1))
        totals[slot] += n


def count_pairs(
    sequences, *, k=None, lags=range(8, 17), pooled=False, max_matrix_bytes=512 * 1024**2
):
    """Count eligible motif pairs in one sequence or an iterable of records.

    Input may be a string, :class:`EncodedSequence`, or an iterable containing
    either. Strings require ``k``; encoded inputs must all use the same k.
    Counts never bridge records, masks, ambiguous bases or adjacent includes.
    Lags may overlap motifs (including lag zero); callers choose ``lag >= k``
    when disjoint motifs are required. Defaults match the Alu 8..16 context.

    Only one input record is held at a time. A dense matrix uses ``8*16**k``
    bytes per retained lag; ``pooled=True`` retains one matrix. Use
    :func:`count_fasta_pairs` for bounded-memory chromosome FASTA processing.
    """
    if isinstance(sequences, (str, EncodedSequence)):
        sequences = (sequences,)
    iterator = iter(sequences)
    missing = object()
    try:
        first = next(iterator)
    except StopIteration:
        if k is None:
            raise ValueError("k is required for an empty sequence iterable")
        first = missing
    inferred = first.k if isinstance(first, EncodedSequence) else k
    if inferred is None:
        raise ValueError("k is required when counting string sequences")
    inferred, lags, matrices = _accumulators(inferred, lags, pooled, max_matrix_bytes)
    if k is not None and _kmer_size(k) != inferred:
        raise ValueError("k differs from encoded sequence k")
    totals = [0] * len(matrices)
    import itertools

    nrecords = 0
    for sequence in itertools.chain(() if first is missing else (first,), iterator):
        encoded = (
            sequence
            if isinstance(sequence, EncodedSequence)
            else encode_sequence(sequence, inferred)
        )
        if encoded.k != inferred:
            raise ValueError("all encoded sequences must use the same k")
        _add_encoded(encoded, lags, matrices, pooled, totals)
        nrecords += 1
    return PairCounts(
        inferred, lags, tuple(block_from_counts(m) for m in matrices), nrecords, bool(pooled)
    )


def count_fasta_pairs(
    source,
    *,
    k,
    lags=range(8, 17),
    pooled=False,
    chunk_size=1024 * 1024,
    max_matrix_bytes=512 * 1024**2,
):
    """Stream unmasked plain/gzip FASTA with exact pairs across chunk boundaries.

    Memory beyond dense output is proportional to ``chunk_size+max(lags)+k``.
    Sequence tails preserve only enough context for the largest lag. Ambiguous
    bases and FASTA record boundaries still split eligibility. For interval
    masks, encode individual repeat copies explicitly and use :func:`count_pairs`.
    """
    from .io import iter_fasta_chunks

    k, lags, matrices = _accumulators(k, lags, pooled, max_matrix_bytes)
    totals = [0] * len(matrices)
    tail = ""
    keep = max(lags) + k - 1
    # Large distances otherwise silently turn a bounded stream into a large
    # sequence allocation, even if no pair can yet be counted.
    if keep > max_matrix_bytes:
        raise MemoryError("lag context exceeds max_matrix_bytes")
    nrecords = 0
    for chunk in iter_fasta_chunks(source, chunk_size=chunk_size):
        if chunk.start == 0:
            tail = ""
            nrecords += 1
        combined = tail + chunk.sequence
        encoded = encode_sequence(combined, k)
        _add_encoded(encoded, lags, matrices, pooled, totals, new_boundary=len(tail))
        tail = combined[-keep:] if keep else ""
    return PairCounts(
        k, lags, tuple(block_from_counts(m) for m in matrices), nrecords, bool(pooled)
    )


def weighted_context(pairfile, lags, weights, *, alpha=0):
    """Nonnegative real-weight context pooling (float64, not exact counts).

    Weights specify relative pair mass. alpha, if used, is in units of that
    weighted mass and is not an independent-observation count.
    """
    if pairfile.pooled:
        raise ValueError("weighted context requires separate lags")
    lags = tuple(lags)
    w = np.asarray(weights, dtype=float)
    if (
        not lags
        or len(set(lags)) != len(lags)
        or w.shape != (len(lags),)
        or any(
            not isinstance(r, (int, np.integer)) or isinstance(r, (bool, np.bool_)) or r <= 0
            for r in lags
        )
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or not np.any(w > 0)
    ):
        raise ValueError("invalid positive-lag weights")
    c = np.zeros((pairfile.vocab, pairfile.vocab), dtype=float)
    n = 0.0
    for r, weight in zip(lags, w):
        b = pairfile.lag(r)
        with np.errstate(over="raise", invalid="raise"):
            c += weight * b.counts
            n += float(weight) * b.total
        if not np.isfinite(n):
            raise OverflowError("weighted pair mass overflow")
    if n:
        c /= n
        c = 0.5 * (c + c.T)
    return _estimate(c, n, alpha, True)
