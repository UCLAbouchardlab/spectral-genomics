"""Complete motif windows and original memory-mapped GSWIND01 files.

Window width counts motif starts; a width-B window spans B+k-1 DNA bases.
"""

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .sequence import EncodedSequence, _integer

HEADER = struct.Struct("<8s6Q")


class WindowFile:
    """GSWIND01. Keep source record metadata, FASTA/masks and checksums separately.

    Structural validation cannot establish that all eligible runs were emitted;
    it checks each observed run's complete grid, ordering and code bounds.
    """

    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as f:
            raw = f.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError("truncated window header")
        magic, k, B, step, anchor, nrecords, nwindows = HEADER.unpack(raw)
        if (
            magic != b"GSWIND01"
            or not 1 <= k <= 6
            or not B
            or not step
            or anchor not in (0, 1)
            or not nrecords
        ):
            raise ValueError("invalid window header")
        rowbytes = 32 + 2 * B
        if self.path.stat().st_size != HEADER.size + nwindows * rowbytes:
            raise ValueError("invalid window file length")
        if rowbytes > np.iinfo(np.intp).max or nwindows > np.iinfo(np.intp).max:
            raise ValueError("window file exceeds platform indexing limits")
        # NumPy structured dtype itemsize is limited independently of intp.
        if rowbytes > np.iinfo(np.int32).max:
            raise ValueError("window exceeds NumPy dtype size limit")
        self.k, self.width, self.step, self.anchor = k, B, step, ("left", "right")[anchor]
        self.nrecords, self.nwindows, self.vocab = nrecords, nwindows, 4**k
        dtype = np.dtype(
            [
                ("record", "<u8"),
                ("run_begin", "<u8"),
                ("run_end", "<u8"),
                ("start", "<u8"),
                ("codes", "<u2", (B,)),
            ]
        )
        self.rows = (
            np.memmap(self.path, dtype=dtype, mode="r", offset=HEADER.size, shape=(nwindows,))
            if nwindows
            else np.empty(0, dtype=dtype)
        )

    def batches(self, size=64):
        """Yield borrowed, read-only code views; call again for a second pass."""
        if (
            not isinstance(size, (int, np.integer))
            or isinstance(size, (bool, np.bool_))
            or size <= 0
        ):
            raise ValueError("batch size must be a positive integer")
        for i in range(0, self.nwindows, int(size)):
            yield self.rows["codes"][i : i + int(size)]

    def validate(self, size=1024):
        """Check record ordering, complete observed grids and motif code bounds."""
        if (
            not isinstance(size, (int, np.integer))
            or isinstance(size, (bool, np.bool_))
            or size <= 0
        ):
            raise ValueError("validation batch size must be a positive integer")
        last = None
        last_pos = None
        last_expected = None
        needed = self.width + self.k - 1
        for i in range(0, self.nwindows, int(size)):
            rows = self.rows[i : i + int(size)]
            if np.any(rows["codes"] >= self.vocab):
                raise ValueError("invalid motif code")
            for row in rows:
                rec, a, b, pos = map(
                    int, (row["record"], row["run_begin"], row["run_end"], row["start"])
                )
                if not (0 <= rec < self.nrecords and a <= pos and pos + needed <= b):
                    raise ValueError("invalid window coordinate")
                span = b - a - needed
                first = a + (span % self.step if self.anchor == "right" else 0)
                final = first + (span // self.step) * self.step
                key = (rec, a, b)
                if key != last:
                    if last is not None and (
                        last_pos != last_expected
                        or rec < last[0]
                        or (rec == last[0] and a < last[2])
                    ):
                        raise ValueError("incomplete or out-of-order observed run")
                    if pos != first:
                        raise ValueError("incorrect first window")
                    last = key
                    last_expected = final
                elif pos != last_pos + self.step:
                    raise ValueError("incorrect window stride")
                last_pos = pos
        if last is not None and last_pos != last_expected:
            raise ValueError("incomplete final run")

    def close(self):
        """Release the memory map; borrowed rows must no longer be used."""
        mmap = getattr(self.rows, "_mmap", None)
        if mmap is not None:
            mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@dataclass(frozen=True)
class MotifWindow:
    """A borrowed read-only motif-code view and its DNA base coordinates."""

    start: int
    run_begin: int
    run_end: int
    codes: np.ndarray


def iter_windows(encoded, *, width, step=None, anchor="left"):
    """Yield complete windows within each eligible canonical run.

    ``width`` and ``step`` are in motif starts, equivalent to base steps for
    overlapping k-mer encoding. Default step equals width. ``anchor='right'``
    shifts the grid to end at the final complete window, matching the original
    reverse-complement control. Output is ordered by increasing base start.
    """
    if not isinstance(encoded, EncodedSequence):
        raise TypeError("encoded must be an EncodedSequence")
    width = _integer(width, "width", 1)
    step = width if step is None else _integer(step, "step", 1)
    if anchor not in ("left", "right"):
        raise ValueError("anchor must be 'left' or 'right'")
    for a, b in encoded.runs:
        span = b - a - encoded.k + 1 - width
        if span < 0:
            continue
        first = a + (span % step if anchor == "right" else 0)
        for start in range(first, a + span + 1, step):
            yield MotifWindow(start, a, b, encoded.codes[start : start + width])


def window_batches(sequences, *, width, step=None, anchor="left", batch_size=64):
    """Yield bounded arrays of code windows across encoded records.

    Call with a fresh iterable for another pass. To use with spectral functions
    requiring a repeatable source, supply ``lambda: window_batches(...)`` with
    a fresh record iterator inside the lambda. Windows never bridge records.
    """
    batch_size = _integer(batch_size, "batch_size", 1)
    if isinstance(sequences, EncodedSequence):
        sequences = (sequences,)
    batch = []
    vocab = None
    for encoded in sequences:
        if not isinstance(encoded, EncodedSequence):
            raise TypeError("sequences must contain EncodedSequence objects")
        if vocab is not None and encoded.vocab != vocab:
            raise ValueError("all encoded records must use the same k")
        vocab = encoded.vocab
        for window in iter_windows(encoded, width=width, step=step, anchor=anchor):
            batch.append(window.codes)
            if len(batch) == batch_size:
                yield np.stack(batch)
                batch = []
    if batch:
        yield np.stack(batch)
