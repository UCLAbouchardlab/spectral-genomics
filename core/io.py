"""Portable, bounded-memory FASTA input and zero-based BED intervals."""

from __future__ import annotations

import gzip
import io
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .sequence import _integer


@dataclass(frozen=True)
class FastaRecord:
    """A FASTA identifier and its unwrapped sequence."""

    name: str
    sequence: str


@dataclass(frozen=True)
class FastaChunk:
    """At most chunk_size bases from one record, with its base start offset.

    Every record emits a chunk at start zero, including empty records. Chunks
    do not overlap. No sequence can cross a record boundary.
    """

    name: str
    sequence: str
    start: int


@contextmanager
def _text_source(source):
    if isinstance(source, (str, Path)):
        with Path(source).open("rb") as raw:
            compressed = raw.read(2) == b"\x1f\x8b"
            raw.seek(0)
            if compressed:
                with gzip.GzipFile(fileobj=raw, mode="rb") as uncompressed:
                    with io.TextIOWrapper(uncompressed, encoding="utf-8", newline=None) as text:
                        yield text
            else:
                with io.TextIOWrapper(raw, encoding="utf-8", newline=None) as text:
                    yield text
    elif hasattr(source, "read"):
        yield source
    else:
        raise TypeError("source must be a path or readable text stream")


def iter_fasta_chunks(source, *, chunk_size=1024 * 1024):
    """Yield bounded unwrapped FASTA chunks from a path or open text stream.

    Gzip is detected from path contents, irrespective of filename extension.
    Wrapped lines and spaces/tabs do not affect base coordinates. Canonical
    bases are case-preserved, other ASCII letters and ``-.`` remain ambiguous.
    Invalid bytes, duplicate identifiers and sequence before a header raise
    ``ValueError``. The caller retains ownership of supplied streams.

    The reader uses bounded reads even for an unwrapped chromosome-sized line.
    Duplicate-identifier bookkeeping grows with record count and identifier
    lengths; emitted sequence chunks contain at most ``chunk_size`` bases.
    A late parse/decompression
    error can follow earlier yields, so exhaust the iterator before accepting
    its output as a complete successful read.
    """
    chunk_size = _integer(chunk_size, "chunk_size", 1)
    name = ""
    have_record = False
    in_header = False
    header_done = False
    line_start = True
    buffer = ""
    offset = 0
    seen = set()
    with _text_source(source) as stream:
        while True:
            block = stream.read(min(chunk_size, 65536))
            if not isinstance(block, str):
                raise TypeError("FASTA streams must be opened in text mode")
            if not block:
                break
            for fragment in re.findall(r"[^\r\n]+|[\r\n]+", block):
                if fragment[0] in "\r\n":
                    if in_header:
                        if not name:
                            raise ValueError("FASTA header has no identifier")
                        if name in seen:
                            raise ValueError(f"duplicate FASTA identifier: {name}")
                        seen.add(name)
                    in_header = False
                    line_start = True
                    continue
                if line_start and fragment.startswith(">"):
                    if have_record:
                        if buffer or offset == 0:
                            yield FastaChunk(name, buffer, offset)
                    name = ""
                    buffer = ""
                    offset = 0
                    have_record = True
                    in_header = True
                    header_done = False
                    fragment = fragment[1:]
                line_start = False
                if in_header:
                    for char in fragment:
                        if char in " \t":
                            if name:
                                header_done = True
                        elif ord(char) < 32 or ord(char) == 127:
                            raise ValueError("control character in FASTA header")
                        elif not header_done:
                            if ord(char) > 126:
                                raise ValueError("FASTA identifier must be printable ASCII")
                            name += char
                    continue
                sequence = fragment.replace(" ", "").replace("\t", "")
                if not sequence:
                    continue
                if not have_record:
                    raise ValueError("sequence data before first FASTA header")
                if re.search(r"[^A-Za-z.\-]", sequence):
                    raise ValueError(f"invalid FASTA sequence character in {name}")
                buffer += sequence
                while len(buffer) >= chunk_size:
                    yield FastaChunk(name, buffer[:chunk_size], offset)
                    offset += chunk_size
                    buffer = buffer[chunk_size:]
        if not have_record:
            raise ValueError("FASTA contains no records")
        if in_header:
            if not name:
                raise ValueError("FASTA header has no identifier")
            if name in seen:
                raise ValueError(f"duplicate FASTA identifier: {name}")
        if buffer or offset == 0:
            yield FastaChunk(name, buffer, offset)


def iter_fasta(source):
    """Yield unwrapped FASTA records, holding one complete record in memory.

    Use :func:`iter_fasta_chunks` when individual records are chromosome-sized.
    """
    parts = []
    name = None
    for chunk in iter_fasta_chunks(source):
        if chunk.start == 0:
            if name is not None:
                yield FastaRecord(name, "".join(parts))
            name, parts = chunk.name, []
        parts.append(chunk.sequence)
    if name is not None:
        yield FastaRecord(name, "".join(parts))


def read_bed(source, *, disjoint=False):
    """Read the first three BED columns into sorted per-record intervals.

    Blank lines and ``#`` comments are ignored. Coordinates must be nonnegative
    integers with start < end. ``disjoint=True`` validates include masks while
    preserving adjacent intervals. Bounds against actual record lengths are
    checked by :func:`spectral_genomics.sequence.encode_sequence`.
    """
    rows = {}
    with _text_source(source) as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if len(fields) < 3 or any(not x.isascii() or not x.isdecimal() for x in fields[1:3]):
                raise ValueError(f"invalid BED coordinates on line {number}")
            name, a, b = fields[0], int(fields[1]), int(fields[2])
            if any(not 33 <= ord(c) <= 126 for c in name) or not a < b:
                raise ValueError(f"invalid BED row on line {number}")
            rows.setdefault(name, []).append((a, b))
    for name, intervals in rows.items():
        intervals.sort()
        if disjoint and any(b > c for (_, b), (c, _) in zip(intervals, intervals[1:])):
            raise ValueError(f"overlapping include intervals for {name}")
        rows[name] = tuple(intervals)
    return rows
