"""Exact sequence-similarity components for excluding linked held-out copies.

Adapted from Louis's Stage 6A/6B grouping rules. Groups connect exact oriented
sequences across subfamilies and sufficiently similar alignment cores within
subfamilies. Connected components are transitive: their most distant members
can differ by more than the requested edge threshold.
"""

from __future__ import annotations

from collections import defaultdict
from numbers import Integral
from typing import Iterable

import numpy as np

__all__ = ["group_copies", "heldout_mask"]


def group_copies(
    sequences: Iterable[str],
    families: Iterable[str],
    cores: Iterable[str],
    *,
    max_differences: int = 8,
) -> np.ndarray:
    """Return exact connected-component labels using the manuscript copy rule.

    Inputs are parallel collections of oriented canonical DNA sequences,
    subfamily names and equal-length alignment core strings. Core gaps (``-``)
    count as characters when measuring Hamming distance. Input DNA and core
    letters are normalized to uppercase. No reverse complementation is done.

    Two copies are linked if their full sequences match exactly, or if they
    share a subfamily and their cores differ at no more than
    ``max_differences`` positions. Labels equal the first input index in each
    component. A pigeonhole search using disjoint core segments generates all
    possible near-neighbor edges, then verifies their complete Hamming distance.
    In the worst case the candidate set can still be quadratic in cohort size.
    """
    if (
        isinstance(max_differences, (bool, np.bool_))
        or not isinstance(max_differences, Integral)
        or max_differences < 0
    ):
        raise ValueError("max_differences must be a nonnegative integer")
    sequence_rows, family_rows, core_rows = list(sequences), list(families), list(cores)
    n = len(sequence_rows)
    if len(family_rows) != n or len(core_rows) != n:
        raise ValueError("sequences, families and cores must have matching lengths")
    if not n:
        return np.empty(0, dtype=np.int64)
    for seq in sequence_rows:
        if not isinstance(seq, str) or not seq or set(seq.upper()) - set("ACGT"):
            raise ValueError("sequences must be nonempty canonical DNA strings")
    for family in family_rows:
        if not isinstance(family, str) or not family:
            raise ValueError("families must be nonempty strings")
    for core in core_rows:
        if not isinstance(core, str) or not core or set(core.upper()) - set("ACGT-"):
            raise ValueError("cores must contain canonical DNA or '-' gap characters")
    length = len(core_rows[0])
    if any(len(core) != length for core in core_rows):
        raise ValueError("all alignment cores must have the same length")
    sequence_rows = [s.upper() for s in sequence_rows]
    core_rows = [s.upper() for s in core_rows]
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a: int, b: int) -> None:
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    full_matches: dict[str, int] = {}
    by_family: dict[str, list[int]] = defaultdict(list)
    for i, (sequence, family) in enumerate(zip(sequence_rows, family_rows)):
        join(i, full_matches.setdefault(sequence, i))
        by_family[family].append(i)
    for indices in by_family.values():
        if max_differences >= length:
            for i in indices[1:]:
                join(indices[0], i)
            continue
        representatives: dict[str, int] = {}
        for i in indices:
            join(i, representatives.setdefault(core_rows[i], i))
        words = list(representatives)
        owners = list(representatives.values())
        chars = [np.frombuffer(word.encode("ascii"), dtype=np.uint8) for word in words]
        cuts = np.linspace(0, length, int(max_differences) + 2, dtype=int)
        buckets: list[dict[str, list[int]]] = [defaultdict(list) for _ in range(len(cuts) - 1)]
        for j, word in enumerate(words):
            candidates: set[int] = set()
            for bucket, left, right in zip(buckets, cuts[:-1], cuts[1:]):
                key = word[left:right]
                candidates.update(bucket[key])
                bucket[key].append(j)
            for candidate in candidates:
                if (
                    find(owners[candidate]) != find(owners[j])
                    and np.count_nonzero(chars[candidate] != chars[j]) <= max_differences
                ):
                    join(owners[candidate], owners[j])
    return np.asarray([find(i) for i in range(n)], dtype=np.int64)


def heldout_mask(groups: Iterable[int], training: Iterable[bool]) -> np.ndarray:
    """Select nontraining copies whose component contains no training copy.

    This removes training-linked groups only. Callers must separately exclude
    links to any other protected cohort and apply their own genomic splits.
    """
    labels = np.asarray(list(groups))
    fit = np.asarray(list(training))
    if labels.ndim != 1 or fit.ndim != 1 or labels.shape != fit.shape:
        raise ValueError("groups and training must be parallel one-dimensional arrays")
    if fit.size and fit.dtype.kind != "b":
        raise ValueError("training must be a boolean mask")
    if labels.size and labels.dtype.kind not in "iu":
        raise ValueError("groups must contain integer labels")
    fit = fit.astype(bool, copy=False)
    return ~fit & ~np.isin(labels, labels[fit])
