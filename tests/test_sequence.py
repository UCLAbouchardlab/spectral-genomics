import random
from itertools import product

import numpy as np
import pytest
from spectral_genomics.sequence import (
    INVALID_CODE,
    decode_motif,
    encode_sequence,
    motif_code,
    reverse_complement,
    reverse_complement_code,
)


def reference(sequence, k, include=None, exclude=()):
    sequence = sequence.upper()
    include = [(0, len(sequence))] if include is None and sequence else (include or [])
    excluded = {i for a, b in exclude for i in range(a, b)}
    selected = set()
    runs = []
    for a, b in sorted(include):
        selected.update(i for i in range(a, b) if i not in excluded)
        start = None
        for i in range(a, b + 1):
            good = i < b and i not in excluded and sequence[i] in "ACGT"
            if good and start is None:
                start = i
            elif not good and start is not None:
                runs.append((start, i))
                start = None
    motifs = {"".join(m): i for i, m in enumerate(product("ACGT", repeat=k))}
    codes = [INVALID_CODE] * max(0, len(sequence) - k + 1)
    for a, b in runs:
        for i in range(a, b - k + 1):
            codes[i] = motifs[sequence[i : i + k]]
    return runs, codes, selected


def test_all_motif_codes_round_trip():
    for k in range(1, 7):
        for i, m in enumerate(product("ACGT", repeat=k)):
            motif = "".join(m)
            assert motif_code(motif.lower()) == i
            assert decode_motif(i, k) == motif
            assert reverse_complement_code(i, k) == motif_code(reverse_complement(motif))


def test_random_masks_match_string_reference_and_reversal():
    rng = random.Random(20261125)
    for trial in range(60):
        length = rng.randrange(0, 120)
        seq = "".join(rng.choices("ACGTacgtNRY.-", k=length))
        cuts = sorted(set([0, length] + [rng.randrange(length + 1) for _ in range(5)]))
        include = [(a, b) for a, b in zip(cuts, cuts[1:]) if rng.random() < 0.8]
        exclude = []
        for _ in range(4):
            if length:
                a = rng.randrange(length)
                exclude.append((a, rng.randrange(a + 1, length + 1)))
        k = trial % 6 + 1
        actual = encode_sequence(seq, k, include=include, exclude=exclude)
        runs, codes, selected = reference(seq, k, include, exclude)
        assert actual.runs == tuple(runs)
        np.testing.assert_array_equal(actual.codes, codes)
        assert actual.selected_bases == len(selected)
        assert actual.valid_starts == sum(c != INVALID_CODE for c in codes)
        assert int(actual.eligible.sum()) == sum(b - a for a, b in runs)
        reverse = encode_sequence(
            reverse_complement(seq),
            k,
            include=[(length - b, length - a) for a, b in include],
            exclude=[(length - b, length - a) for a, b in exclude],
        )
        wanted = [
            INVALID_CODE if c == INVALID_CODE else reverse_complement_code(c, k)
            for c in reversed(codes)
        ]
        np.testing.assert_array_equal(reverse.codes, wanted)


def test_include_boundaries_and_missing_semantics():
    encoded = encode_sequence("AAAACCCC", 3, include=[(0, 4), (4, 8)])
    assert encoded.runs == ((0, 4), (4, 8))
    assert encoded.valid_starts == 4
    assert list(encoded.codes) == [0, 0, INVALID_CODE, INVALID_CODE, 21, 21]
    assert encode_sequence("NN.-RYU", 1).valid_starts == 0
    assert encode_sequence("ACTG", 2, include=[]).selected_bases == 0
    with pytest.raises(ValueError):
        encoded.codes[0] = 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(k=0),
        dict(k=7),
        dict(k=True),
        dict(k=1, include=[(0, 3), (2, 4)]),
        dict(k=1, exclude=[(3, 5)]),
        dict(k=1, include=[(-1, 2)]),
        dict(k=1, include=[(False, 2)]),
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        encode_sequence("ACGT", **kwargs)


@pytest.mark.parametrize("seq", ["A C", "A1", "A\x00", "Aé"])
def test_invalid_sequence(seq):
    with pytest.raises(ValueError):
        encode_sequence(seq, 1)
