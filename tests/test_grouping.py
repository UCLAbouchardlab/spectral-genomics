"""Copy grouping compared to independent exhaustive graph components."""

import numpy as np
import pytest
from spectral_genomics.grouping import group_copies, heldout_mask


def exhaustive(sequences, families, cores, differences):
    edges = np.eye(len(sequences), dtype=bool)
    for i in range(len(sequences)):
        for j in range(i):
            same = sequences[i].upper() == sequences[j].upper()
            near = (
                families[i] == families[j]
                and sum(a != b for a, b in zip(cores[i].upper(), cores[j].upper())) <= differences
            )
            edges[i, j] = edges[j, i] = same or near
    for i in range(len(sequences)):
        edges |= edges[:, i, None] & edges[i, None, :]
    return np.array([np.flatnonzero(row)[0] for row in edges], dtype=np.int64)


@pytest.mark.parametrize("differences", [0, 1, 2, 7, 8, 9])
def test_candidate_search_matches_exhaustive_graph(differences):
    rng = np.random.default_rng(38)
    cores = ["".join(rng.choice(list("ACGT-"), size=8)) for _ in range(55)]
    # Include neighbors differing in multiple disjoint segments and gap states.
    cores.extend(["AAAAAAAA", "AA-AAAAA", "AA-AAA-A", "AA-AAA-A"])
    families = list(rng.choice(["AluY", "AluS", "L1"], size=len(cores)))
    families[-4:] = ["AluY"] * 4
    sequences = ["".join(rng.choice(list("ACGT"), size=12)) for _ in cores]
    sequences[2] = sequences[0]  # Full matches bridge subfamilies.
    families[0], families[2] = "L1", "AluS"
    actual = group_copies(sequences, families, cores, max_differences=differences)
    np.testing.assert_array_equal(actual, exhaustive(sequences, families, cores, differences))


def test_transitive_components_and_first_representative():
    result = group_copies(
        ["ACGT", "CCGT", "GCGT", "TCGT"],
        ["AluY"] * 4,
        ["AAAA", "CAAA", "CCAA", "GGGG"],
        max_differences=1,
    )
    np.testing.assert_array_equal(result, [0, 0, 0, 3])


def test_exact_matches_cross_families_and_core_gaps_count():
    result = group_copies(
        ["acgt", "ACGT", "CCCC", "GGGG"],
        ["AluY", "AluS", "AluY", "AluY"],
        ["AAAA", "TTTT", "A-AA", "A-CA"],
        max_differences=1,
    )
    np.testing.assert_array_equal(result, [0, 0, 0, 0])
    np.testing.assert_array_equal(group_copies([], [], []), np.empty(0, dtype=np.int64))


def test_training_links_excluded_from_heldout():
    groups = np.array([0, 0, 2, 2, 4, 5])
    fit = np.array([True, False, False, False, False, True])
    np.testing.assert_array_equal(
        heldout_mask(groups, fit), [False, False, True, True, True, False]
    )
    assert heldout_mask([], []).size == 0
    with pytest.raises(ValueError, match="boolean"):
        heldout_mask(groups, [1, 0, 0, 0, 0, 1])


def test_grouping_rejects_incompatible_inputs():
    with pytest.raises(ValueError, match="matching lengths"):
        group_copies(["AC"], [], ["AC"])
    with pytest.raises(ValueError, match="same length"):
        group_copies(["AC", "TC"], ["AluY", "AluY"], ["AC", "A"])
    with pytest.raises(ValueError, match="nonnegative integer"):
        group_copies([], [], [], max_differences=True)
    with pytest.raises(ValueError, match="canonical DNA"):
        group_copies(["NN"], ["AluY"], ["AA"])
