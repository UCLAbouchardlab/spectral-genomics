"""Small, hand-checkable scientific contracts across the reusable workflow."""

import hashlib

import numpy as np
import pytest
from spectral_genomics.evaluation import (
    binary_log_loss,
    bootstrap_mean,
    holm_adjust,
    tail_probability,
)
from spectral_genomics.features import FrozenMotifFeatures, motif_histogram
from spectral_genomics.nulls import AlignedCopy, ArchitectureModel
from spectral_genomics.pairs import block_from_counts, estimate
from spectral_genomics.provenance import file_sha256, stable_seed
from spectral_genomics.residuals import compare_residuals
from spectral_genomics.workflows import analyze_repeats


class OnePass:
    """An iterable that rejects accidental second passes or length probing."""

    def __init__(self, records):
        self.records = records
        self.visited = 0
        self.started = False

    def __len__(self):
        raise AssertionError("workflow attempted to materialize the full source")

    def __iter__(self):
        if self.started:
            raise AssertionError("source was consumed twice")
        self.started = True
        for record in self.records:
            self.visited += 1
            yield record


def test_train_then_heldout_stream_preserves_pair_mass_and_repeats_seeded_results():
    positions = (0, 1, 2, 3, 0, 4, 5, 6)
    train = [
        AlignedCopy(sequence, "Alu-test", positions, f"train-{i}")
        for i, sequence in enumerate(["ACGTACGT", "CGTACGTA", "GTACGTAC", "TACGTACG"])
    ]
    training_source = OnePass(train)
    model = ArchitectureModel.fit(training_source, order=2)
    assert training_source.visited == len(train)
    heldout = [
        AlignedCopy("ACGTACGTAC", "Alu-test", (0, 1, 2, 3, 0, 4, 5, 6, 8, 9), "chr19-a"),
        AlignedCopy("TACGATCG", "Alu-test", positions, "chr19-b"),
    ]
    source = OnePass(heldout)
    result = analyze_repeats(source, model=model, k=2, lags=[3, 2], draws=3, seed=117)
    assert source.visited == result.copies == len(heldout)
    assert model.training_copies == len(train)
    expected_mass = sum(
        max(0, len(copy.sequence) - 2 + 1 - lag) for copy in heldout for lag in (2, 3)
    )
    assert int(result.observed_counts.sum()) == expected_mass
    np.testing.assert_array_equal(result.reference_counts.sum(axis=(1, 2)), [expected_mass] * 3)
    repeated = analyze_repeats(iter(heldout), model=model, k=2, lags=[2, 3], draws=3, seed=117)
    np.testing.assert_array_equal(result.observed_counts, repeated.observed_counts)
    np.testing.assert_array_equal(result.reference_counts, repeated.reference_counts)
    np.testing.assert_array_equal(result.residual.association, repeated.residual.association)

    # The expected control is built from pooled counts, then transformed once.
    pooled_reference = estimate(
        block_from_counts(result.reference_counts.sum(axis=0)), symmetric=True
    )
    observed = estimate(block_from_counts(result.observed_counts), symmetric=True)
    np.testing.assert_allclose(
        result.residual.association,
        observed.association - pooled_reference.association,
        equal_nan=True,
    )
    agreement = compare_residuals(result.residual, repeated.residual, rank=2)
    assert agreement.cosine == pytest.approx(1)

    # Evaluation bases do not enter the fitted architectural control; changing
    # them on an identical length/path produces the same seeded simulation.
    copy = heldout[0]
    alternate = AlignedCopy(
        "A" * len(copy.sequence), copy.subfamily, copy.positions, copy.identifier
    )
    assert model.sample(copy, rng=19) == model.sample(alternate, rng=19)


def test_repeat_workflow_rejects_empty_eligibility_and_overlapping_motifs():
    copy = AlignedCopy("ACGT", "test", (1, 2, 3, 4))
    model = ArchitectureModel.fit([copy], order=0)
    with pytest.raises(ValueError, match="eligible"):
        analyze_repeats([], model=model, k=2, lags=[2], draws=2)
    with pytest.raises(ValueError, match="eligible"):
        analyze_repeats([copy], model=model, k=2, lags=[100], draws=2)
    with pytest.raises(ValueError, match="separations"):
        analyze_repeats([copy], model=model, k=2, lags=[1], draws=2)
    with pytest.raises(MemoryError):
        analyze_repeats([copy], model=model, max_matrix_bytes=1)


def test_histograms_exclude_ambiguous_crossings_and_normalize_existing_starts():
    # AA occurs at 0 and 1, AC at 2; N prevents AC/CA bridges to the final AA.
    counts = motif_histogram("AAACNAA", k=2, normalize=False)
    assert int(counts.sum()) == 4
    assert counts[0] == 3  # AA
    assert counts[1] == 1  # AC
    histogram = motif_histogram("AAACNAA", k=2)
    np.testing.assert_array_equal(histogram, counts / 4)
    assert motif_histogram("NN", k=2, normalize=False).sum() == 0
    with pytest.raises(ValueError, match="eligible"):
        motif_histogram("NN", k=2)


def test_frozen_centered_map_transform_preserves_span_and_rejects_unknown_support():
    association = np.full((4, 4), np.nan)
    association[:2, :2] = np.diag([4.0, 2.0])
    support = np.array([True, True, False, False])
    features = FrozenMotifFeatures.from_association(association, support=support, rank=2)
    # Two centered motif points span the one-dimensional contrast A-versus-C.
    expected_projection = np.zeros((4, 4))
    expected_projection[:2, :2] = [[0.5, -0.5], [-0.5, 0.5]]
    np.testing.assert_allclose(
        features.factors @ features.factors.T, expected_projection, atol=1e-14
    )
    first, second = features.transform([[1, 0, 0, 0], [0, 1, 0, 0]])
    np.testing.assert_allclose(first, -second, atol=1e-14)
    np.testing.assert_allclose(features.transform([0.5, 0.5, 0, 0]), 0, atol=1e-14)
    before = features.factors.copy()
    association[:2, :2] = 99
    support[:] = False
    np.testing.assert_array_equal(features.factors, before)
    with pytest.raises(ValueError, match="support"):
        features.transform([0, 0, 1, 0])
    with pytest.raises(ValueError, match="sum"):
        features.transform([1, 1, 0, 0])
    with pytest.raises(ValueError):
        features.factors[0, 0] = 0


def test_group_bootstrap_keeps_groups_intact_and_observations_weighted():
    # Sampling two groups gives only AA, AB, or BB. Their observation-weighted
    # means are 0, 10/3 and 10; a group-weighted AB mean would instead be 5.
    values, groups = [0, 0, 10], ["a", "a", "b"]
    result = bootstrap_mean(values, groups, draws=200, seed=17, batch_size=7)
    repeated = bootstrap_mean(values, groups, draws=200, seed=17, batch_size=31)
    assert result.groups == 2
    assert result.estimate == pytest.approx(10 / 3)
    assert set(result.replicates) == {0.0, 10 / 3, 10.0}
    np.testing.assert_array_equal(result.replicates, repeated.replicates)
    assert result.interval == repeated.interval
    constant = bootstrap_mean([2, 2, 2], ["a", "a", "b"], draws=12)
    assert constant.interval == (2.0, 2.0)


def test_log_loss_mc_ties_and_holm_keep_the_full_prespecified_family():
    np.testing.assert_allclose(binary_log_loss([0, 0.2, 1], [0.5, 0.5, 0.5]), np.log(2))
    assert np.isfinite(binary_log_loss([0, 1], [0, 1])).all()
    assert tail_probability(3, [1, 3, 4]) == 0.75
    assert tail_probability(5, [1, 3, 4]) == 0.25
    assert tail_probability(0, [1, 3, 4]) == 1
    assert np.isnan(tail_probability(1, []))
    assert np.isnan(tail_probability(1, [1, np.nan]))
    np.testing.assert_allclose(
        holm_adjust([0.01, np.nan, 0.04, 0.03]), [0.04, np.nan, 0.09, 0.09], equal_nan=True
    )
    with pytest.raises(ValueError):
        holm_adjust([np.inf])


def test_content_hash_chunk_invariance_and_typed_seed_keys(tmp_path):
    content = b"ACGT\x00" * 31
    path = tmp_path / "input.bin"
    path.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()
    assert file_sha256(path, chunk_size=1) == file_sha256(path, chunk_size=103) == expected
    assert stable_seed(2, "copy", 1) == stable_seed(2, "copy", 1)
    assert stable_seed(2, "copy", 1) != stable_seed(2, "copy", "1")
    assert stable_seed(2, "ab", "c") != stable_seed(2, "a", "bc")
    assert 0 <= stable_seed(2) < 2**64
    for invalid in [-1, True, 2.5]:
        with pytest.raises(ValueError):
            stable_seed(invalid)
