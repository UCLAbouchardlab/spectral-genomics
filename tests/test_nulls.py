"""Scientific identities for alignment-aware architecture controls."""

import gzip
import json

import numpy as np
import pytest
from spectral_genomics.nulls import (
    AlignedCopy,
    ArchitectureModel,
    alignment_path,
    balanced_joint,
    iter_aligned_copies,
    triplet_joint,
)


def training_copies():
    labels = (0, 1, 2, 0, 0, 5, 6, 8, 9)
    return [
        AlignedCopy("ACGTACGTA", "AluY", labels),
        AlignedCopy("TGCAATCGG", "AluY", labels),
        AlignedCopy("GGCTCGATC", "AluY", labels),
    ]


@pytest.mark.parametrize("compressed", [False, True])
def test_jsonl_reader_accepts_original_metadata_without_filtering(tmp_path, compressed):
    path = tmp_path / ("copies.jsonl.gz" if compressed else "copies.jsonl")
    records = [
        dict(
            sequence=c.sequence,
            subfamily=c.subfamily,
            positions=c.positions,
            identifier=str(i),
            strand="-",
            start=0,
            end=9,
            core="A" * 200,
            block=0,
            partition="validation",
        )
        for i, c in enumerate(training_copies())
    ]
    opener = gzip.open if compressed else open
    with opener(path, "wt", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    copies = list(iter_aligned_copies(path))
    assert len(copies) == len(records)
    assert [c.identifier for c in copies] == ["0", "1", "2"]
    assert copies[0].positions == training_copies()[0].positions


def test_jsonl_reader_identifies_invalid_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    record = dict(sequence="AC", subfamily="AluY", positions=[1, 2])
    path.write_text(json.dumps(record) + "\n\n", encoding="utf-8")
    reader = iter_aligned_copies(path)
    assert next(reader).sequence == "AC"
    with pytest.raises(ValueError, match=r"bad\.jsonl:2:"):
        next(reader)


def test_insertion_and_deletion_states():
    assert alignment_path((0, 1, 2, 0, 0, 4, 6)).tolist() == [-1, 1, 2, -3, -3, 4, 6]
    assert alignment_path(()).size == 0
    with pytest.raises(ValueError, match="strictly increasing"):
        AlignedCopy("ACG", "AluY", (1, 3, 2))
    with pytest.raises(ValueError, match="only A"):
        AlignedCopy("ACN", "AluY", (1, 2, 3))
    with pytest.raises(ValueError, match="one consensus"):
        AlignedCopy("ACG", "AluY", (1, 2))


def test_joint_balancing_preserves_marginals_and_odds():
    p = np.array([0.2, 0.3, 0.1, 0.4])
    q = np.array([0.3, 0.2, 0.4, 0.1])
    raw = np.arange(1, 17).reshape(4, 4) + 2 * np.eye(4)
    joint = balanced_joint(raw, p, q)
    np.testing.assert_allclose(joint.sum(axis=1), p, atol=1e-10, rtol=0)
    np.testing.assert_allclose(joint.sum(axis=0), q, atol=1e-10, rtol=0)

    def ratios(a):
        return a * a[0, 0] / (a[:, 0, None] * a[0])

    np.testing.assert_allclose(ratios(joint), ratios(raw), atol=1e-12)
    with pytest.raises(ValueError, match="strictly positive"):
        balanced_joint(np.zeros((4, 4)), p, q)


def test_triplet_preserves_both_adjacent_joints_and_slice_odds():
    rng = np.random.default_rng(17)
    ab = rng.uniform(1, 9, size=(4, 4))
    ab /= ab.sum()
    bc = rng.uniform(1, 9, size=(4, 4))
    bc *= ab.sum(axis=0)[:, None] / bc.sum(axis=1)[:, None]
    raw = rng.uniform(1, 9, size=(4, 4, 4))
    triplet = triplet_joint(raw, ab, bc)
    np.testing.assert_allclose(triplet.sum(axis=2), ab, atol=1e-10, rtol=0)
    np.testing.assert_allclose(triplet.sum(axis=0), bc, atol=1e-10, rtol=0)
    for b in range(4):

        def ratios(a):
            return a * a[0, 0] / (a[:, 0, None] * a[0])

        np.testing.assert_allclose(ratios(triplet[:, b]), ratios(raw[:, b]), atol=1e-12)


def test_all_orders_propagate_same_base_and_adjacent_laws():
    copies = training_copies()
    models = [ArchitectureModel.fit(iter(copies), order=order) for order in (0, 1, 2)]
    keys = alignment_path(copies[0].positions)
    for key in keys:
        for model in models[1:]:
            np.testing.assert_array_equal(
                model.probabilities("AluY", key), models[0].probabilities("AluY", key)
            )
    first = models[2].probabilities("AluY", keys[0])
    for left, right in zip(keys, keys[1:]):
        transition = models[2].transition("AluY", left, right)
        np.testing.assert_allclose(
            first @ transition, models[2].probabilities("AluY", right), atol=1e-10
        )
        first = first @ transition
    pair_law = models[2].probabilities("AluY", keys[0])[:, None] * models[2].transition(
        "AluY", keys[0], keys[1]
    )
    for a, b, c in zip(keys, keys[1:], keys[2:]):
        pair_law = np.einsum("ab,abc->bc", pair_law, models[2].transition2("AluY", a, b, c))
        expected = models[1].probabilities("AluY", b)[:, None] * models[1].transition("AluY", b, c)
        np.testing.assert_allclose(pair_law, expected, atol=2e-10, rtol=0)


def test_pseudocounts_and_unseen_state_fallback_use_training_only():
    model = ArchitectureModel.fit(
        [
            AlignedCopy("AAC", "AluY", (1, 2, 4)),
            AlignedCopy("GTC", "AluY", (1, 2, 4)),
        ]
    )
    np.testing.assert_allclose(model.probabilities("AluY", 1), np.array([2, 1, 2, 1]) / 6)
    np.testing.assert_allclose(model.probabilities("AluY", 99), np.array([3, 3, 2, 2]) / 10)
    mutated = model.probabilities("AluY", 1)
    mutated[:] = 0
    np.testing.assert_allclose(model.probabilities("AluY", 1), np.array([2, 1, 2, 1]) / 6)
    with pytest.raises(ValueError, match="not present in training"):
        model.sample(AlignedCopy("AAA", "AluS", (1, 2, 4)), rng=3)
    with pytest.raises(ValueError, match="at least one"):
        ArchitectureModel.fit([])
    with pytest.raises(ValueError, match="map insertion labels"):
        model.probabilities("AluY", 0)
    with pytest.raises(ValueError, match="nonzero integers"):
        model.transition("AluY", 1.5, 2)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_sampling_is_reproducible_and_uses_only_heldout_path(order):
    model = ArchitectureModel.fit(training_copies(), order=order)
    first = AlignedCopy("AAAAAAAAA", "AluY", training_copies()[0].positions)
    second = AlignedCopy("TTTTTTTTT", "AluY", first.positions)
    assert model.sample(first, rng=193) == model.sample(second, rng=193)
    draws = list(model.sample_many([first, second], rng=193))
    assert draws == list(model.sample_many([first, second], rng=193))
    assert all(len(s) == len(first.sequence) and set(s) <= set("ACGT") for s in draws)
    # Single-base and two-base records are valid even under an order-two model.
    for length in (1, 2):
        copy = AlignedCopy("A" * length, "AluY", tuple(range(1, length + 1)))
        assert len(model.sample(copy, rng=1)) == length
