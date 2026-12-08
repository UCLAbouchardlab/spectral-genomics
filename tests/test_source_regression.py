"""Regression against selected numerical definitions in the original archive.

Only explicitly named function/class definitions are compiled from source.
Original imports, module-level file access, experiment main routines, shell
commands and project instructions are never executed by this harness.
"""

from __future__ import annotations

import ast
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import fft, linalg
from spectral_genomics.geometry import spectral_embedding
from spectral_genomics.nulls import AlignedCopy, ArchitectureModel, alignment_path
from spectral_genomics.pairs import block_from_counts, estimate
from spectral_genomics.periodicity import periodicity_score
from spectral_genomics.residuals import compare_residuals, pseudo_residuals, residual_association

ARCHIVE = Path(__file__).resolve().parents[1] / "provenance" / "louis_code.zip"


def definitions(namespace, member, names):
    """Load a strict definition whitelist without running archived top level."""
    with zipfile.ZipFile(ARCHIVE) as archive:
        tree = ast.parse(archive.read(member).decode("utf-8"), filename=member)
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    assert {node.name for node in selected} == set(names), (
        f"missing archived definitions in {member}"
    )
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, member, "exec"), namespace)


@pytest.fixture(scope="module")
def original():
    ns = dict(
        __name__=__name__,
        np=np,
        fft=fft,
        linalg=linalg,
        defaultdict=defaultdict,
        dataclass=dataclass,
        U64_MAX=2**64 - 1,
    )
    definitions(ns, "scripts/stage5a_baseline.py", {"base_codes"})
    definitions(ns, "scripts/stage6b.py", {"path", "fitted", "balanced", "Profiles"})
    definitions(ns, "scripts/stage6c.py", {"triplet_joint", "OrderTwo"})
    definitions(
        ns,
        "scripts/pair_stats.py",
        {"exact_sum", "PairBlock", "block_from_counts", "Estimate", "_estimate", "estimate"},
    )
    definitions(ns, "scripts/spectral.py", {"_tols", "_hermitian"})
    definitions(ns, "scripts/embedding.py", {"Embedding", "_clusters", "spectral_embedding"})
    definitions(ns, "scripts/stage5b_secondary.py", {"centered", "metrics"})
    # Original residuals uses operator() and the just-loaded pair estimator.
    definitions(ns, "scripts/stage6b.py", {"operator", "residuals"})
    return SimpleNamespace(**ns)


def copies():
    rng = np.random.default_rng(19)
    # Leading and internal insertions, deleted consensus positions, plus a
    # wholly unseen evaluation path exercise all original family fallbacks.
    labels = (0, 1, 2, 0, 0, 5, *range(6, 30))
    return [
        AlignedCopy("".join(rng.choice(list("ACGT"), 30)), "AluY" if i % 2 else "AluS", labels)
        for i in range(12)
    ]


@pytest.mark.parametrize("order", [0, 1, 2])
def test_architecture_probabilities_match_original(original, order):
    train = copies()
    old = original.OrderTwo(train)
    new = ArchitectureModel.fit(train, order=order)
    paths = [alignment_path(train[0].positions), np.array([-1, 101, -102, 104, 108])]
    for family in ("AluY", "AluS"):
        for states in paths:
            for state in states:
                np.testing.assert_array_equal(
                    new.probabilities(family, state), old.p(family, state)
                )
            if order >= 1:
                for a, b in zip(states, states[1:]):
                    np.testing.assert_allclose(
                        new.transition(family, a, b),
                        old.transition(family, a, b),
                        atol=1e-12,
                        rtol=1e-12,
                    )
            if order == 2:
                for a, b, c in zip(states, states[1:], states[2:]):
                    np.testing.assert_allclose(
                        new.transition2(family, a, b, c),
                        old.transition2(family, a, b, c),
                        atol=1e-12,
                        rtol=1e-12,
                    )


@pytest.mark.parametrize("symmetric", [False, True])
def test_association_and_signed_geometry_match_original(original, symmetric):
    rng = np.random.default_rng(31)
    counts = rng.integers(0, 30, size=(16, 16), dtype=np.uint64)
    counts[3] = counts[:, 3] = 0
    new = estimate(block_from_counts(counts), symmetric=symmetric)
    old = original.estimate(original.block_from_counts(counts), symmetric=symmetric)
    for name in (
        "joint",
        "left",
        "right",
        "covariance",
        "association",
        "support",
        "expected_counts",
    ):
        np.testing.assert_array_equal(getattr(new, name), getattr(old, name))
    if symmetric:
        support = np.diag(new.support)
        a = spectral_embedding(new.association, support=support, rank=4)
        b = original.spectral_embedding(old.association, support=support, rank=4)
        np.testing.assert_allclose(a.eigenvalues, b.eigenvalues, atol=1e-12)
        np.testing.assert_allclose(a.gram(centered=True), b.gram(centered=True), atol=1e-12)
        np.testing.assert_allclose(a.signed_reconstruction(), b.signed_reconstruction(), atol=1e-12)
        assert a.clusters == b.clusters


def test_residual_pooling_and_comparison_match_original(original):
    rng = np.random.default_rng(62)
    observed = rng.integers(1, 90, size=(16, 16), dtype=np.uint64)
    refs = rng.integers(1, 90, size=(4, 16, 16), dtype=np.uint64)
    old_observed, old_reference, (delta, support), old_pseudo = original.residuals(observed, refs)
    new = residual_association(observed, refs)
    np.testing.assert_allclose(new.observed.association, old_observed.association)
    np.testing.assert_allclose(new.reference.association, old_reference.association)
    np.testing.assert_allclose(new.association, delta)
    np.testing.assert_array_equal(new.support, support)
    for result, (expected, expected_support) in zip(pseudo_residuals(refs), old_pseudo):
        np.testing.assert_allclose(result.association, expected)
        np.testing.assert_array_equal(result.support, expected_support)
        common = support & expected_support
        x, y = [
            original.spectral_embedding(a, support=common, rank=4).coordinates
            for a in (delta, expected)
        ]
        cosine, angles = original.metrics(x, y)
        comparison = compare_residuals(new, result, rank=4)
        np.testing.assert_allclose(comparison.cosine, cosine, atol=1e-12)
        np.testing.assert_allclose(comparison.principal_angles_degrees, np.sort(angles), atol=1e-10)


def test_periodicity_power_and_contrast_match_original():
    width, targets = 252, (84, 24)
    offsets = (-6, -5, -4, -3, 3, 4, 5, 6)
    bins = np.array(sorted({j + d for j in targets for d in (0, *offsets)}))
    taper = np.hanning(width)
    ns = dict(
        __name__=__name__,
        np=np,
        fft=fft,
        B=width,
        TARGETS=targets,
        OFFSETS=offsets,
        BINS=bins,
        H=taper,
        H2=float(taper @ taper),
        HF=fft.rfft(taper)[bins].conj(),
        POSITIONS=np.arange(width),
        BASES=np.arange(4),
    )
    definitions(ns, "scripts/stage5b_primary.py", {"traces", "contrast"})
    rng = np.random.default_rng(9)
    bases = rng.integers(0, 4, size=3 * width + 17, dtype=np.uint8)
    sequence = np.frombuffer(b"ACGT", dtype=np.uint8)[bases].tobytes().decode("ascii")
    power = ns["traces"](bases, np.arange(3) * width)
    expected = ns["contrast"](power)
    actual = periodicity_score(sequence)
    np.testing.assert_allclose(actual.spectrum.trace, power, atol=1e-12)
    np.testing.assert_allclose(actual.target_power, expected[:, 0], atol=1e-12)
    np.testing.assert_allclose(actual.background_power, expected[:, 1], atol=1e-12)
    np.testing.assert_allclose(actual.log_contrast, expected[:, 2], atol=1e-12)
