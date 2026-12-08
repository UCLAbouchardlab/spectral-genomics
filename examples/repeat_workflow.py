"""Importable example using explicit development/evaluation copy collections.

Install with ``python -m pip install -e .`` before importing this module.
Nothing runs on import; real inputs must already be oriented and aligned.
"""

from spectral_genomics import ArchitectureModel, analyze_repeats, compare_residuals


def compare_chromosomes(training_copies, chromosome_a, chromosome_b, *, seed=2026):
    """Caller excludes near-duplicate training groups from both chromosomes."""
    model = ArchitectureModel.fit(training_copies, order=2)
    first = analyze_repeats(chromosome_a, model=model, k=3, draws=12, seed=seed)
    second = analyze_repeats(chromosome_b, model=model, k=3, draws=12, seed=seed + 1)
    return first, second, compare_residuals(first.residual, second.residual, rank=4)
