"""Reusable spectral methods for repeat DNA.

The source lives in ``core/`` and is installed as ``spectral_genomics``, following
the provenance-aliasing-diagnostics layout. Public objects and modules load on
first access. Importing this package performs no input-data access, model fitting, or
experiment execution. See individual function docstrings for sampling and
coordinate conventions.
"""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version
from typing import Any

try:
    __version__ = version("spectral-genomics")
except PackageNotFoundError:
    __version__ = "0.1.0.dev0"

_ORIGIN = {
    "EncodedSequence": "sequence",
    "encode_sequence": "sequence",
    "motif_code": "sequence",
    "decode_motif": "sequence",
    "reverse_complement": "sequence",
    "iter_fasta": "io",
    "iter_fasta_chunks": "io",
    "iter_windows": "windows",
    "window_batches": "windows",
    "count_pairs": "pairs",
    "count_fasta_pairs": "pairs",
    "estimate": "pairs",
    "block_from_counts": "pairs",
    "spectral_embedding": "geometry",
    "centered_gram": "geometry",
    "gram_alignment": "geometry",
    "estimate_spectrum": "spectral",
    "spectral_modes": "spectral",
    "ArchitectureModel": "nulls",
    "AlignedCopy": "nulls",
    "iter_aligned_copies": "nulls",
    "group_copies": "grouping",
    "heldout_mask": "grouping",
    "residual_association": "residuals",
    "compare_residuals": "residuals",
    "pseudo_residuals": "residuals",
    "motif_histogram": "features",
    "FrozenMotifFeatures": "features",
    "fit_binomial": "prediction",
    "binary_log_loss": "evaluation",
    "bootstrap_mean": "evaluation",
    "tail_probability": "evaluation",
    "holm_adjust": "evaluation",
    "analyze_repeats": "workflows",
    "periodicity_score": "periodicity",
    "resample_spatial": "periodicity",
    "stable_seed": "provenance",
}
_SUBMODULES = frozenset(
    (
        "sequence",
        "io",
        "windows",
        "pairs",
        "geometry",
        "spectral",
        "theory",
        "nulls",
        "residuals",
        "features",
        "prediction",
        "evaluation",
        "workflows",
        "periodicity",
        "provenance",
        "grouping",
    )
)
__all__ = list(_ORIGIN)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        value = importlib.import_module(f".{name}", __name__)
    elif name in _ORIGIN:
        value = getattr(importlib.import_module(f".{_ORIGIN[name]}", __name__), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_ORIGIN) | _SUBMODULES)
