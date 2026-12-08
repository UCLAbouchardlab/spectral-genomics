"""Shared validation for the workflow and prediction layers."""

from __future__ import annotations

import numpy as np


def positive_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def finite_array(value, name: str, *, ndim: int | None = None) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or (ndim is not None and raw.ndim != ndim):
        raise ValueError(
            f"{name} must be a real numeric array"
            + (f" with {ndim} dimensions" if ndim is not None else "")
        )
    array = raw.astype(float)
    if not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} must be nonempty and finite")
    return array
