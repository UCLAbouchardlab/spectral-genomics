"""Portable ridge-binomial fits with frozen development preprocessing.

This extracts the per-locus fractional-response likelihood from Stage 8. Feature
design and blocked model selection are caller-owned: fit only on development
data and evaluate frozen fits on separate copies, groups, or chromosomes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ._validation import finite_array, positive_int


@dataclass(frozen=True)
class BinomialFit:
    mean: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray
    intercept: float
    c: float
    gradient_max: float

    def predict_proba(self, features) -> np.ndarray:
        """Return positive-class probabilities using only stored preprocessing."""
        x = finite_array(features, "features", ndim=2)
        if x.shape[1] != len(self.mean):
            raise ValueError("feature count differs from the fitted model")
        return expit(((x - self.mean) / self.scale) @ self.coefficient + self.intercept)

    def to_dict(self) -> dict:
        """JSON-compatible parameters; no executable pickle is needed."""
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coefficient": self.coefficient.tolist(),
            "intercept": self.intercept,
            "c": self.c,
            "gradient_max": self.gradient_max,
        }

    @classmethod
    def from_dict(cls, parameters: dict) -> BinomialFit:
        vectors = [finite_array(parameters[k], k, ndim=1) for k in ("mean", "scale", "coefficient")]
        if len({v.shape for v in vectors}) != 1 or np.any(vectors[1] <= 0):
            raise ValueError("model vectors must have equal shapes and positive scales")
        intercept, c, gradient = (float(parameters[k]) for k in ("intercept", "c", "gradient_max"))
        if not np.isfinite([intercept, c, gradient]).all() or c <= 0 or gradient < 0:
            raise ValueError("invalid fitted model scalars")
        return cls(*vectors, intercept, c, gradient)


def fit_binomial(features, fraction, *, c: float = 1.0, max_iter: int = 1000) -> BinomialFit:
    """Fit standardized features to equally weighted per-locus fractions.

    Minimize mean(log(1+exp(z)) - fraction*z) + ||beta||^2/(2*C*n).
    The intercept is unpenalized. Fractions may be Bernoulli labels or positive
    molecule counts divided by callable molecule counts. Both classes must be
    represented to keep the unpenalized intercept finite. No held-out values
    participate in scaling. ``c`` is fixed by the caller before held-out scoring.
    """
    x, y = finite_array(features, "features", ndim=2), finite_array(fraction, "fraction", ndim=1)
    if len(x) != len(y) or np.any((y < 0) | (y > 1)) or not 0 < y.mean() < 1:
        raise ValueError("fractions must match rows, lie in [0, 1], and include both outcomes")
    if not np.isfinite(c) or c <= 0:
        raise ValueError("c must be positive and finite")
    max_iter = positive_int(max_iter, "max_iter")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    z = (x - mean) / scale
    ridge = 1 / (float(c) * len(x))

    def objective(parameters):
        beta, intercept = parameters[:-1], parameters[-1]
        logits = z @ beta + intercept
        loss = np.mean(np.logaddexp(0, logits) - y * logits) + 0.5 * ridge * (beta @ beta)
        error = (expit(logits) - y) / len(x)
        return loss, np.r_[z.T @ error + ridge * beta, error.sum()]

    start = np.r_[np.zeros(x.shape[1]), np.log(y.mean() / (1 - y.mean()))]
    result = minimize(
        objective,
        start,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "gtol": 2e-9, "ftol": 5e-15, "maxls": 50},
    )
    gradient = float(np.max(np.abs(result.jac)))
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all() or gradient > 2e-6:
        raise RuntimeError(
            f"binomial fit did not converge: {result.message}; gradient={gradient:g}"
        )
    return BinomialFit(mean, scale, result.x[:-1], float(result.x[-1]), float(c), gradient)
