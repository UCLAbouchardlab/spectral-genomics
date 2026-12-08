"""Cross-layer scientific regression checks."""

import json

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import expit
from spectral_genomics.prediction import BinomialFit, fit_binomial
from spectral_genomics.residuals import pseudo_residuals, residual_association


def test_pseudo_residual_metadata_tracks_all_remaining_simulation_draws():
    draws = np.array(
        [
            [[5, 2], [1, 4]],
            [[3, 1], [3, 5]],
            [[4, 3], [1, 4]],
            [[6, 1], [2, 3]],
        ],
        dtype=np.uint64,
    )
    for i, pseudo in enumerate(pseudo_residuals(draws)):
        expected = residual_association(draws[i], np.delete(draws, i, axis=0))
        assert pseudo.draws == expected.draws == len(draws) - 1
        assert_allclose(pseudo.association, expected.association)
        assert_allclose(pseudo.reference.joint, expected.reference.joint)


def test_fractional_binomial_fit_satisfies_published_score_equations():
    rng = np.random.default_rng(60537)
    features = rng.normal(size=(100, 5)) * [1, 5, 2, 0.3, 1]
    features[:, -1] = 7  # An invariant feature must not produce a slope.
    fractions = expit(features @ np.array([0.4, -0.2, 0.3, 1.2, 0]) - 0.3)
    c = 2.7
    fit = fit_binomial(features, fractions, c=c)
    standardized = (features - fit.mean) / fit.scale
    error = fit.predict_proba(features) - fractions
    # First-order conditions of mean Bernoulli loss + ||beta||^2/(2*C*n),
    # with an unpenalized intercept and no molecule-depth weighting.
    assert_allclose(standardized.T @ error + fit.coefficient / c, 0, atol=2e-5)
    assert_allclose(error.sum(), 0, atol=2e-5)
    assert_allclose(fit.coefficient[-1], 0, atol=1e-12)
    heldout = features[:7] + [1, -2, 0, 3, 0]
    restored = BinomialFit.from_dict(json.loads(json.dumps(fit.to_dict())))
    assert_allclose(restored.predict_proba(heldout), fit.predict_proba(heldout), atol=0)
    assert_allclose(restored.mean, features.mean(axis=0))


def test_periodicity_matches_independent_base_indicator_transform():
    from spectral_genomics.periodicity import periodicity_score
    from spectral_genomics.sequence import encode_sequence
    from spectral_genomics.spectral import taper_vector

    rng = np.random.default_rng(50127)
    sequence = "".join(np.array(list("ACGT"))[rng.integers(4, size=2100)])
    sequence = sequence[:777] + "NNN" + sequence[780:]
    encoded = encode_sequence(sequence, 1, include=[(0, 504), (504, 2100)])
    result = periodicity_score(encoded, batch_size=2)
    width = 252
    starts = [i for a, b in encoded.runs for i in range(a, b - width + 1, width)]
    windows = np.array([encoded.codes[i : i + width] for i in starts])
    indicators = np.eye(4)[windows]
    taper = np.hanning(width)
    assert_allclose(taper_vector(width, "hann"), taper, atol=0)
    centered = (indicators - indicators.mean(axis=1, keepdims=True)) * taper[None, :, None]
    transform = np.exp(2j * np.pi * result.spectrum.bins[:, None] * np.arange(width) / width)
    coefficients = np.einsum("jt,btv->bjv", transform, centered)
    power = np.sum(abs(coefficients) ** 2, axis=(0, 2)) / (len(starts) * (taper @ taper))
    assert_allclose(result.spectrum.trace, power, atol=2e-13)
    assert result.spectrum.n_windows == len(starts)
    for i, target in enumerate(result.target_bins):
        nearby = [target + d for d in (-6, -5, -4, -3, 3, 4, 5, 6)]
        signal = power[np.flatnonzero(result.spectrum.bins == target)[0]]
        background = np.mean(power[np.searchsorted(result.spectrum.bins, nearby)])
        assert_allclose(result.target_power[i], signal, atol=2e-13)
        assert_allclose(result.background_power[i], background, atol=2e-13)
        assert_allclose(result.log_contrast[i], np.log(signal / background), atol=2e-13)


def test_spatial_markov_uses_stationary_law_and_no_pseudocounts():
    from spectral_genomics.periodicity import stationary_fit

    transitions = np.array([[7, 2, 1, 0], [1, 7, 2, 0], [2, 1, 7, 0], [0, 0, 0, 0]])
    initial, matrix = stationary_fit([100, 110, 90, 0], transitions)
    assert_allclose(initial, [1 / 3, 1 / 3, 1 / 3, 0], atol=2e-14)
    assert_allclose(matrix[:3, :3], transitions[:3, :3] / 10)
    assert_allclose(matrix[3], [0, 0, 0, 1])
    assert_allclose(initial @ matrix, initial, atol=2e-14)


def test_local_shuffle_preserves_each_run_global_bin_intersection_and_grid():
    from spectral_genomics.periodicity import resample_spatial
    from spectral_genomics.sequence import encode_sequence
    from spectral_genomics.windows import iter_windows

    rng = np.random.default_rng(60819)
    letters = "".join(np.array(list("ACGT"))[rng.integers(4, size=2600)])
    encoded = encode_sequence(letters, 1, include=[(0, 601), (601, 1300), (1400, 2600)])
    origin, bin_width = 137, 1000
    result = resample_spatial(
        encoded, mode="local_shuffle", seed=12, origin=origin, shuffle_width=bin_width
    )
    repeated = resample_spatial(
        encoded, mode="local_shuffle", seed=12, origin=origin, shuffle_width=bin_width
    )
    assert_allclose(result.codes, repeated.codes)
    assert result.runs == encoded.runs
    for a, b in encoded.runs:
        while a < b:
            end = min(b, a + bin_width - (origin + a) % bin_width)
            assert_allclose(
                np.bincount(result.codes[a:end], minlength=4),
                np.bincount(encoded.codes[a:end], minlength=4),
            )
            a = end
    assert np.all(result.codes[1300:1400] == 65535)
    assert [w.start for w in iter_windows(result, width=252)] == [
        w.start for w in iter_windows(encoded, width=252)
    ]
