"""Spatial power spectra of categorical sequence windows.

A source is a repeatable callable returning an iterable of two-dimensional
integer batches. Windows contain motif codes, rather than raw DNA strings.
The DFT uses a positive exponent and normalization by the total taper energy.
There is no one-sided doubling. Nonlinear motif associations are handled by
:mod:`spectral_genomics.pairs`; their Fourier transform is not a power spectrum.

The numerical definitions are adapted from Louis's manuscript implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft, linalg

__all__ = [
    "SpectralModes",
    "Spectrum",
    "angular_frequencies",
    "array_source",
    "estimate_spectrum",
    "iid_lag_covariances",
    "iid_spectrum",
    "lag_transform",
    "spectral_modes",
    "taper_vector",
    "zero_lag_reference",
]

DEFAULT_BYTES = 256 * 1024**2


def _int(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(x)


def array_source(windows, batch_size=64):
    """Repeatable source for an existing K by B array."""
    a = np.asarray(windows)
    b = _int(batch_size, "batch_size")
    if a.ndim != 2:
        raise ValueError("windows must be two dimensional")
    return lambda: (a[i : i + b] for i in range(0, len(a), b))


def _batches(source, B, V, limit):
    if not callable(source):
        raise TypeError("source must be a repeatable callable returning window batches")
    for a in source():
        a = np.asarray(a)
        if a.ndim != 2 or a.shape[1] != B or a.dtype.kind not in "iu":
            raise ValueError("window batch must contain integer codes and the declared width")
        for i in range(0, len(a), limit):
            b = a[i : i + limit]
            if np.any(b < 0) or np.any(b >= V):
                raise ValueError("invalid motif code")
            yield b.astype(np.intp, copy=False)


def _counts(a, V):
    # np.bincount is compiled; per-row counts are exact for practical windows.
    return np.stack([np.bincount(row, minlength=V) for row in a])


def _global_mean(source, B, V, limit):
    counts = np.zeros(V, dtype=np.uint64)
    K = 0
    for a in _batches(source, B, V, limit):
        K += len(a)
        if K * B > 2**64 - 1:
            raise OverflowError("window occurrence count exceeds uint64")
        counts += np.bincount(a.ravel(), minlength=V).astype(np.uint64)
    if not K:
        raise ValueError("no complete windows")
    return counts.astype(float) / (K * B), K


def _mean_spec(source, B, V, limit, center, mean):
    if center not in ("global", "local"):
        raise ValueError("center must be global or local")
    if center == "local":
        if mean is not None:
            raise ValueError("a supplied mean requires global centering")
        return None, None
    if mean is None:
        return _global_mean(source, B, V, limit)
    if np.iscomplexobj(mean):
        raise ValueError("mean must be real")
    p = np.asarray(mean, dtype=float)
    if p.shape != (V,) or not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum() - 1) > 1e-12:
        raise ValueError("mean must be a normalized probability vector")
    return p / p.sum(), None


def taper_vector(B, taper):
    B = _int(B, "width")
    if isinstance(taper, str):
        if taper == "rectangular":
            h = np.ones(B)
        elif taper == "hann":
            h = np.hanning(B) if B > 1 else np.ones(1)
        else:
            raise ValueError("unknown taper")
    else:
        raw = np.asarray(taper)
        if np.iscomplexobj(raw):
            raise ValueError("taper must be real")
        h = np.array(raw, dtype=float, copy=True)
    if h.shape != (B,) or not np.isfinite(h).all() or not np.isfinite(h @ h) or h @ h <= 0:
        raise ValueError("invalid or zero-energy taper")
    return h


def _bins(B, bins):
    if bins is None:
        return np.arange(B // 2 + 1, dtype=np.intp)
    a = np.asarray(list(bins))
    if (
        a.ndim != 1
        or not a.size
        or a.dtype.kind not in "iu"
        or np.any(a < 0)
        or np.any(a >= B)
        or len(set(map(int, a))) != len(a)
    ):
        raise ValueError("bins must be unique integer DFT indices in [0,B)")
    return a.astype(np.intp)


def angular_frequencies(B, bins):
    """DFT indices j; use +pi for the even-length Nyquist bin."""
    B = _int(B, "width")
    j = _bins(B, bins)
    return 2 * np.pi * np.where(j <= B // 2, j, j - B) / B


@dataclass(frozen=True)
class Spectrum:
    """Window-averaged trace and optional Hermitian cross-spectral matrices.

    ``q`` uses angular frequencies in radians per motif start. ``mean`` is
    absent for local centering. Arrays follow the requested bin order.
    """

    bins: np.ndarray
    q: np.ndarray
    trace: np.ndarray
    matrices: np.ndarray | None  # (F,V,V), only when explicitly requested
    n_windows: int
    center: str
    mean: np.ndarray | None
    taper: np.ndarray
    method: str


def estimate_spectrum(
    source,
    *,
    width,
    vocab,
    bins=None,
    taper="rectangular",
    center="global",
    mean=None,
    matrices=False,
    method="auto",
    batch_size=64,
    max_work_bytes=DEFAULT_BYTES,
    max_matrix_bytes=DEFAULT_BYTES,
):
    """S(q) = sum_b Z_b Z_b^H / (K sum h^2), no one-sided doubling.

    Bins omitted: nonnegative half-grid, including DC and Nyquist if present.
    Request range(B) for full two-sided Parseval. Global mean is pooled over
    the chosen windows (with multiplicity); estimated in a first source pass.
    Local mean is the arithmetic motif frequency in each window. A supplied
    global population mean is allowed for analytical tests. Source must be
    repeatable and unchanged between passes. Default returns trace only.
    The working-memory limit estimates main temporaries (not allocator/BLAS RSS).
    """
    B, V = _int(width, "width"), _int(vocab, "vocab")
    cap = _int(max_work_bytes, "max_work_bytes")
    batch = _int(batch_size, "batch_size")
    outcap = _int(max_matrix_bytes, "max_matrix_bytes")
    j = _bins(B, bins)
    q = angular_frequencies(B, j)
    F = len(j)
    h = taper_vector(B, taper)
    H2 = float(h @ h)
    if method == "auto":
        method = "direct" if F <= 16 else "fft"
    if method not in ("direct", "fft"):
        raise ValueError("method must be auto, direct or fft")
    # Approximate per-window bytes for codes, counts/means, FFT input/output,
    # one selected Z and arithmetic scratch; matrices budget is independent.
    per = 8 * B + 96 * V + (24 * B * V if method == "fft" else 0)
    fixed = 64 * B + (16 * V * V if matrices else 0)  # one matrix product temporary
    if fixed + per > cap:
        raise MemoryError(
            "one window exceeds working-memory limit; select direct bins or reduce B/V"
        )
    limit = min(batch, (cap - fixed) // per)
    if matrices and F * V * V * 16 > outcap:
        raise MemoryError(
            "selected dense cross spectra exceed matrix limit; request fewer bins or trace only"
        )
    p, expected_K = _mean_spec(source, B, V, limit, center, mean)
    accum = np.zeros((F, V, V), dtype=np.complex128) if matrices else None
    power = np.zeros(F)
    K = 0
    # Transform taper once. For direct method build one length-B vector at a
    # time, not an F by B table. Positive exponent = conjugate of rFFT.
    H = fft.fft(h).conj()[j]
    flat_taper = bool(np.all(h == h[0]))
    if flat_taper:
        H[j != 0] = 0.0
    t = np.arange(B)
    for a in _batches(source, B, V, limit):
        n = len(a)
        K += n
        counts = _counts(a, V) if center == "local" or (flat_taper and 0 in j) else None
        means = counts / B if center == "local" else p[None, :]
        constant = np.all(a == a[:, 0, None], axis=1)
        if method == "fft":
            x = np.zeros((n, B, V), dtype=np.float64)
            x[np.arange(n)[:, None], t[None, :], a] = h[None, :]
            xf = fft.rfft(x, axis=1, workers=1)
            del x
        for frequency_index, bin_ in enumerate(j):
            if method == "fft":
                z = xf[:, bin_, :].conj() if bin_ <= B // 2 else xf[:, B - bin_, :].copy()
            else:
                w = h * np.exp(1j * q[frequency_index] * t)
                z = np.stack(
                    [
                        np.bincount(row, weights=w.real, minlength=V)
                        + 1j * np.bincount(row, weights=w.imag, minlength=V)
                        for row in a
                    ]
                )
            hh = H[frequency_index] if method == "fft" or flat_taper else w.sum()
            z -= hh * means
            if flat_taper and bin_ == 0:
                z = (h[0] * B * (counts / B - means)).astype(complex)
            elif flat_taper:
                z[constant] = 0.0
            if center == "local":
                z[constant] = 0.0
            elif np.count_nonzero(p) == 1:
                z[constant & (a[:, 0] == int(np.argmax(p)))] = 0.0
            power[frequency_index] += np.vdot(z, z).real
            if matrices:
                accum[frequency_index] += z.T @ z.conj()
        if method == "fft":
            del xf
    if not K:
        raise ValueError("no complete windows")
    if expected_K is not None and expected_K != K:
        raise ValueError("source changed length between passes")
    den = K * H2
    power /= den
    if matrices:
        accum /= den
    if not np.isfinite(power).all() or (matrices and not np.isfinite(accum).all()):
        raise FloatingPointError("nonfinite spectrum")
    return Spectrum(j, q, power, accum, K, center, p, h, method)


def zero_lag_reference(
    source,
    *,
    width,
    vocab,
    center="global",
    mean=None,
    taper="rectangular",
    batch_size=64,
    max_work_bytes=DEFAULT_BYTES,
):
    """Second moment of the centered indicators with optional taper-square weights.

    Rectangular default gives unweighted C(0) on the selected window population;
    the same taper as the spectrum gives its full-grid Parseval reference.
    A supplied mean need not equal the empirical mean (second moment, not
    necessarily covariance). The caller must use a consistent source/centering.
    """
    B, V = _int(width, "width"), _int(vocab, "vocab")
    cap = _int(max_work_bytes, "max_work_bytes")
    batch = _int(batch_size, "batch_size")
    fixed = 40 * V * V
    per = 8 * B + 96 * V
    if fixed + per > cap:
        raise MemoryError("reference covariance exceeds working-memory limit")
    limit = min(batch, (cap - fixed) // per)
    h = taper_vector(B, taper)
    w = h * h
    H2 = float(w.sum())
    p, expected_K = _mean_spec(source, B, V, limit, center, mean)
    diag = np.zeros(V)
    cov = np.zeros((V, V))
    K = 0
    for a in _batches(source, B, V, limit):
        n = len(a)
        K += n
        if center == "local":
            a = a[~np.all(a == a[:, 0, None], axis=1)]
        if not len(a):
            continue
        mass = np.stack([np.bincount(row, weights=w, minlength=V) for row in a])
        diag += mass.sum(axis=0)
        if center == "local":
            m = _counts(a, V) / B
            cross = mass.T @ m
            cov -= cross
            cov -= cross.T
            cov += H2 * (m.T @ m)
    if not K:
        raise ValueError("no complete windows")
    if expected_K is not None and expected_K != K:
        raise ValueError("source changed length between passes")
    if (
        center == "global"
        and np.count_nonzero(p) == 1
        and np.count_nonzero(diag) == 1
        and np.argmax(p) == np.argmax(diag)
    ):
        return cov
    if center == "global":
        cov -= np.outer(diag, p)
        cov -= np.outer(p, diag)
        cov += K * H2 * np.outer(p, p)
    cov.flat[:: V + 1] += diag
    cov /= K * H2
    return (cov + cov.T) * 0.5


def lag_transform(covariances, q):
    """Diagnostic finite transform of C(0), C(1), ...; not a PSD estimator."""
    if np.iscomplexobj(covariances) or np.ndim(q) != 0 or np.iscomplexobj(q):
        raise ValueError("expected real covariances and a scalar real frequency")
    C = np.asarray(covariances, dtype=float)
    if (
        C.ndim != 3
        or not len(C)
        or C.shape[1] != C.shape[2]
        or not np.isfinite(C).all()
        or not np.isfinite(q)
    ):
        raise ValueError("invalid finite lag sequence or frequency")
    if not np.allclose(C[0], C[0].T, rtol=1e-12, atol=1e-14):
        raise ValueError("C(0) must be symmetric")
    z = C[0].astype(complex)
    for r in range(1, len(C)):
        a = C[r] * np.exp(-1j * q * r)
        z += a + a.conj().T
    return z


def iid_lag_covariances(k, probabilities, *, max_vocab=256):
    """Population C(0)..C(k-1) for overlapping k-mers under IID bases.

    Analytic reference, deliberately limited to small vocabularies by default.
    Motif order is the C base-4 encoding. C(r)=0 for r>=k.
    """
    k = _int(k, "k")
    max_vocab = _int(max_vocab, "max_vocab")
    # Compare exponents before creating an arbitrarily large Python integer.
    if 2 * k >= max_vocab.bit_length():
        raise MemoryError("analytic reference vocabulary too large")
    V = 4**k
    if np.iscomplexobj(probabilities):
        raise ValueError("base probabilities must be real")
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (4,) or not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum() - 1) > 1e-12:
        raise ValueError("base probabilities must be normalized")
    codes = np.arange(V)
    digits = (codes[:, None] // (4 ** np.arange(k - 1, -1, -1))) % 4
    freq = np.prod(p[digits], axis=1)
    base = np.outer(freq, freq)
    out = [np.diag(freq) - base]
    for r in range(1, k):
        compatible = codes[:, None] % (4 ** (k - r)) == codes[None, :] // 4**r
        extra = np.prod(p[digits[:, -r:]], axis=1)
        out.append(compatible * freq[:, None] * extra[None, :] - base)
    return np.asarray(out)


def iid_spectrum(k, probabilities, q, *, taper=None):
    """Population spectrum; optional expected finite-window known-mean spectrum.

    The finite-taper correction multiplies C(r) by sum h[t]h[t+r]/sum h^2.
    It does not describe subtraction of a sample-estimated/local mean.
    """
    c = iid_lag_covariances(k, probabilities)
    if taper is not None:
        h = taper_vector(len(taper), taper)
        den = h @ h
        for r in range(1, len(c)):
            c[r] *= h[:-r] @ h[r:] / den if r < len(h) else 0.0
    return lag_transform(c, q)


@dataclass(frozen=True)
class SpectralModes:
    """Positive spectral modes, reference support, and discarded spectral mass.

    ``scores`` are coefficients in the original motif coordinates. Reference
    whitening never replaces a zero-variance direction with regularization.
    """

    eigenvalues: np.ndarray  # positive, descending; numerical nulls omitted
    scores: np.ndarray  # coefficients in original motif coordinates
    reference_rank: int
    mode_rank: int
    reference_cutoff: float
    mode_cutoff: float
    unsupported_fraction: float
    kind: str

    @property
    def largest(self):
        return (
            float(self.eigenvalues[0]) if self.mode_rank else (0.0 if self.reference_rank else None)
        )


def _tols(rtol, atol):
    rtol, atol = float(rtol), float(atol)
    if not np.isfinite([rtol, atol]).all() or rtol < 0 or rtol >= 1 or atol < 0:
        raise ValueError("tolerances must satisfy 0<=rtol<1 and finite atol>=0")
    return rtol, atol


def _hermitian(a, *, real=False, rtol=1e-10, atol=0.0):
    a = np.asarray(a)
    if a.ndim != 2 or not a.shape[0] or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
        raise ValueError("expected finite nonempty square matrix")
    scale = float(np.max(np.abs(a)))
    tol = atol + rtol * scale
    if np.max(np.abs(a - a.conj().T)) > tol:
        raise ValueError("matrix is not Hermitian")
    a = (a + a.conj().T) * 0.5
    if real:
        if np.max(np.abs(a.imag)) > tol:
            raise ValueError("expected real matrix")
        return a.real.astype(float, copy=False)
    return a.astype(np.complex128, copy=False)


def _psd_eigh(a, rtol, atol):
    v, U = linalg.eigh(a, check_finite=False)
    cut = max(atol, rtol * float(np.max(np.abs(v))))
    if v[0] < -cut:
        raise ValueError("matrix has a negative eigenvalue outside PSD tolerance")
    return v, U, cut


def spectral_modes(
    S, C=None, *, kind="complex", rtol=1e-10, atol=0.0, mode_rtol=1e-10, mode_atol=0.0
):
    """Real envelope (C required) or complex PCA (ordinary or whitened).

    Whitening retains eigenvalues of real C strictly above max(atol,rtol*max|lambda|).
    Return positive modes only; largest=0 if supported spectrum is zero and
    largest=None if C has no supported directions. Report discarded spectral
    Frobenius fraction outside the reference range. For real scores the
    relevant numerator is Re(S). Unsupported spectral mass is not regularized.
    """
    rtol, atol = _tols(rtol, atol)
    mode_rtol, mode_atol = _tols(mode_rtol, mode_atol)
    if kind not in ("real", "complex") or (kind == "real" and C is None):
        raise ValueError("real envelope requires covariance; kind real or complex")
    S = _hermitian(S, rtol=rtol, atol=atol)
    # Validate complex PSD even for the real envelope.
    ss, _, _ = _psd_eigh(S, rtol, atol)
    A = S.real if kind == "real" else S
    V = len(A)
    if C is None:
        rank = V
        cutoff = 0.0
        W = None
        H = A
        loss = 0.0
        inverse_scale = 1.0
    else:
        C = _hermitian(C, real=True, rtol=rtol, atol=atol)
        if C.shape != S.shape:
            raise ValueError("covariance shape mismatch")
        c, U, cutoff = _psd_eigh(C, rtol, atol)
        keep = c > cutoff
        rank = int(keep.sum())
        Q = U[:, keep]
        den = linalg.norm(A, "fro")
        reduced = Q.T @ A @ Q
        # Explicit residual is more stable than subtracting nearly equal norms.
        loss = float(linalg.norm(A - Q @ reduced @ Q.T, "fro") / den) if den else 0.0
        W = Q / np.sqrt(c[keep])
        H = W.T @ A @ W
        inverse_scale = 1.0 / float(c[keep].min()) if rank else 0.0
    if not rank:
        return SpectralModes(
            np.empty(0), np.empty((V, 0), dtype=A.dtype), rank, 0, cutoff, 0.0, loss, kind
        )
    H = (H + H.conj().T) * 0.5
    floor = 8 * np.finfo(float).eps * V * max(0.0, float(ss[-1])) * inverse_scale
    v, U, cut = _psd_eigh(H, mode_rtol, max(mode_atol, floor))
    keep = np.flatnonzero(v > cut)[::-1]
    scores = U[:, keep] if W is None else W @ U[:, keep]
    return SpectralModes(v[keep], scores, rank, len(keep), cutoff, cut, loss, kind)
