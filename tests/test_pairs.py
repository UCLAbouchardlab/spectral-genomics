import io
import struct
from itertools import product

import numpy as np
import pytest
from spectral_genomics.pairs import (
    PairFile,
    block_from_counts,
    count_fasta_pairs,
    count_pairs,
    estimate,
    weighted_context,
)
from spectral_genomics.sequence import encode_sequence


def independent(seq, k, lag, runs):
    words = {"".join(m): i for i, m in enumerate(product("ACGT", repeat=k))}
    out = np.zeros((4**k, 4**k), dtype=np.uint64)
    seq = seq.upper()
    for a, b in runs:
        for i in range(a, b - k - lag + 1):
            out[words[seq[i : i + k]], words[seq[i + lag : i + lag + k]]] += 1
    return out


def test_pair_counts_exact_masked_oriented_and_pooled():
    seq = "ACGTACGTNACGTTTACGT"
    for k in (1, 2, 3, 4):
        encoded = encode_sequence(seq, k, include=[(0, 4), (4, len(seq))], exclude=[(11, 12)])
        result = count_pairs(encoded, lags=[0, 1, 4, 8, 100])
        for lag in result.lags:
            expected = independent(seq, k, lag, encoded.runs)
            np.testing.assert_array_equal(result.lag(lag).counts, expected)
            np.testing.assert_array_equal(result.lag(-lag).counts, expected.T)
        pooled = count_pairs([encoded, encoded], lags=[1, 4, 8], pooled=True)
        np.testing.assert_array_equal(pooled.pool().counts, 2 * result.pool([1, 4, 8]).counts)
        assert pooled.nrecords == 2
    # Endpoints alone being valid does not permit bridging the N.
    assert count_pairs("ANAAA", k=1, lags=[2]).lag(2).total == 1


def test_streamed_fasta_pairs_equal_unwrapped_records_across_tiny_chunks():
    records = ["ACGT" * 40 + "NAC", "", "TTACGNACG" * 6, "NN", "ACGT"]
    payload = "".join(f">r{i}\n{seq}\n" for i, seq in enumerate(records))
    for k in (1, 2, 4):
        expected = count_pairs(records, k=k, lags=[0, 1, 3, 8, 100])
        for size in (1, 2, 7, 12, 1000):
            actual = count_fasta_pairs(
                io.StringIO(payload), k=k, lags=expected.lags, chunk_size=size
            )
            assert actual.nrecords == len(records)
            for lag in expected.lags:
                np.testing.assert_array_equal(actual.lag(lag).counts, expected.lag(lag).counts)
        pooled = count_fasta_pairs(
            io.StringIO(payload), k=k, lags=[1, 3, 8], pooled=True, chunk_size=2
        )
        np.testing.assert_array_equal(pooled.pool().counts, expected.pool([1, 3, 8]).counts)


def test_independent_iid_nonoverlap_and_overlap_ensembles():
    for k, lag in [(1, 1), (2, 1), (2, 2), (3, 3)]:
        records = ["".join(m) for m in product("ACGT", repeat=k + lag)]
        result = count_pairs(records, k=k, lags=[lag]).lag(lag)
        estimated = estimate(result)
        assert result.total == 4 ** (k + lag)
        if lag >= k:
            np.testing.assert_array_equal(estimated.covariance, 0)
        else:
            assert np.any(estimated.covariance != 0)


def test_association_pooling_shrinkage_support_and_covariance():
    result = count_pairs("ACG" * 101, k=1, lags=[1, 2, 3])
    direct = estimate(result.pool(), symmetric=True)
    weighted = weighted_context(result, [1, 2, 3], [1, 1, 1])
    np.testing.assert_allclose(direct.joint, weighted.joint)
    np.testing.assert_array_equal(direct.association, direct.association.T)
    np.testing.assert_allclose(direct.covariance.sum(axis=0), 0, atol=1e-15)
    shrunk = estimate(result.pool(), symmetric=True, alpha=result.pool().total)
    np.testing.assert_allclose(shrunk.covariance, direct.covariance / 2, atol=1e-15)
    assert np.isnan(direct.association[3]).all()
    assert np.nanmax(abs(direct.association)) <= 2
    empty = estimate(block_from_counts(np.zeros((4, 4), dtype=np.uint64)))
    assert np.isnan(empty.association).all()


def test_overflow_memory_and_invalid_arguments():
    with pytest.raises(OverflowError):
        block_from_counts(np.array([[2**64 - 1, 1], [0, 0]], dtype=np.uint64))
    with pytest.raises(MemoryError):
        count_pairs("ACGT", k=6, lags=[1, 2], max_matrix_bytes=1)
    for kwargs in [
        dict(k=1, lags=[]),
        dict(k=1, lags=[True]),
        dict(k=1, lags=[1, 1]),
        dict(k=1, lags=[-1]),
        dict(k=1, lags=[0], pooled=True),
    ]:
        with pytest.raises(ValueError):
            count_pairs("ACGT", **kwargs)
    with pytest.raises(ValueError):
        count_pairs([encode_sequence("ACGT", 1), encode_sequence("ACGT", 2)], lags=[1])


def test_original_pair_file_layout_validation_and_handle_release(tmp_path):
    path = tmp_path / "pairs.bin"
    block = count_pairs("ACGTACGT", k=1, lags=[1]).lag(1)
    data = np.r_[np.uint64(block.total), block.left, block.right, block.counts.ravel()].astype(
        "<u8"
    )
    path.write_bytes(
        struct.pack("<8s5Q", b"GSPAIR01", 1, 0, 1, 1, 1) + struct.pack("<Q", 1) + data.tobytes()
    )
    with PairFile(path) as pairs:
        pairs.validate()
        np.testing.assert_array_equal(pairs.lag(1).counts, block.counts)
    path.unlink()
    path.write_bytes(b"not a pair file")
    with pytest.raises(ValueError):
        PairFile(path)
