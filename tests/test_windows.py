import struct

import numpy as np
from spectral_genomics.sequence import encode_sequence, reverse_complement, reverse_complement_code
from spectral_genomics.windows import WindowFile, iter_windows, window_batches


def test_windows_never_cross_runs_and_right_anchor_reverses_left():
    seq = "ACGTTACGTACGNNGTACGTACGTA"
    k, width, step = 3, 4, 3
    encoded = encode_sequence(seq, k, include=[(0, 6), (6, len(seq))])
    actual = list(iter_windows(encoded, width=width, step=step))
    expected = [(a, b, i) for a, b in encoded.runs for i in range(a, b - k - width + 2, step)]
    assert [(w.run_begin, w.run_end, w.start) for w in actual] == expected
    reverse = encode_sequence(
        reverse_complement(seq), k, include=[(len(seq) - 6, len(seq)), (0, len(seq) - 6)]
    )
    observed = list(iter_windows(reverse, width=width, step=step, anchor="right"))
    transformed = sorted(
        (
            len(seq) - w.start - (k + width - 1),
            tuple(reverse_complement_code(int(c), k) for c in w.codes[::-1]),
        )
        for w in actual
    )
    assert [(w.start, tuple(w.codes)) for w in observed] == transformed


def test_batches_match_individual_windows_and_remain_bounded():
    encoded = [encode_sequence("ACGT" * 10, 2), encode_sequence("AAANAAA", 2)]
    batches = list(window_batches(encoded, width=4, step=2, batch_size=3))
    assert all(len(b) <= 3 and b.shape[1] == 4 for b in batches)
    expected = np.stack([w.codes for e in encoded for w in iter_windows(e, width=4, step=2)])
    np.testing.assert_array_equal(np.concatenate(batches), expected)


def test_original_window_file_layout_and_handle_release(tmp_path):
    path = tmp_path / "windows.bin"
    encoded = encode_sequence("ACGTACGT", 2)
    windows = list(iter_windows(encoded, width=3, step=2))
    data = struct.pack("<8s6Q", b"GSWIND01", 2, 3, 2, 0, 1, len(windows))
    for w in windows:
        data += (
            struct.pack("<4Q", 0, w.run_begin, w.run_end, w.start) + w.codes.astype("<u2").tobytes()
        )
    path.write_bytes(data)
    with WindowFile(path) as source:
        source.validate()
        np.testing.assert_array_equal(
            np.concatenate(list(source.batches(2))), np.stack([w.codes for w in windows])
        )
    path.unlink()
