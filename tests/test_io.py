import gzip
import io

import pytest
from spectral_genomics.io import iter_fasta, iter_fasta_chunks, read_bed


def test_wrapping_gzip_detection_empty_records_and_bounded_chunks(tmp_path):
    payload = ">a description\r\nac G\tT\rN.-\n>empty\n>b\nA"
    # Explicit CR-only wrapping is normalized for file inputs.
    path = tmp_path / "compressed_without_extension"
    path.write_bytes(gzip.compress(payload.encode()))
    records = list(iter_fasta(path))
    assert [(r.name, r.sequence) for r in records] == [("a", "acGTN.-"), ("empty", ""), ("b", "A")]
    for size in (1, 2, 3, 7, 1024):
        chunks = list(iter_fasta_chunks(path, chunk_size=size))
        assert all(len(c.sequence) <= size for c in chunks)
        assert [(c.name, c.start) for c in chunks if c.start == 0] == [
            ("a", 0),
            ("empty", 0),
            ("b", 0),
        ]
        assert "".join(c.sequence for c in chunks if c.name == "a") == "acGTN.-"


def test_bounded_read_on_one_unwrapped_line():
    class Bounded(io.StringIO):
        def read(self, n=-1):
            assert 0 < n <= 11
            return super().read(n)

    source = Bounded(">chromosome\n" + "ACGT" * 100 + "\n")
    chunks = list(iter_fasta_chunks(source, chunk_size=11))
    assert "".join(c.sequence for c in chunks) == "ACGT" * 100
    assert not source.closed


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "ACGT\n",
        ">\nA",
        ">  \t",
        ">a\nAC1",
        ">a\nA\x00T",
        ">a\nA>G",
        ">a\nA\n>a\nT",
        ">é\nA",
        ">a\nA\vT",
    ],
)
def test_invalid_fasta(payload):
    with pytest.raises(ValueError):
        list(iter_fasta_chunks(io.StringIO(payload), chunk_size=2))


def test_corrupt_gzip_rejected(tmp_path):
    path = tmp_path / "truncated.fa"
    path.write_bytes(gzip.compress(b">x\nACGT\n")[:-5])
    with pytest.raises((EOFError, OSError)):
        list(iter_fasta_chunks(path))


def test_bed_sorted_boundaries_and_exclusions():
    text = "# mask\nx\t4\t8 extra\nx\t0\t4\n"
    assert read_bed(io.StringIO(text), disjoint=True) == {"x": ((0, 4), (4, 8))}
    overlapping = "x 1 4\nx 2 3\n"
    assert read_bed(io.StringIO(overlapping)) == {"x": ((1, 4), (2, 3))}
    with pytest.raises(ValueError):
        read_bed(io.StringIO(overlapping), disjoint=True)
    for bad in ["x -1 2", "x 2 2", "x 2", "x 0 1x"]:
        with pytest.raises(ValueError):
            read_bed(io.StringIO(bad))
