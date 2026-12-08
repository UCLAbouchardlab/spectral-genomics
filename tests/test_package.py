"""Distribution-level import contracts, independent of the checkout layout."""

import os
import subprocess
import sys
from importlib.metadata import distribution


def test_plain_import_is_lazy_and_has_no_output_or_side_effects(tmp_path):
    command = (
        "import sys; import spectral_genomics as sg; "
        "assert 'numpy' not in sys.modules; assert 'scipy' not in sys.modules; "
        "assert sg.__version__; from pathlib import Path; assert not list(Path('.').iterdir())"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSTARTUP")}
    result = subprocess.run(
        [sys.executable, "-c", command],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert not result.stdout
    assert not result.stderr


def test_all_public_exports_resolve_without_inputs():
    import spectral_genomics as sg

    for name in sg.__all__:
        assert getattr(sg, name) is not None
    assert not distribution("spectral-genomics").entry_points


def test_all_submodules_import_without_external_data():
    import importlib

    import spectral_genomics as sg

    for name in sg._SUBMODULES:
        assert importlib.import_module(f"spectral_genomics.{name}")


def test_original_source_archive_matches_the_provenance_manifest():
    import hashlib
    import json
    import zipfile
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "provenance/source_manifest.json").read_text(encoding="utf-8"))
    path = root / manifest["source_archive"]["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["source_archive"]["sha256"]
    with zipfile.ZipFile(path) as archive:
        members = {row["path"] for row in manifest["archive_members"]}
        assert set(archive.namelist()) == members
        for row in manifest["archive_members"]:
            data = archive.read(row["path"])
            assert len(data) == row["bytes"]
            assert hashlib.sha256(data).hexdigest() == row["sha256"]
        for paths in manifest["module_sources"].values():
            assert set(paths).issubset(members)
