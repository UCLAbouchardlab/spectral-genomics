"""Content identities and deterministic streams for independent work units."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash an input without loading it in memory."""
    from ._validation import positive_int

    chunk_size = positive_int(chunk_size, "chunk_size")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(master: int, *keys: str | int) -> int:
    """Derive a uint64 seed from a master seed and ordered, typed JSON keys.

    Work scheduling and Python's randomized hash() do not affect the result.
    This is a new package stream convention; it does not reproduce the distinct
    historical Stage 5/6/9 C and Python RNG streams bit for bit.
    """
    if isinstance(master, bool) or not isinstance(master, int) or master < 0:
        raise ValueError("master must be a nonnegative Python integer")
    if any(isinstance(k, bool) or not isinstance(k, (str, int)) for k in keys):
        raise ValueError("seed keys must be strings or Python integers")
    payload = json.dumps([master, *keys], ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
