"""The identity tests' reference: the paper version's own source tree, unpacked from this repository's history."""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
from pathlib import Path

#: The paper version (the patched release), on the history of ``main`` and ``tcad``.
PAPER_VERSION = "4525d4057cf999e9bbae4c96a1821119e9b58dca"
_ROOT = Path(__file__).resolve().parents[2]


def unpack_reference(target: Path, commit: str = PAPER_VERSION) -> Path:
    """``commit``'s src, tests and scripts under ``target`` (once per session, whichever worker comes first)."""
    tree = target / commit[:12]
    if tree.is_dir():
        return tree
    archive = subprocess.run(["git", "-C", str(_ROOT), "archive", commit, "src", "tests", "scripts"],
                             check=True, capture_output=True).stdout
    staging = target / f".{commit[:12]}.{os.getpid()}"
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(staging)
    try:
        staging.rename(tree)
    except OSError:  # another worker placed it first
        assert tree.is_dir(), f"no reference tree at {tree}"
    return tree
