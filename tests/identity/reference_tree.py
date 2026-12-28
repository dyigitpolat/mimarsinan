"""The identity tests' reference: the paper version's own source tree, unpacked from this repository's history."""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

#: The paper version (the patched release), on the history of ``main`` and ``tcad``.
PAPER_VERSION = "4525d4057cf999e9bbae4c96a1821119e9b58dca"
_ROOT = Path(__file__).resolve().parents[2]


def unpack_reference(target: Path, commit: str = PAPER_VERSION) -> Path:
    """``commit``'s src, tests and scripts under ``target`` (once per session, whichever worker comes first)."""
    tree = target / commit[:12]
    if tree.is_dir():
        return tree
    archive = subprocess.run(["git", "-C", str(_ROOT), "archive", commit, "src", "tests", "scripts"],
                             capture_output=True)
    if archive.returncode != 0:
        raise RuntimeError(f"the paper version {commit} is not in the history of {_ROOT}: the identity tests need a "
                           f"full clone (git fetch --unshallow)\n{archive.stderr.decode(errors='replace')}")
    staging = target / f".{commit[:12]}.{os.getpid()}"
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(staging)
    try:
        staging.rename(tree)
    except OSError:  # another worker placed it first
        assert tree.is_dir(), f"no reference tree at {tree}"
    return tree


@pytest.fixture(scope="session")
def reference_tree(tmp_path_factory) -> Path:
    """The paper version's tree, shared by the session's workers (never written: the subprocesses write no bytecode)."""
    root = tmp_path_factory.getbasetemp()
    return unpack_reference(root.parent if os.environ.get("PYTEST_XDIST_WORKER") else root)
