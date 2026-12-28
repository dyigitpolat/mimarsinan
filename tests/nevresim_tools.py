"""What a test that compiles nevresim needs in this environment: the simulator's sources and a C++20 compiler."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Optional

import pytest

from mimarsinan.common.build_utils import find_cpp20_compiler

NEVRESIM_ROOT = Path(__file__).resolve().parents[1] / "nevresim"


@functools.lru_cache(maxsize=None)
def missing_compiler() -> str:
    """Why no C++20 compiler runs here, by the toolchain's own probe (an older g++ is none), or ""."""
    return "" if find_cpp20_compiler()[0] is not None else (
        "no C++20 compiler runs here (find_cpp20_compiler tries clang++-14 to 20, g++-11 to 14 and g++): install one of them")


def missing_sources(root: Optional[Path] = None) -> str:
    """Why nevresim's sources are absent (a checkout without its submodule holds an empty folder), or ""."""
    root = root or NEVRESIM_ROOT
    return "" if (root / "include" / "simulator").is_dir() else (
        f"no nevresim sources in {root}: run git submodule update --init nevresim")


def missing_nevresim() -> str:
    """What this environment lacks to compile nevresim, by name, or ""."""
    return missing_sources() or missing_compiler()


def needs_nevresim() -> pytest.MarkDecorator:
    """The mark that skips a test where nevresim cannot be compiled, naming what is missing."""
    return pytest.mark.skipif(bool(missing_nevresim()), reason=missing_nevresim() or "nevresim compiles here")
