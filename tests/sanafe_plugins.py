"""The SANA-FE plugins the suite loads: built once per session, before the xdist workers start, never by a worker."""

from __future__ import annotations

import fcntl
import importlib.util
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_sanafe_plugins.py"
BUILD_DIR = REPO_ROOT / "build" / "mimarsinan_sanafe_plugins"
SOURCE_DIR = REPO_ROOT / "src" / "mimarsinan" / "chip_simulation" / "sanafe" / "plugins"
#: Headers the plugins compile from outside their own folder (the timing somas' one timing decision).
SHARED_HEADERS = (REPO_ROOT / "nevresim" / "include" / "simulator" / "compute_policy" / "timing_decision.hpp",)
BUILD_TIMEOUT_S = 600.0
REMEDY = "run python scripts/build_sanafe_plugins.py"


def plugin_libraries() -> list[Path]:
    """One library per plugin source, as the plugins' CMake lists them."""
    return [BUILD_DIR / f"lib{source.stem}.so" for source in sorted(SOURCE_DIR.glob("*.cpp"))]


def have_sanafe_plugins() -> bool:
    return all(library.is_file() for library in plugin_libraries())


def missing_sanafe() -> str:
    """What this environment lacks to simulate on SANA-FE, by name (the package or the built plugins), or ""."""
    if importlib.util.find_spec("sanafe") is None:
        return "the sanafe package is not installed: run make install SANAFE=1"
    absent = [library.name for library in plugin_libraries() if not library.is_file()]
    return f"the SANA-FE plugins {absent} are not built in {BUILD_DIR}: {REMEDY}" if absent else ""


def needs_sanafe() -> pytest.MarkDecorator:
    """The mark that skips a test where SANA-FE cannot run, naming what is missing."""
    return pytest.mark.skipif(bool(missing_sanafe()), reason=missing_sanafe() or "SANA-FE runs here")


def sanafe_plugins_stale() -> bool:
    """Whether a plugin is absent or older than a source it is built from."""
    if not have_sanafe_plugins():
        return True
    sources = [*SOURCE_DIR.glob("*.cpp"), SOURCE_DIR / "CMakeLists.txt", *(h for h in SHARED_HEADERS if h.is_file())]
    return max(p.stat().st_mtime for p in sources) > min(p.stat().st_mtime for p in plugin_libraries())


def build_sanafe_plugins() -> None:
    """Build the whole set through the project's one build entry point."""
    subprocess.run([sys.executable, str(BUILD_SCRIPT)], cwd=REPO_ROOT, check=True, capture_output=True, text=True,
                   timeout=BUILD_TIMEOUT_S)


def build_before_the_workers(config) -> None:
    """Build an absent or stale plugin set in the session's first process, before xdist starts a worker.

    A build during the run replaces libraries other workers are loading. A failed build stops no session: it is a
    warning here, and each test that needs the plugins fails or skips by name. Two sessions of one checkout build in
    turn (a file lock), the second one finding the set current."""
    if hasattr(config, "workerinput") or config.option.collectonly:
        return
    if importlib.util.find_spec("sanafe") is None or shutil.which("cmake") is None or not sanafe_plugins_stale():
        return
    BUILD_DIR.parent.mkdir(parents=True, exist_ok=True)
    with open(BUILD_DIR.parent / ".sanafe_plugins.lock", "w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not sanafe_plugins_stale():
            return
        try:
            build_sanafe_plugins()
        except (subprocess.SubprocessError, OSError) as cause:
            detail = getattr(cause, "stderr", None) or ""
            warnings.warn(f"the SANA-FE plugins were not built ({cause}); {REMEDY}\n{detail[-2000:]}", stacklevel=1)
