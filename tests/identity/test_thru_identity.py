"""The branch's standing identity test (PL/thru/design.md (e), Identity): with the layer copies' keys absent, and with
``layer_replication`` declared false, every fixture's canonical plan, program and priced record on this branch equal
the paper version's byte for byte, the paper version read with the corrections of ``paper_version_corrections``.

Each fixture is planned, built and priced twice by ``identity_digests.py``, once on the paper version's tree
(``reference_tree.py``: unpacked from this repository's history, its own src, tests and scripts in a subprocess) and
once on this branch (its own, in a subprocess), and the three digests must be equal. The candidate plane's fixture is
priced by W48's pipelined driver, which lives outside this repository: it runs where ``W48_DRIVER_DIR`` names the
driver's folder and skips by name elsewhere.

Run alone: ``pytest -m thru_identity tests/identity`` (the group is out of the default suite, which deselects slow)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from identity_digests import CANDIDATE_FIXTURES, FIXTURES, W48_DRIVER_DIR_VAR, w48_driver
from reference_tree import reference_tree  # noqa: F401  # the session's fixture

pytestmark = [pytest.mark.thru_identity, pytest.mark.slow]

BRANCH = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve().parent / "identity_digests.py"

DIGESTS = ("plan", "program", "priced")


def _start(tree: Path, fixture: str, declare: str, compare: str, cwd: Path, *flags: str) -> subprocess.Popen:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", MPLCONFIGDIR=str(cwd / "mpl"))
    return subprocess.Popen([sys.executable, "-s", "-B", str(SCRIPT), "--tree", str(tree), "--fixture", fixture,
                             "--declare", declare, "--compare", compare, *flags], cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def _read(run: subprocess.Popen, tree: Path) -> dict:
    out, err = run.communicate()
    assert run.returncode == 0, f"the run on {tree} failed ({run.returncode}):\n{err[-4000:]}"
    return json.loads(out.strip().splitlines()[-1])


def _require_driver(fixture: str) -> None:
    """Skip, by name, a candidate fixture whose driver no one named; a named folder without the driver fails."""
    if fixture not in CANDIDATE_FIXTURES:
        return
    driver = w48_driver()
    if driver is None:
        pytest.skip(f"{fixture} is priced by W48's pipelined driver, outside this repository: set "
                    f"{W48_DRIVER_DIR_VAR} to the folder of w48_pipelined.py")
    assert driver.is_file(), f"{W48_DRIVER_DIR_VAR} names no pipelined driver: {driver}"


def _assert_identical(fixture: str, declare: str, tmp_path: Path, reference_tree: Path) -> None:
    _require_driver(fixture)
    reference = _start(reference_tree, fixture, "absent", declare, tmp_path, "--paper-version")
    branch = _start(BRANCH, fixture, declare, declare, tmp_path)
    want, got = _read(reference, reference_tree), _read(branch, BRANCH)
    assert {k: got[k] for k in DIGESTS} == {k: want[k] for k in DIGESTS}, (
        f"{fixture} ({declare}): the branch {got['facts']} differs from the paper version {want['facts']}")


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("fixture", sorted(FIXTURES) + list(CANDIDATE_FIXTURES))
def test_absent_keys_plan_build_and_price_the_paper_version(fixture, tmp_path, reference_tree):
    _assert_identical(fixture, "absent", tmp_path, reference_tree)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("fixture", sorted(FIXTURES) + list(CANDIDATE_FIXTURES))
def test_replication_declared_false_plans_builds_and_prices_the_paper_version(fixture, tmp_path, reference_tree):
    """[thru:k] layer_replication false (declared on every fixture, on C1's pipelined arms, its own echo left out) is
    the absent program."""
    _assert_identical(fixture, "false", tmp_path, reference_tree)
