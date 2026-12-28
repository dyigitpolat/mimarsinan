"""The declared membrane leak as an integer law, and the points at which its map bends (condition ``kernels``).

The leak maps the membrane that the reset keeps, whatever the threshold. An arithmetic shift by ``k`` is one line
between two neighbouring multiples of ``2 ** k``, and a constant step of ``k`` is one line beside ``-k``, ``0`` and
``k``: a kernel that equals the law at every bend and at the integers beside it equals it on the whole range."""

from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np

from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK, MembraneLeak

#: Bends of one block of the sweep (its three points each fit a few dozen MB).
BLOCK = 1 << 18


def leaked(twice: np.ndarray, leak: Optional[MembraneLeak]) -> np.ndarray:
    """Twice the membrane a step keeps, from twice the membrane after its reset: int64 on the half-unit lattice, where
    the shift is that of the membrane's integer part."""
    if leak is None:
        return twice
    if leak.form == SHIFT_LEAK:
        return twice - 2 * (twice >> (leak.amount + 1))
    return np.sign(twice) * np.maximum(np.abs(twice) - 2 * leak.amount, 0)


def _charges(theta: np.ndarray, start: float, bends: np.ndarray, fired: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per threshold the charges after which the reset keeps each bend, and the integers beside them; ``fired``: the
    bends a spike of the step leaves."""
    at = np.ceil(bends + np.outer(theta, fired - start))
    points = np.concatenate([at - 1, at, at + 1], axis=1)
    return np.repeat(theta, points.shape[1]), points.reshape(-1)


def leak_blocks(theta: np.ndarray, start: float, leak: Optional[MembraneLeak],
                bound: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Blocks of ``(threshold, charge)`` of one step: under every threshold the bends beside zero, with and without a
    spike, then under the first one every further bend of the range ``-bound .. bound``."""
    if leak is None or not len(theta):
        return
    period = 1 << leak.amount if leak.form == SHIFT_LEAK else leak.amount
    near = np.tile(np.array([-period, 0, period], dtype=np.float64), 2)
    yield _charges(theta, start, near, np.repeat([0.0, 1.0], 3))
    if leak.form != SHIFT_LEAK:
        return
    last = int(bound) // period
    for first in range(-last, last + 1, BLOCK):
        bends = np.arange(first, min(first + BLOCK, last + 1), dtype=np.float64) * period
        yield _charges(theta[:1], start, bends, (bends >= 0).astype(np.float64))
