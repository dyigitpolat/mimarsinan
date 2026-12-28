"""The integer codes a flattened program holds: one column per core output and per host value read on an entry grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

#: Column 0 holds code 0: what an axon without a source reads.
ZERO_COLUMN = 0


@dataclass(frozen=True)
class EntryRead:
    """Host values of one node read onto a core's input grid: the node's positions, and the code columns they fill."""

    level: int
    node: int
    positions: np.ndarray
    columns: np.ndarray
    step: float
    offset: float
    #: The boundary grid that snaps them; None where the value already lies on the reader's grid.
    grid: Optional[Any]


class CodeColumns:
    """The columns of a program with their grid (a value is ``code * step - offset``) and code range."""

    def __init__(self) -> None:
        self._held = np.zeros((5, 1024))
        self.count = 0
        self.append(np.array([np.inf]), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1))

    def append(self, step: np.ndarray, offset: np.ndarray, low: np.ndarray, high: np.ndarray,
               level: np.ndarray) -> int:
        """Add columns; the index of the first."""
        base, end = self.count, self.count + len(step)
        if end > self._held.shape[1]:
            self._held = np.concatenate([self._held, np.zeros((5, max(end, self._held.shape[1])))], axis=1)
        self._held[:, base:end] = np.stack([step, offset, low, high, level])
        self.count = end
        return base

    def grid_of(self, columns: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._held[0][columns], self._held[1][columns]

    def largest_code(self, columns: np.ndarray, zero: Optional[np.ndarray] = None) -> float:
        """The largest |code| any of ``columns`` can hold, or the largest |code - zero|."""
        held = self._held[2:4][:, columns]
        return float(np.abs(held if zero is None else held - zero).max(initial=0.0))

    def zero_codes(self) -> np.ndarray:
        """Per column, the whole code nearest to value 0 on its grid (0 where the grid has no offset)."""
        step, offset = self._held[0][: self.count], self._held[1][: self.count]
        return np.rint(np.divide(offset, step, out=np.zeros(self.count), where=offset != 0))

    def level_of(self, columns: np.ndarray) -> int:
        return int(self._held[4][columns].max(initial=0.0))


class EntryColumns:
    """The code columns of host values, one per (node, position, entry grid), shared by every core that reads it."""

    def __init__(self, columns: CodeColumns) -> None:
        self._columns = columns
        self._at: Dict[Tuple[int, Any, float, float], np.ndarray] = {}
        self._reads: Dict[Tuple[Any, ...], List[Tuple[np.ndarray, np.ndarray]]] = {}

    def of(self, node: int, positions: np.ndarray, *, level: int, grid: Any, step: float, offset: float) -> np.ndarray:
        """The columns holding ``node``'s values at ``positions`` on the grid, added on first use."""
        key = (int(node), grid, float(step), float(offset))
        at = self._at.get(key, np.zeros(0, dtype=np.int64))
        need = int(positions.max(initial=-1)) + 1
        if need > len(at):
            at = np.concatenate([at, np.full(need - len(at), -1, dtype=np.int64)])
        fresh = np.unique(positions[at[positions] < 0])
        if len(fresh):
            low, high = (-np.inf, np.inf) if grid is None else grid.code_range
            ones = np.ones(len(fresh))
            base = self._columns.append(ones * step, ones * offset, ones * low, ones * high, ones * level)
            at[fresh] = np.arange(base, base + len(fresh))
            self._reads.setdefault((int(level), *key), []).append((fresh, at[fresh]))
        self._at[key] = at
        return at[positions]

    def merged(self) -> List[EntryRead]:
        """One read per node and grid."""
        return [EntryRead(level, node, np.concatenate([p for p, _ in parts]), np.concatenate([c for _, c in parts]),
                          step, offset, grid)
                for (level, node, grid, step, offset), parts in self._reads.items()]
