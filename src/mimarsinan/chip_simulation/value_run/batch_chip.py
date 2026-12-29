"""The state of one chip over a batch (``batch_execution``): the cells of its cores, the values in its on-chip buffer and
the values that wait in its store. Every access that the stated schedule would not serve refuses by name."""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.crossbar_utilization import CoreOccupancy
from mimarsinan.mapping.packing.residency_tiles import expand_to_tiles

Key = Tuple[int, int, int]  # a run, an input slot and a node


class BatchRunError(ToolchainRefusal, RuntimeError):
    """A batch that the chip cannot run in the order and with the writes and transfers that its program states."""


def layout_tiles(cores: Any) -> Tuple[List[np.ndarray], List[int]]:
    """The used cells of every tile of a load's cores (rows by columns), and the first tile of each core, with the count
    of the tiles at the end."""
    tiles: List[np.ndarray] = []
    first = [0]
    for core in cores:
        used = CoreOccupancy.from_hard_core(core)
        members = tuple(int(a) for a in getattr(core, "fused_component_axons", None) or ()) or (used.axons_physical,)
        kinds = tuple((a, used.neurons_physical) for a in members)
        extents = expand_to_tiles([(used.cells_used, (used.axons_used, used.neurons_used), kinds)], ())[2]
        matrix, row = np.asarray(core.get_core_matrix()), 0
        for rows, (height, width) in zip(members, extents or ()):
            tiles.append(np.array(matrix[row:row + height, :width]))
            row += rows
        first.append(len(tiles))
    return tiles, first


class Cells:
    """The weights in the cells of every core. A cell that is being written holds no number until its interval ends, and
    one interval writes a core for one tile only, since the order of its work is open."""

    def __init__(self) -> None:
        self._held: Dict[int, np.ndarray] = {}
        self._tile: Dict[int, Tuple[int, int]] = {}  # per core, the tile written last
        self._written: Dict[Tuple[int, int], int] = {}  # per tile of a load, the bytes written so far
        self._pending: Dict[int, List[Tuple[slice, np.ndarray]]] = {}
        self._read: Dict[int, Tuple[int, int]] = {}  # per core, the tile it was last found to hold in full

    def write(self, core: int, tile: Tuple[int, int], weights: np.ndarray, size: int, total: int) -> None:
        """Write the next ``size`` of a tile's ``total`` bytes in the running interval, row by row."""
        if core in self._pending and self._tile[core] != tile:
            raise BatchRunError(f"core {core} is written for tile {tile[1]} of load {tile[0]} and for tile "
                                f"{self._tile[core][1]} of load {self._tile[core][0]} in one interval")
        flat = weights.reshape(-1)
        sent = self._written.get(tile, 0)
        done, end = (min(flat.size, flat.size * n // total) for n in (sent, sent + size))
        if self._tile.get(core) != tile:  # the cells that this tile has not written keep what they held
            fresh, held = np.full(flat.size, np.nan), self._held.get(core)
            if held is not None:
                fresh[:min(held.size, flat.size)] = held[:flat.size]
            self._held[core], self._tile[core] = fresh, tile
        part = slice(done, end)
        self._held[core][part] = np.nan
        self._pending.setdefault(core, []).append((part, flat[part]))
        self._written[tile] = sent + size
        self._read.pop(core, None)

    def settle(self) -> None:
        """The interval ends: what was written in it is in the cells."""
        for core, parts in self._pending.items():
            for part, values in parts:
                self._held[core][part] = values
        self._pending.clear()

    def compute(self, core: int, tile: Tuple[int, int], weights: np.ndarray, where: str) -> None:
        """A product on ``core`` with the weights of ``tile``: the cells hold exactly these. A tile of operand rows alone
        (a pool lane's, whose law reads them) has no weights."""
        if self._read.get(core) == tile or not weights.size:
            return
        held = self._held.get(core)
        if held is None or held.size < weights.size or not np.array_equal(held[:weights.size], weights.reshape(-1)):
            raise BatchRunError(f"{where} computes on core {core}, whose cells do not hold tile {tile[1]} of load {tile[0]}")
        self._read[core] = tile


class Entry(NamedTuple):
    size: int
    value: Any


class Buffer:
    """The values on the chip by run, input slot and node. A value that enters or is made in an interval takes room in it
    and can be read from the next one on; a value that leaves is in the store when the interval ends."""

    def __init__(self) -> None:
        self.ready: Dict[Key, Entry] = {}
        self.store: Dict[Key, Any] = {}
        self.peak = self.held = self.into = self.out = 0
        self._entering: Dict[Key, Entry] = {}
        self._leaving: List[Key] = []

    def enter(self, key: Key, size: int, at_once: bool = False) -> None:
        if key not in self.store:
            raise BatchRunError(f"run {key[0]}: node {key[2]} of input slot {key[1]} enters the buffer and is not in the store")
        self._add(key, Entry(size, self.store[key]))
        self.into += size
        if at_once:
            self.ready[key] = self._entering.pop(key)

    def make(self, key: Key, size: int, value: Any) -> None:
        self._add(key, Entry(size, value))

    def leave(self, key: Key) -> None:
        if key not in self.ready:
            raise BatchRunError(f"run {key[0]}: node {key[2]} of input slot {key[1]} leaves the buffer and is not in it")
        self._leaving.append(key)

    def read(self, key: Key, where: str) -> Any:
        entry = self.ready.get(key)
        if entry is None:
            raise BatchRunError(f"{where} of run {key[0]} reads node {key[2]} of input slot {key[1]}, which is not in the "
                                "buffer")
        return entry.value

    def settle(self, freed: Optional[List[Key]] = None) -> None:
        """The interval ends: what entered or was made can be read, what left is stored, and ``freed`` gives up its
        room."""
        self.peak = max(self.peak, self.held)
        self.ready.update(self._entering)
        self._entering.clear()
        for key in self._leaving:
            self.store[key] = self.ready[key].value
            self.out += self.ready[key].size
        self._leaving.clear()
        for key in freed or ():
            self.held -= self.ready.pop(key).size

    def _add(self, key: Key, entry: Entry) -> None:
        if key in self.ready or key in self._entering:
            raise BatchRunError(f"run {key[0]}: node {key[2]} of input slot {key[1]} is in the buffer twice")
        self._entering[key] = entry
        self.held += entry.size
