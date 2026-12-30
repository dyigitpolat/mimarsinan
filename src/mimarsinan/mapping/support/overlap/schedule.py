"""The overlap schedule of a batch: which core takes which weights in which barrier interval, beside which transfers.

A batch runs the loads one after another, each load for all runs, each run through its intervals, so an interval of the
batch is ``(load, run, interval)``. While a load computes, two kinds of cores compute nothing: those that hold no tile of
the load, or whose tile has served its last product of the last run, and, in the first run, those whose own tile
computes first in a later interval. The first kind may take tiles of the next load, the second its own missing tiles.
``plan_overlap`` fills each interval in the order of the tiles' first products as far as the budget leaves room beside
the interval's transfers. What is missing when a tile's first interval comes is written before that interval, alone.

A carried value that crosses loads enters the buffer in the interval before its first read and leaves it in the interval
after the one that made it. The runs of a load follow each other, so the interval before the first one of a run is the
last one of the run before. The first values of a load and the last ones of the load before it move alone."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

from mimarsinan.mapping.support.overlap.declaration import OverlapBudget, OverlapError

#: The attribute of a built program that states its overlap schedule (declared-only).
SCHEDULE_OVERLAP = "schedule_overlap"


class Tile(NamedTuple):
    """One core's weights of a load: their bytes and the first and last interval of a run that computes on them."""

    size: int
    first: int
    last: int


class Interval(NamedTuple):
    """One interval of a run: its passes and the bytes of carried values it first reads (``into``) and makes (``out``)."""

    passes: int
    into: int = 0
    out: int = 0


class Load(NamedTuple):
    intervals: Tuple[Interval, ...]
    tiles: Tuple[Tile, ...]


class Write(NamedTuple):
    """``size`` bytes of tile ``tile`` of load ``load``, written in the interval ``(at_load, run, interval)``: beside its
    computation, or (``beside`` False) alone before it starts."""

    load: int
    tile: int
    size: int
    at_load: int
    run: int
    interval: int
    beside: bool


class Transfer(NamedTuple):
    """One value of input slot ``slot`` that moves in every run of ``load``: into the buffer (``into``) in ``interval``,
    -1 for the interval before the load's first, or out of it, up to one interval past the load's last."""

    slot: int
    node: int
    values: int
    load: int
    interval: int
    into: bool


@dataclass(frozen=True)
class OverlapSchedule:
    """The schedule a program states: the budget it assumes, per load its intervals, per load the core of each tile,
    the writes in time order and the transfers of the values that cross loads."""

    budget: OverlapBudget
    loads: Tuple[Tuple[Interval, ...], ...]
    cells: Tuple[Tuple[int, ...], ...]
    writes: Tuple[Write, ...]
    transfers: Tuple[Transfer, ...] = ()

    def core_writes(self) -> Tuple[int, ...]:
        """Per core of the chip, the loads of a batch that write it."""
        counts = [0] * self.budget.cores
        for core in (core for cells in self.cells for core in cells):
            counts[core] += 1
        return tuple(counts)


def moved_beside(intervals: Sequence[Interval], runs: int, run: int, interval: int) -> int:
    """The bytes of carried values that move beside ``interval`` of ``run``: what the next interval reads first and what
    the one before made, over the ends of a run into the neighbouring runs of the load."""
    count = len(intervals)
    into = (intervals[interval + 1].into if interval + 1 < count else intervals[0].into if run + 1 < runs else 0)
    out = intervals[interval - 1].out if interval else intervals[-1].out if run else 0
    return into + out


def moved_alone(intervals: Sequence[Interval]) -> int:
    """The bytes a load moves alone: the values its first interval reads and those its last one makes, once a batch."""
    return intervals[0].into + intervals[-1].out


def plan_overlap(loads: Sequence[Load], budget: OverlapBudget) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Write, ...]]:
    """Per load the core of each tile, and the batch's writes in time order (module docstring); nothing where the budget
    names no writes beside computation or no load is written again for a batch."""
    if budget.write_bytes is None or not any(tile.size for load in loads for tile in load.tiles):
        return (), ()
    if any(len(load.tiles) > budget.cores for load in loads):
        raise OverlapError(f"a load holds {max(len(load.tiles) for load in loads)} tiles and the chip {budget.cores} cores")
    cells: List[Tuple[int, ...]] = [tuple(range(len(loads[0].tiles)))]
    left = [[tile.size for tile in load.tiles] for load in loads]
    writes: List[Write] = []
    for index, load in enumerate(loads):
        following: List[Tuple[int, int]] = []   # (the interval of the last run that frees its core, tile), by first product
        if index + 1 < len(loads):
            cells.append(_cells_of_next(load, cells[index], loads[index + 1], budget.cores, following))
        _fill(index, load, loads, left, following, budget, writes)
    return tuple(cells), tuple(writes)


def _cells_of_next(load: Load, held: Tuple[int, ...], after: Load, cores: int, following: List[Tuple[int, int]]
                   ) -> Tuple[int, ...]:
    """The core of each tile of ``after``: the tiles in the order of their first products take the cores in the order in
    which ``load`` frees them (-1: a core it does not hold); ``following`` receives (that interval, tile)."""
    freed = {core: load.tiles[tile].last for tile, core in enumerate(held)}
    order = sorted(range(cores), key=lambda core: (freed.get(core, -1), core))
    out = [0] * len(after.tiles)
    for core, tile in zip(order, sorted(range(len(after.tiles)), key=lambda t: (after.tiles[t].first, t))):
        out[tile] = core
        following.append((freed.get(core, -1), tile))
    return tuple(out)


def _fill(index: int, load: Load, loads: Sequence[Load], left: List[List[int]], following: List[Tuple[int, int]],
          budget: OverlapBudget, writes: List[Write]) -> None:
    """Every interval of the batch in which ``load`` computes, filled with its own missing tiles, then the next load's."""
    own = sorted((t for t, size in enumerate(left[index]) if size), key=lambda t: (load.tiles[t].first, t))
    moves = budget.transfer_bytes is not None
    for run in range(budget.runs):
        for e, interval in enumerate(load.intervals):
            while own and load.tiles[own[0]].first <= e:
                tile = own.pop(0)
                writes.append(Write(index, tile, left[index][tile], index, run, e, False))
                left[index][tile] = 0
            if not own and not following:
                return
            room = budget.room(interval.passes, moved_beside(load.intervals, budget.runs, run, e) if moves else 0)
            room = _take(own, index, left, room, budget, writes, (index, run, e))
            ready = [t for freed, t in following if freed < 0 or (run == budget.runs - 1 and e > freed)]
            _take(ready, index + 1, left, room, budget, writes, (index, run, e))
            if index + 1 < len(loads):
                following[:] = [(freed, t) for freed, t in following if left[index + 1][t]]


def _take(tiles: List[int], load: int, left: List[List[int]], room: int, budget: OverlapBudget, writes: List[Write],
          at: Tuple[int, int, int]) -> int:
    """Write ``tiles`` of ``load`` in their order into ``room`` bytes, whole or up to the end of a core row; returns the
    room left. A finished tile leaves ``tiles``."""
    while tiles and room > 0:
        tile = tiles[0]
        size = left[load][tile]
        part = size if size <= room else room // budget.row_bytes * budget.row_bytes
        if part:
            writes.append(Write(load, tile, part, *at, True))
            left[load][tile] -= part
            room -= part
        if left[load][tile]:
            break
        tiles.pop(0)
    return room


def stated_overlap(program: Any) -> Optional[OverlapSchedule]:
    """The overlap schedule a built program states, None where nothing overlaps."""
    return getattr(program, SCHEDULE_OVERLAP, None)
