"""The exact partition: dynamic programming over the positions where a group may end, layers that stay included.

Groups run in turn, so their times add and the best plan of the levels before a cut does not depend on what follows
it, except through the cores that stationary layers hold over the whole run. For a fixed number of such cores, K, a
group may keep any set of its layers within what is left of K and place the others on the ``count - K`` cores that are
free, so the state is (cut position, stationary cores used) and each K is one dynamic program. K = 0 is the plain exact
partition. A program whose layouts all fit side by side is written once and is a dynamic program of its own
(``RESIDENT``).

The passes of an option start at a lower bound and are counted only where a best plan uses them: the program of least
bound is solved, its options are counted, and the search ends when a best plan holds counted options only. No other
plan can then be faster, since every bound is at most its true time."""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from mimarsinan.search.problems.partition.instance import PartitionError, Unit
from mimarsinan.search.problems.partition.plan import Group
from mimarsinan.search.problems.partition.spans import Span, Spans

__all__ = ["RESIDENT", "ExactPartition", "copies_of"]

#: The number of stationary cores that stands for the program loaded once.
RESIDENT = -1
#: One step of a solved path: the unit, its levels, the option (-1: a unit without a wavefront) and the kept cores.
Step = Tuple[int, int, int, int, int]


class _Table:
    """A span's cost per (option, stationary cores): its writes less the most its layers of exactly that many cores
    save (infinite where no set of layers takes them)."""

    def __init__(self, spans: Spans, span: Span) -> None:
        self.span, self.count = span, spans.chip.count
        options, layers = span.tiles.shape
        saved = np.full((options, self.count + 1), -np.inf)
        saved[:, 0] = 0.0
        self.may_stay = [k for k in range(layers) if span.layers[k].index is not None]
        for option in range(options):
            row = saved[option]
            for k in self.may_stay:
                t = int(span.tiles[option, k])
                row[t:] = np.maximum(row[t:], row[:len(row) - t] + span.size[option, k])
        self.saved = saved
        left = span.size.sum(axis=1)[:, None] - saved
        self.writes = np.where(np.isfinite(left), np.where(np.isfinite(left), left, 0.0) * spans.times.write_per_byte
                               + span.crossing, np.inf)
        self.kept = np.arange(self.count + 1)[None, :]
        self.total = span.total_tiles[:, None]
        self.per_pass = spans.times.per_pass

    def costs(self, free: Optional[int]) -> np.ndarray:
        """Per option and number of stationary cores, the group's cost with ``free`` cores for its other layers
        (None: the program loaded once, where a group takes all its cores for good and writes nothing)."""
        ran = (self.span.passes * self.per_pass)[:, None]
        if free is None:
            return np.where(self.kept == self.total, ran + self.span.crossing, np.inf)
        return np.where(self.total - self.kept <= free, self.writes + ran, np.inf)

    def layers_at(self, option: int, kept: int) -> List[int]:
        """The layers that take exactly ``kept`` cores and save the most."""
        prefix = [np.full(self.count + 1, -np.inf)]
        prefix[0][0] = 0.0
        for k in self.may_stay:
            t, row = int(self.span.tiles[option, k]), prefix[-1].copy()
            row[t:] = np.maximum(row[t:], prefix[-1][:len(row) - t] + self.span.size[option, k])
            prefix.append(row)
        out, left = [], kept
        for at in range(len(self.may_stay), 0, -1):
            k = self.may_stay[at - 1]
            if prefix[at][left] != prefix[at - 1][left]:
                out.append(k)
                left -= int(self.span.tiles[option, k])
        return out


class ExactPartition:
    """The best partition of a program's units, for any number of cores that stationary layers may hold."""

    def __init__(self, spans: Spans) -> None:
        self.spans, self.units = spans, spans.units
        self.tables: Dict[Tuple[int, int, int], Optional[_Table]] = {}
        self.solved = 0

    def solve(self, stationary_cores: Sequence[int]) -> Tuple[float, List[Group]]:
        """The least time per run over the given numbers of stationary cores, and its groups."""
        queue: List[Tuple[float, int]] = [(-math.inf, int(k)) for k in stationary_cores]
        heapq.heapify(queue)
        while queue:
            bound, stay = heapq.heappop(queue)
            cost, path = self._program(stay)
            if cost > bound and queue and cost > queue[0][0]:
                heapq.heappush(queue, (cost, stay))
                continue
            if not math.isfinite(cost):
                break
            if not self._settle(path):
                return cost, [self._group(step, stay) for step in path]
            heapq.heappush(queue, (cost, stay))
        raise PartitionError(f"no partition of the program fits the chip's {self.spans.chip.count} cores")

    def _settle(self, path: Sequence[Step]) -> bool:
        """Count every option of ``path`` that is still a bound; whether one was."""
        open_ = False
        for unit, first, end, option, _kept in path:
            if option >= 0:
                span = self.spans.span(unit, first, end)
                assert span is not None
                open_ |= not span.counted[option]
                self.spans.settle(span, option)
        return open_

    def _split(self, stay: int) -> Tuple[int, Optional[int]]:
        """The cores the state counts and the cores free for the groups in turn (None: loaded once)."""
        count = self.spans.chip.count
        return (count, None) if stay == RESIDENT else (stay, count - stay)

    def _program(self, stay: int) -> Tuple[float, List[Step]]:
        """One dynamic program: ``stay`` cores for stationary layers, every one of them taken, the rest for the groups
        in turn (cores that no layer takes would be free on the chip, and other passes would run on them)."""
        self.solved += 1
        held, free = self._split(stay)
        best = np.zeros(held + 1)
        best[1:] = 0.0 if free is None else np.inf
        path: List[Tuple[int, List[Tuple[np.ndarray, np.ndarray]]]] = []
        for u, unit in enumerate(self.units):
            values, choices = [best], [(np.zeros(0), np.zeros(0))]
            if unit.wave is None:
                got, kept = self._owned(unit, free, best)
                values.append(got)
                choices.append((np.zeros(held + 1, dtype=int), kept))
            else:
                for end in range(1, len(unit.levels) + 1):
                    got = np.full(held + 1, np.inf)
                    start, kept = np.zeros(held + 1, dtype=int), np.zeros(held + 1, dtype=int)
                    for first in range(end - 1, -1, -1):
                        table = self._table(u, first, end)
                        if table is None:
                            break  # a longer group fits even less
                        cost = table.costs(free)[:, :held + 1].min(axis=0)
                        lowest = np.minimum.accumulate(cost)
                        for k in np.flatnonzero(cost < np.concatenate(([np.inf], lowest[:-1]))):
                            trial = values[first][:held + 1 - k] + cost[k]
                            better = trial < got[k:]
                            got[k:][better], start[k:][better], kept[k:][better] = trial[better], first, k
                    values.append(got)
                    choices.append((start, kept))
            path.append((len(values) - 1, choices))
            best = values[-1]
        left = held
        steps: List[Step] = []
        if not math.isfinite(best[left]):
            return math.inf, []
        for u in range(len(self.units) - 1, -1, -1):
            at, choices = path[u]
            while at:
                start, kept = choices[at]
                first, k = int(start[left]), int(kept[left])
                table = None if self.units[u].wave is None else self._table(u, first, at)
                steps.append((u, first, len(self.units[u].levels), -1, k) if table is None else
                             (u, first, at, int(np.argmin(table.costs(free)[:, k])), k))
                at, left = first, left - k
        return float(best[held]), steps[::-1]

    def _table(self, unit: int, first: int, end: int) -> Optional[_Table]:
        key = (unit, first, end)
        if key not in self.tables:
            span = self.spans.span(*key)
            self.tables[key] = None if span is None else _Table(self.spans, span)
        return self.tables[key]

    def _owned(self, unit: Unit, free: Optional[int], before: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """A unit without a wavefront: written every run on the free cores, or on the chip for good where it loads
        once."""
        times, inputs = self.spans.times, self.spans.inputs
        tiles, size = self.spans.chip.load(unit.specs)
        got, kept = np.full(len(before), np.inf), np.zeros(len(before), dtype=int)
        alone = unit.owned_passes(free) if free else None
        if alone is not None:
            got = (before + size * times.write_per_byte + alone.passes * inputs * times.per_pass
                   + self.spans.beside_passes(alone))
        named = all(layer.index is not None for level in unit.levels for layer in level)
        room = None
        if tiles < len(before):
            room = unit.owned_passes(self.spans.chip.count if free is None else free + tiles)
        if (named or free is None) and room is not None and room.loads == 1:
            trial = (before[:len(before) - tiles] + room.passes * inputs * times.per_pass
                     + self.spans.beside_passes(room))
            better = trial < got[tiles:]
            got[tiles:][better], kept[tiles:][better] = trial[better], tiles
        return got, kept

    def _group(self, step: Step, stay: int) -> Group:
        u, first, end, option, kept = step
        _held, free = self._split(stay)
        unit = self.units[u]
        if option < 0:
            tiles, size = self.spans.chip.load(unit.specs)
            layers = frozenset(layer.index for level in unit.levels for layer in level if layer.index is not None)
            ran = unit.owned_passes(self.spans.chip.count if free is None else free + kept)
            assert ran is not None
            return Group(u, first, end, {}, layers if kept and free is not None else frozenset(), tiles,
                         0 if free is None else kept, ran.passes * self.spans.inputs, 0.0 if kept else size,
                         self.spans.beside_passes(ran))
        table = self._table(u, first, end)
        assert table is not None
        chosen = [] if free is None else table.layers_at(option, kept)
        span = table.span
        return Group(u, first, end, copies_of(span, option),
                     frozenset(index for k in chosen if (index := span.layers[k].index) is not None),
                     int(span.total_tiles[option]), 0 if free is None else kept, int(span.passes[option]),
                     float(span.size[option].sum() - sum(span.size[option, k] for k in chosen)), span.crossing)


def copies_of(span: Span, option: int) -> Dict[int, int]:
    """The allotment entries an option states."""
    return {layer.index: int(n) for layer, n in zip(span.layers, span.copies[option]) if layer.index is not None}
