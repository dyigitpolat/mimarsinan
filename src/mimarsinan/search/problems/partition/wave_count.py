"""How many passes a wavefront group takes, without composing it: the planner's rule (``pipelined_multiplexing``'s
``_wavefront``) on ready times alone.

A copy serves one instance per pass, the instances of a key in order, each on its copy that is free earliest, in the
first pass after its producers. So the pass of an instance is the later of its ready pass and the earliest free copy,
and a level needs only the passes of the levels before it. More copies of any key never delay an instance (each ready
pass and each copy's free pass only fall), so the count never rises with the copies. ``lower_bound`` is what the copies
alone allow: a key's last instance runs no earlier than its depth in the group plus its instances per copy."""

from __future__ import annotations

from heapq import heapreplace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mimarsinan.mapping.platform.mapping_structure import PositionMultiplexingError
from mimarsinan.mapping.support.pipelined_multiplexing import _wavefront
from mimarsinan.mapping.support.position_multiplexing import CopyKey

__all__ = ["SegmentWave"]


class _Lane:
    """The instances of one level that run on the same copies in the same order: one key's, or those of the keys a
    coalescing group binds together."""

    def __init__(self, keys: Tuple[CopyKey, ...], units: List[List[int]], producers: Sequence[frozenset]) -> None:
        self.keys = keys
        self.members = np.array([unit[0] for unit in units], dtype=np.int64)
        self.others = [np.array([unit[k] for unit in units], dtype=np.int64) for k in range(1, len(keys))]
        reads = [sorted({p for i in unit for p in producers[i]}) for unit in units]
        self.reads = np.array([p for r in reads for p in r], dtype=np.int64)
        starts = np.cumsum([0] + [len(r) for r in reads])
        self.starts, self.fed = starts[:-1], np.diff(starts) > 0


class SegmentWave:
    """One segment's instances as the wavefront rule reads them (``specs`` positions, one key each)."""

    def __init__(self, levels: Sequence[Sequence[int]], keys: Sequence[CopyKey], producers: Sequence[frozenset],
                 coalescing: Optional[Sequence[Optional[int]]] = None) -> None:
        self.levels = [list(level) for level in levels]
        self.keys, self.producers, self.coalescing = list(keys), producers, coalescing
        self.count: List[Dict[CopyKey, int]] = []
        for level in self.levels:
            tally: Dict[CopyKey, int] = {}
            for i in level:
                tally[self.keys[i]] = tally.get(self.keys[i], 0) + 1
            self.count.append(tally)
        lanes = [self._lanes(level) for level in self.levels]
        one_level = sum(map(len, self.count)) == len({k for tally in self.count for k in tally})
        self.lanes: Optional[List[List[_Lane]]] = (
            [lane for lane in lanes if lane is not None] if one_level and None not in lanes else None)

    def _lanes(self, level: Sequence[int]) -> Optional[List[_Lane]]:
        """The level's lanes, or None where its coalescing groups do not bind the same keys every time (the rule is
        then composed instance by instance)."""
        units: Dict[Any, List[int]] = {}
        for i in level:
            group = None if self.coalescing is None else self.coalescing[i]
            units.setdefault(("own", i) if group is None else group, []).append(i)
        lanes: Dict[Tuple[CopyKey, ...], List[List[int]]] = {}
        for unit in units.values():
            lanes.setdefault(tuple(self.keys[i] for i in unit), []).append(unit)
        named = [k for ks in lanes for k in ks]
        if len(named) != len(set(named)):
            return None
        return [_Lane(ks, group, self.producers) for ks, group in lanes.items()]

    def lower_bound(self, first: int, last: int, copies: Mapping[CopyKey, int], inputs: int = 1) -> int:
        """Passes no plan of the levels ``first..last`` (inclusive) at ``copies`` goes below."""
        return max(depth + -(-n * int(inputs) // int(copies[key]))
                   for depth, level in enumerate(range(first, last + 1)) for key, n in self.count[level].items())

    def passes(self, first: int, last: int, copies: Mapping[CopyKey, int], inputs: int = 1) -> int:
        """The passes of the group of levels ``first..last`` at ``copies``, ``inputs`` inputs sharing them."""
        if self.lanes is None:
            members = [i for level in self.levels[first:last + 1] for i in level]
            at, _copy = _wavefront(members, self.keys, self.producers, 0, self.coalescing, "a segment", dict(copies),
                                   int(inputs))
            return max(at.values()) + 1
        done = np.full((int(inputs), len(self.keys)), -1, dtype=np.int64)
        for level in self.levels[first:last + 1]:
            done[:, level] = np.iinfo(np.int64).max // 2  # not composed yet: a read of it is a broken order
        end = 0
        for level in self.lanes[first:last + 1]:
            for lane in level:
                served = min(int(copies[key]) for key in lane.keys)
                at = _serve(_ready(done, lane), served).reshape(int(inputs), -1)
                end = max(end, int(at.max()) + 1)
                done[:, lane.members] = at
                for others in lane.others:
                    done[:, others] = at
        return end


def _ready(done: np.ndarray, lane: _Lane) -> np.ndarray:
    """Per (input, unit) of a lane, the first pass after its producers (0 for one that reads none of the group)."""
    out = np.zeros((done.shape[0], len(lane.members)), dtype=np.int64)
    if len(lane.reads):
        latest = np.maximum.reduceat(done[:, lane.reads], lane.starts[lane.fed], axis=1)
        if int(latest.max()) >= np.iinfo(np.int64).max // 2:
            raise PositionMultiplexingError("a wavefront group reads an instance composed after it; pass transparency "
                                            "needs every read from an earlier pass")
        out[:, lane.fed] = latest + 1
    return out.reshape(-1)


def _serve(ready: np.ndarray, copies: int) -> np.ndarray:
    """The pass of each instance, in order, on ``copies`` copies of one instance per pass."""
    if not ready.any():
        return np.arange(len(ready), dtype=np.int64) // copies
    free = [0] * min(copies, len(ready))
    out = []
    for r in ready.tolist():
        t = r if r > free[0] else free[0]
        heapreplace(free, t + 1)
        out.append(t)
    return np.array(out, dtype=np.int64)
