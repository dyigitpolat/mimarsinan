"""A partition as a plan: its groups, what they cost and the declaration that states it to the toolchain."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Sequence, Tuple

from mimarsinan.search.problems.partition.instance import PartitionError, Unit
from mimarsinan.search.problems.partition.spans import Spans

__all__ = ["Group", "PartitionPlan", "priced"]


@dataclass(frozen=True)
class Group:
    """The levels ``[first, end)`` of one unit, the copies of its layers and the ones that stay on the chip."""

    unit: int
    first: int
    end: int
    copies: Mapping[int, int]
    stationary: FrozenSet[int]
    #: The cores the group's layout takes and those of them its stationary layers hold.
    tiles: int
    kept_tiles: int
    passes: int
    #: The bytes one run programs (its stationary layers' excluded).
    written_bytes: float
    #: The ns one run takes beside its writes and its passes: the values that cross the chip boundary, and in a unit
    #: without a wavefront the further levels its passes hold.
    crossing: float


@dataclass(frozen=True)
class PartitionPlan:
    """Every group of the program in order; ``resident``: the layouts fit the chip side by side, so nothing is
    written after the first load."""

    groups: Tuple[Group, ...]
    resident: bool
    time_ns_per_run: float
    #: Per level, in program order, whether its group ends there and its segment does not.
    ends: Tuple[int, ...]

    @property
    def passes(self) -> int:
        return sum(g.passes for g in self.groups)

    @property
    def written_bytes(self) -> float:
        return 0.0 if self.resident else sum(g.written_bytes for g in self.groups)

    @property
    def stationary(self) -> Tuple[int, ...]:
        return tuple(sorted(layer for g in self.groups for layer in g.stationary))

    def declaration(self) -> Dict[str, Any]:
        """The platform keys that state the plan (cost-only; under ``layer_replication``)."""
        copies = {str(layer): n for g in self.groups for layer, n in sorted(g.copies.items()) if n > 1}
        allotment: Dict[str, Any] = {"allocation": "group", "copies": copies}
        if self.stationary and not self.resident:
            allotment["stationary"] = list(self.stationary)
        return {"layer_replication": True, "layer_copies": allotment, "wavefront_group_ends": list(self.ends)}


def priced(spans: Spans, groups: Sequence[Group]) -> PartitionPlan:
    """The plan's time per run by the toolchain's rules: a program whose layouts fit the chip side by side is written
    once (the fit rule), any other writes each group's free layers every run, and a segment's last pass ends without a
    barrier."""
    units: List[Unit] = spans.units
    load = sum(g.tiles for g in groups)
    kept = sum(g.kept_tiles for g in groups)
    if any(g.tiles - g.kept_tiles > spans.chip.count - kept for g in groups if spans.units[g.unit].wave is not None):
        raise PartitionError("a group does not fit beside the stationary layers")
    resident = load <= spans.chip.count
    time = sum(g.passes * spans.times.per_pass + g.crossing + (0.0 if resident else
                                                              g.written_bytes * spans.times.write_per_byte)
               for g in groups) - len({u.segment for u in units}) * spans.times.barrier
    last = {u.segment: u.first_level + len(u.levels) for u in units}
    ends = tuple(at - 1 for g in groups for at in (units[g.unit].first_level + g.end,)
                 if at != last[units[g.unit].segment])
    return PartitionPlan(tuple(groups), resident, time, ends)
