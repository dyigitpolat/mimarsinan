"""[U-F4] The wavefront schedule a pipelined program runs: one row per group, and the two per-pass core fields; and the
overlap schedule of a batch: its budget, the intervals of each load, the core of each tile and the writes (the values
behind an interval's bytes stay with the program)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from mimarsinan.deployment_record.schema.serde import declared_only, strict_kwargs, without_unset_declared
from mimarsinan.mapping.support.overlap import Interval, OverlapBudget, OverlapSchedule, Write


@dataclass(frozen=True)
class WavefrontRecord:
    """One wavefront group of the schedule: its segment, its first pass and pass count, the levels that share them,
    the layout cores its first pass loads (every copy of the group's banks, once per group), and the census of the
    values it produces and reads itself (the dense crossings, out and in, and the peak live carry over its pass
    boundaries, in the transfer's buffered bytes and in carried values): what a declared on-chip carry buffer holds
    instead of the boundary."""

    segment_index: int
    first_pass: int
    passes: int
    levels: Tuple[int, ...]
    layout_cores: int
    onchip_out_bytes: int = 0
    onchip_in_bytes: int = 0
    onchip_peak_live_bytes: int = 0
    onchip_peak_live_elements: int = 0
    onchip_peak_beside_elements: Optional[int] = declared_only()  # the peak where crossing values move beside passes

    def __post_init__(self) -> None:
        object.__setattr__(self, "levels", tuple(int(level) for level in self.levels))
        if min(int(self.passes), int(self.layout_cores)) < 1 or min(int(self.first_pass), *self.levels, 0) < 0:
            raise ValueError(f"WavefrontRecord states {self.passes} passes on {self.layout_cores} layout cores from "
                             f"pass {self.first_pass} over levels {self.levels}: none may be negative or empty")

    def to_dict(self) -> Dict[str, Any]:
        return without_unset_declared(self, asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WavefrontRecord":
        return cls(**strict_kwargs(cls, data))


def wavefronts_from(value: Any) -> Optional[Tuple[WavefrontRecord, ...]]:
    """A sealed ``ScheduleRecord.wavefronts`` (dicts or records) as records, None when unset."""
    if value is None:
        return None
    return tuple(v if isinstance(v, WavefrontRecord) else WavefrontRecord.from_dict(v) for v in value)


def settle_core_fields(name: str, cores: int, dark: Optional[Sequence[int]],
                       ordinals: Optional[Sequence[int]]) -> Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]:
    """``SegmentRecord``'s dark cores (indices of its own cores) and head ordinals (one per core, non-negative), as
    tuples; any other value refuses by name."""
    dark_t = None if dark is None else tuple(int(i) for i in dark)
    if dark_t is not None and any(not 0 <= i < cores for i in dark_t):
        raise ValueError(f"{name}.dark_core_indices {dark_t} must index the {cores} cores of its pass")
    ord_t = None if ordinals is None else tuple(int(o) for o in ordinals)
    if ord_t is not None and (len(ord_t) != cores or any(o < 0 for o in ord_t)):
        raise ValueError(f"{name}.core_ordinals must state one non-negative head ordinal per core ({cores}), got "
                         f"{ord_t}")
    return dark_t, ord_t


def sealed_overlap(schedule: Optional[OverlapSchedule]) -> Optional[OverlapSchedule]:
    """``schedule`` as a record keeps it, without its value transfers."""
    return None if schedule is None else replace(schedule, transfers=())


def overlap_dict(schedule: OverlapSchedule) -> Dict[str, Any]:
    return {"budget": asdict(schedule.budget), "loads": [[list(i) for i in load] for load in schedule.loads],
            "cells": [list(cells) for cells in schedule.cells], "writes": [list(w) for w in schedule.writes]}


def overlap_from(value: Any) -> Optional[OverlapSchedule]:
    """A sealed ``ScheduleRecord.overlap`` (its dict or itself), None when unset."""
    if value is None or isinstance(value, OverlapSchedule):
        return value
    data: Mapping[str, Any] = value
    if unknown := set(data) - {f.name for f in fields(OverlapSchedule)}:
        raise ValueError(f"OverlapSchedule has unknown fields {sorted(unknown)}")
    return OverlapSchedule(OverlapBudget(**strict_kwargs(OverlapBudget, data["budget"])),
                           tuple(tuple(Interval(*map(int, i)) for i in load) for load in data["loads"]),
                           tuple(tuple(map(int, cells)) for cells in data["cells"]),
                           tuple(Write(int(a), int(b), int(c), int(d), int(e), int(f), bool(beside))
                                 for a, b, c, d, e, f, beside in data["writes"]))
