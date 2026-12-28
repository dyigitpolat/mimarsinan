"""The residency marks of a candidate's pass programs."""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional, Sequence, Tuple
from mimarsinan.mapping.layout.layout_types import (
    LayoutHardCoreType,
)
from mimarsinan.mapping.noc.pass_program import PassProgram
from mimarsinan.mapping.noc.stages import spec_segments as spec_segments  # the stage rules, re-exported
from mimarsinan.mapping.noc.stages import execution_stage_latencies as execution_stage_latencies
from mimarsinan.mapping.noc.stages import execution_stage_placements as execution_stage_placements
from mimarsinan.mapping.support.residency_rules import (
    check_pinned_fit, declared_pool, fit_pins)
from mimarsinan.mapping.support.schedule.residency_composition import (
    ResidencyComposition,
    pin_program,
)
from mimarsinan.mapping.packing.residency_tiles import CoreTiles
from mimarsinan.mapping.support.stationary_cores import check_stationary_fit


def _resident_programs(programs: Sequence[PassProgram], pass_types: Sequence[Tuple[CoreTiles, ...]],
                       residency: Optional[ResidencyComposition],
                       core_types: Sequence[LayoutHardCoreType], stationary: bool = False) -> List[PassProgram]:
    """The declared plan's pins (``_pinned_programs``), else [W03] every core of a program whose passes fit the
    declared cores side by side (``fit_pins``, the floor at r = 0); otherwise none (U1's executed rotation), or
    [partition] with ``stationary`` layers the pins their passes state, checked on the declared pool."""
    if residency is not None:
        return _pinned_programs(programs, pass_types, residency, core_types)
    pins = fit_pins(list(pass_types), [p.resident for p in programs], declared_pool(core_types))
    if pins is None and stationary:
        check_stationary_fit(pass_types, [p.resident for p in programs],
                             [p.schedule_resident_cores or frozenset() for p in programs], core_types)
    return list(programs) if pins is None else [replace(p, schedule_resident_cores=pin)
                                                for p, pin in zip(programs, pins)]


def _pinned_programs(programs: Sequence[PassProgram], pass_types: Sequence[Tuple[CoreTiles, ...]],
                     residency: ResidencyComposition, core_types: Sequence[LayoutHardCoreType]) -> List[PassProgram]:
    """[E85] The pinned rule on each planned pass's packed cells, checked against the declared pool."""
    pins = pin_program([p.core_cells for p in programs], pass_types, residency.r, residency.budget)
    check_pinned_fit(pass_types, pins, declared_pool(core_types))
    return [replace(p, schedule_resident_cores=pin) for p, pin in zip(programs, pins)]
