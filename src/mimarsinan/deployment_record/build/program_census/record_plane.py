"""A built stage's and a sealed record's passes: the per-core payload records and the census read back off them."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, cast
from mimarsinan.chip_simulation.stage_timesteps import sealed_stage_steps
from mimarsinan.chip_simulation.stage_wiring import executed_window_arrivals, pass_wiring
from mimarsinan.deployment_record.build.pass_carry import (  # the candidate's carry census: re-exported
    candidate_carry_census as candidate_carry_census,
)
from mimarsinan.deployment_record.build.payload_sizes import (  # the candidate's one programming census and its type
    CandidateProgramming as CandidateProgramming, candidate_programming_census as candidate_programming_census,
    core_connectivity_entries, core_payload_bytes, core_sign_rows, pass_program_bytes as pass_program_bytes,
)
from mimarsinan.deployment_record.build.producer_census import (
    operand_cells_by_core, operand_cells_per_tile,
    operand_only_by_core, operand_only_tiles, operands_stated, producer_split,
)
from mimarsinan.deployment_record.build.write_census import (
    PassRow, ProgramPasses, stage_latency,
)
from mimarsinan.deployment_record.schema import SegmentCoreRecord, SegmentRecord
from mimarsinan.deployment_record.schema.schedule import ResidencyPlanRecord
from mimarsinan.mapping.crossbar_utilization import CoreOccupancy
from mimarsinan.mapping.packing.residency_tiles import declared_tiles, expand_to_tiles, tile_rows
from mimarsinan.mapping.support.period_census import (
    SCHEDULE_RESIDENCY_PLAN, SCHEDULE_RESIDENT_CORES, resident_core_indices,
)
from mimarsinan.mapping.support.barrier_intervals import barrier_interval
from mimarsinan.mapping.support.batch_order import batch_load
from mimarsinan.mapping.support.wavefront_stages import (
    SCHEDULE_CORE_ORDINALS, dark_cores, input_slot)
from mimarsinan.mapping.weight_programming import weight_programming_report
from mimarsinan.transformations.quantization_bounds import core_weight_bits
from mimarsinan.deployment_record.build.program_census.pass_rows import pass_segments


class _SingleStageProgram:
    """One-stage view so per-segment programming calls the report verbatim."""

    def __init__(self, stage: Any) -> None:
        self.stages = [stage]


def core_record(core_index: int, core: Any, *, weight_bits: int, resident: bool,
                operand_only: Optional[bool] = None) -> SegmentCoreRecord:
    occupancy = CoreOccupancy.from_hard_core(core)
    latency = getattr(core, "latency", None)
    signs, width = core_sign_rows(core, occupancy), core_weight_bits(core, weight_bits)
    return SegmentCoreRecord(
        core_index=int(core_index),
        axons=int(occupancy.axons_physical),
        neurons=int(occupancy.neurons_physical),
        axons_used=int(occupancy.axons_used),
        neurons_used=int(occupancy.neurons_used),
        cells_used=int(occupancy.cells_used),
        # Resident: no payload (schema §2.1); else the cells at the core type's width (WI-5g) and the sign register.
        params_bytes=0 if resident else core_payload_bytes(occupancy.cells_used, width, signs),
        connectivity_entries=core_connectivity_entries(core),
        static_delay_levels=None if latency is None else int(latency),
        sign_register_rows=signs or None, operand_only=operand_only,
    )


def pass_dependency_depth(segment: Any) -> int:
    """[U-LIF2 W7] The dependency depth D of one (segment, pass): one more than the deepest level of its cores, by the
    gate's own leveling of its wiring (``stage_wiring.pass_wiring``; never the latency tags), 0 without cores."""
    return 1 + max((level for level in pass_wiring(segment)[1] if level is not None), default=-1)


def segment_record(stage_index: int, segment_index: int, pass_index: int, stage: Any, *,
                   weight_bits: int, banks: Optional[Any] = None) -> SegmentRecord:
    """One (segment, pass) of the built program; an executed residency plan's marks ride along, [U-C C-6] on a
    program with bound ``banks`` each core's operand-only mark, and [E-6] the operand cells of its bound banks."""
    segment = stage.hard_core_mapping
    resident = bool(getattr(stage, "schedule_weights_resident", False))
    programming = weight_programming_report(_SingleStageProgram(stage))
    only = [None] * len(segment.cores) if banks is None else operand_only_by_core(segment, banks)
    cores = tuple(core_record(index, core, weight_bits=weight_bits, resident=resident, operand_only=only[index])
                  for index, core in enumerate(segment.cores))
    bank_ids = sorted({
        int(placement["weight_bank_id"])
        for placements in segment.soft_core_placements_per_hard_core
        for placement in placements
        if placement.get("weight_bank_id") is not None
    })
    marks = None
    if getattr(stage, SCHEDULE_RESIDENT_CORES, None) is not None:
        marks = tuple(sorted(resident_core_indices(stage, len(cores))))
    return SegmentRecord(
        stage_index=int(stage_index),
        segment_index=int(segment_index),
        pass_index=int(pass_index),
        pass_reason="initial" if pass_index == 0 else "capacity_overflow",
        programming="resident" if resident else "reprogram",
        bank_ids=tuple(bank_ids),
        cores=cores,
        params_programmed=int(programming.params_programmed),
        params_unique=int(programming.params_unique),
        params_bytes=sum(core.params_bytes for core in cores),
        connectivity_entries=sum(core.connectivity_entries for core in cores),
        # The dependence-level currency: distinct latency tiers in the segment.
        static_latency_levels=len({int(core.latency) for core in segment.cores
                                   if getattr(core, "latency", None) is not None}),
        resident_core_indices=marks,
        operand_core_cells=tuple(operand_cells_by_core(segment, banks)) if banks else None,
        dark_core_indices=tuple(sorted(dark_cores(stage))) or None,  # [U-F4] a wavefront head's dark cores
        core_ordinals=getattr(stage, SCHEDULE_CORE_ORDINALS, None),  # [U-F4] a later wavefront pass's head ordinals
        dependency_depth=pass_dependency_depth(segment),
        window_arrivals=executed_window_arrivals(stage) or None,  # [U-LIF2 r6, m-2] sealed where a core takes one
        input_slot=None if (served := input_slot(stage)) is None else int(served.slot),  # [thru:w3]
        barrier_interval=barrier_interval(stage), batch_load=batch_load(stage),
    )


def residency_plan_record(hybrid_mapping: Any) -> Optional[ResidencyPlanRecord]:
    """The executed residency plan the build marked on the mapping, or None (declared-only)."""
    plan = getattr(hybrid_mapping, SCHEDULE_RESIDENCY_PLAN, None)
    return None if plan is None else ResidencyPlanRecord.from_plan(plan)


RECORD_OPERANDS_UNSTATED = "the sealed record's schema states no operand regions per pass"


def record_program_passes(record: Any) -> ProgramPasses:
    """A sealed record's passes; compute steps from the measured stage timing where sealed.

    A sealed record keeps no per-wire spans, so it states no per-boundary carry (its carry totals
    ride ``PassCarryRecord``). [thru:w3] A program of input slots is read as the passes its stages run as
    (``pass_segments``), a pass's measured steps its longest member's.
    """
    measured: Dict[int, int] = {}
    for row in record.timing.per_segment:
        measured[int(row.stage_index)] = measured.get(int(row.stage_index), 0) + int(row.timesteps_executed)
    firing = getattr(record.identity, "window_firing", None)  # [U-LIF2 W11] unmeasured: the stage's own cycles
    declared = declared_core_geometries(record.identity.platform)
    rows = []
    passes = pass_segments(record.schedule.segments())
    stated = operands_stated([segment for segment, _slots, _members in passes])  # [E-6]
    for segment, slots, members in passes:
        span = stage_latency([c.static_delay_levels for c in segment.cores])
        latencies = None if span is None else (span,)
        timed = [measured.get(index) for index in members]
        steps = None if any(t is None for t in timed) else max(cast(List[int], timed))
        if steps is None and not measured and firing is not None:
            steps = sealed_stage_steps(timesteps=int(record.timing.s_global), window_firing=firing,
                                       depth=segment.dependency_depth,
                                       delays=[c.static_delay_levels for c in segment.cores])
        # One entry per physical tile; a geometry the declared types do not determine stays one entry of its own
        # geometry, which the census refuses by name (a core type the chip does not declare).
        tiles = [declared_tiles(c.axons, c.neurons, declared) or ((c.axons, c.neurons),) for c in segment.cores]
        cells, marks, extents, types = expand_to_tiles(
            [(c.cells_used, (c.axons_used, c.neurons_used), t) for c, t in zip(segment.cores, tiles)],
            segment.resident_core_indices or ())
        dark = expand_to_tiles([(0, None, t) for t in tiles], segment.dark_core_indices or ())[1]  # [U-F4]
        rows.append(PassRow(
            segment_index=segment.segment_index, resident=segment.programming == "resident",
            **producer_split(cells, operand_cells_per_tile(cast(Sequence[int], segment.operand_core_cells), tiles) if stated else None),
            marks=marks, core_extents=extents, compute_steps=steps, stage_latencies=latencies, core_types=types,
            operand_only_cores=operand_only_tiles([bool(c.operand_only) for c in segment.cores], tiles), dark=dark,
            core_sign_rows=tuple(r for c, t in zip(segment.cores, tiles)
                                 for r in tile_rows(c.sign_register_rows or 0, t)),
            # [U-ENERGY] each core's entries on its first tile: a core is written or kept whole, so the entries of
            # the written tiles are exact
            core_entries=tuple(e for c, t in zip(segment.cores, tiles)
                               for e in (int(c.connectivity_entries),) + (0,) * (len(t) - 1)),
            slots=slots, interval=segment.barrier_interval,
        ))
    return ProgramPasses(rows=tuple(rows), operands_unstated=None if stated else RECORD_OPERANDS_UNSTATED,
                         overlap=getattr(record.schedule, "overlap", None))


def declared_core_geometries(platform: Any) -> Tuple[Tuple[int, int], ...]:
    """The (axons, neurons) of every core type a record's platform declares completely."""
    return tuple(sorted({(int(c["max_axons"]), int(c["max_neurons"])) for c in (platform or {}).get("cores") or ()
                         if "max_axons" in c and "max_neurons" in c}))
