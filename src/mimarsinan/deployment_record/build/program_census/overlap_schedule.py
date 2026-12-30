"""The overlap schedule of a plane's program (``mapping/support/overlap``), by one rule on every plane.

A plane states its passes and, per barrier interval, the carried values that it reads first and makes; ``program_loads``
reads them as loads, and ``overlap_schedule`` plans the batch's writes on them. A built program states that schedule
(``state_overlap``), a sealed record keeps what its price reads, and both planes then read the stated one."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

from mimarsinan.deployment_record.build.program_census.build_plane import mapping_program_passes
from mimarsinan.deployment_record.build.write_census import ProgramPasses
from mimarsinan.mapping.support.barrier_intervals import position_intervals
from mimarsinan.mapping.support.batch_order import batch_load
from mimarsinan.mapping.support.overlap import (
    SCHEDULE_OVERLAP, TRANSFER_BYTES, Interval, Load, OverlapBudget, OverlapError, OverlapSchedule, Tile, Transfer,
    overlap_budget, plan_overlap)
from mimarsinan.mapping.support.period_census import rotation_rewrites
from mimarsinan.mapping.support.schedule.pass_carry import pass_positions
from mimarsinan.mapping.support.group_carry import stage_group_reads
from mimarsinan.mapping.support.wavefront_stages import input_slot, stage_groups


def program_loads(passes: ProgramPasses, budget: OverlapBudget) -> Tuple[Load, ...]:
    """The loads of a plane's program: each starts at a pass that writes and holds every pass up to the next one. A tile
    states 0 bytes where a batch does not write it again (a kept core, a program of one load)."""
    if budget.transfer_bytes is not None and passes.transfers is None:
        raise OverlapError(f"{TRANSFER_BYTES}: a pass outside the wavefront groups makes or reads a carried value, or the "
                           "passes state no barrier intervals, and the buffer's room is stated for the groups: declare "
                           "unshared_layers_share_passes")
    heads = [row for row in passes.rows if not row.resident]
    if any(0 < len(row.marks) < len(row.core_cells) for row in heads):
        raise OverlapError("a load keeps some of its cores over the batches, and the schedule states no such core")
    rotates = rotation_rewrites(sum(1 for row in heads if not row.marks))
    out: List[Tuple[List[List[int]], List[int], Dict[int, Tuple[int, int]]]] = []
    last: Any = None
    number = -1
    for q, row in enumerate(passes.rows):
        key = (row.segment_index, ("pass", q) if row.interval is None else row.interval)
        if key != last:
            number, last = number + 1, key
            if row.resident and out:
                out[-1][0].append([number, 0])
        if not row.resident or not out:
            sizes = [0 if i in row.marks or not rotates else row.core_bytes(i, budget.weight_bits)
                     for i in range(len(row.core_cells))]
            out.append(([[number, 0]], sizes, {}))
        intervals, sizes, used = out[-1]
        intervals[-1][1] += 1
        e, dark = len(intervals) - 1, row.dark
        for i in range(len(row.core_cells)):
            if i not in dark:
                tile = i if row.ordinals is None else row.ordinals[i]
                used[tile] = (used.get(tile, (e, e))[0], e)
    loads = []
    for intervals, sizes, used in out:
        end = len(intervals) - 1  # a tile that no pass evaluates is due before the last interval
        moved = [passes.transfers[n] if budget.transfer_bytes is not None and passes.transfers is not None else (0, 0)
                 for n, _passes in intervals]
        loads.append(Load(tuple(Interval(p, *(budget.value_size(v) if v else 0 for v in values))
                                for (_n, p), values in zip(intervals, moved)),
                          tuple(Tile(size, *used.get(tile, (end, end))) for tile, size in enumerate(sizes))))
    return tuple(loads)


def overlap_schedule(passes: ProgramPasses, platform: Mapping[str, Any]) -> Optional[OverlapSchedule]:
    """The schedule that a plane's price reads: the one its program states, which must assume the declared budget, else the
    planned one. None where the platform declares no overlap, or the whole program fits on the chip as one load without
    barrier intervals."""
    budget = overlap_budget(platform)
    if budget is None or (passes.overlap is None and all(row.interval is None for row in passes.rows)):
        return None
    stated = passes.overlap
    if stated is not None:
        if stated.budget != budget:
            raise OverlapError(f"the program states an overlap schedule for {stated.budget}, and the platform declares "
                               f"{budget}")
        return stated
    loads = program_loads(passes, budget)
    cells, writes = plan_overlap(loads, budget)
    return OverlapSchedule(budget, tuple(load.intervals for load in loads), cells, writes)


def state_overlap(program: Any, platform: Mapping[str, Any]) -> Any:
    """State the overlap schedule on a built ``program`` whose platform declares one (``SCHEDULE_OVERLAP``), its value
    transfers included; any other program is unchanged. Returns ``program``."""
    schedule = None if overlap_budget(platform) is None else overlap_schedule(mapping_program_passes(program), platform)
    if schedule is None:
        return program
    if any(batch_load(stage) is None for stage in program.stages if stage.kind == "neural"):
        raise OverlapError("the program states no load for a pass, so no batch order says when a core is free")
    transfers = () if schedule.budget.transfer_bytes is None else stage_transfers(program.stages)
    setattr(program, SCHEDULE_OVERLAP, OverlapSchedule(schedule.budget, schedule.loads, schedule.cells, schedule.writes,
                                                       transfers))
    return program


def stage_transfers(stages: Any) -> Tuple[Transfer, ...]:
    """The transfers of a built program beside its computation, in program order: each value that another group reads
    leaves in the interval after the one that makes it, and enters in the interval before the first that reads it."""
    positions = pass_positions(stages)
    at = range(len(stages)) if positions is None else positions
    number = position_intervals(stages, at)
    if number is None:
        raise OverlapError(f"{TRANSFER_BYTES}: the program states no barrier intervals")
    start: Dict[int, int] = {}  # per load, its first interval
    place: List[Tuple[int, int]] = []
    for stage, q in zip(stages, at):
        load = batch_load(stage)
        load = -1 if load is None else load
        place.append((load, number[q] - start.setdefault(load, number[q])))
    out: List[Transfer] = []
    for node, width, made, _own, spans in stage_group_reads(stages, stage_groups(stages)):
        slot = input_slot(stages[made])
        value = (0 if slot is None else int(slot.slot), node, width)
        out.append(Transfer(*value, place[made][0], place[made][1] + 1, False))
        out.extend(Transfer(*value, place[first][0], place[first][1] - 1, True) for _group, first, _last in spans)
    return tuple(sorted(out, key=lambda t: (t.load, t.interval, t.into, t.slot, t.node)))
