"""A built program's passes and its per-boundary carried widths."""

from __future__ import annotations

from itertools import accumulate
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple
from mimarsinan.deployment_record.build.pass_carry import (  # the candidate's carry census: re-exported
    candidate_carry_census as candidate_carry_census,
)
from mimarsinan.deployment_record.build.payload_sizes import (  # the candidate's one programming census and its type
    CandidateProgramming as CandidateProgramming, candidate_programming_census as candidate_programming_census,
    core_sign_rows, pass_program_bytes as pass_program_bytes,
)
from mimarsinan.deployment_record.build.producer_census import (
    operand_cells_by_core, operand_cells_per_tile,
    operand_only_by_core, operand_only_tiles, producer_split,
)
from mimarsinan.deployment_record.build.write_census import (
    PassRow, ProgramPasses, stage_latency,
)
from mimarsinan.mapping.crossbar_utilization import CoreOccupancy
from mimarsinan.mapping.packing.residency_tiles import expand_to_tiles, tile_rows
from mimarsinan.mapping.support.period_census import (
    SCHEDULE_RESIDENT_CORES, resident_core_indices,
)
from mimarsinan.mapping.support.schedule.pass_carry import (
    carried_wire_spans, delayed_input_slices, pass_positions, program_transfers,
)
from mimarsinan.mapping.support.overlap import stated_overlap
from mimarsinan.mapping.support.barrier_intervals import barrier_interval
from mimarsinan.mapping.support.wavefront_stages import (
    SCHEDULE_CORE_ORDINALS, PassUnion, dark_cores, input_slot, pass_union, stage_groups)
from mimarsinan.deployment_record.build.program_census.pass_rows import _split_widths


def mapping_program_passes(hybrid_mapping: Any) -> ProgramPasses:
    """A built program's passes (record plane at build time) with its per-boundary carried widths.

    A build runs no simulation, so compute steps are unstated (the value rule's window reads the
    stage latencies instead).
    """
    stages = hybrid_mapping.stages
    banks = getattr(hybrid_mapping, "dynamic_bank_bindings", None) or {}
    rows: List[PassRow] = []
    held: List[int] = []  # per core of the last load, its first tile
    position: Dict[int, int] = {}
    for members in _neural_passes(stages):
        union, stage, slots = _stage_union(stages, members)
        cores = [stages[members[m]].hard_core_mapping.cores[i] for m, i in union.cores]
        occupancy = [CoreOccupancy.from_hard_core(c) for c in cores]

        def per_core(values_of) -> list:  # a per-core figure of each member, at the pass's cores
            values = [values_of(stages[index]) for index in members]
            return [values[m][i] for m, i in union.cores]

        operand = per_core(lambda s: operand_cells_by_core(s.hard_core_mapping, banks)) if banks else [0] * len(cores)
        span = stage_latency([getattr(c, "latency", None) for c in cores])
        latencies = None if span is None else (span,)
        position.update({index: len(rows) for index in members})
        tiles = [tuple((int(a), o.neurons_physical) for a in getattr(c, "fused_component_axons", None) or ())
                 or ((o.axons_physical, o.neurons_physical),) for c, o in zip(cores, occupancy)]
        pinned = per_core(lambda s: [h in resident_core_indices(s, len(s.hard_core_mapping.cores))
                                     if getattr(s, SCHEDULE_RESIDENT_CORES, None) is not None else False
                                     for h in range(len(s.hard_core_mapping.cores))])
        cells, marks, extents, types = expand_to_tiles(  # one entry per physical tile (a fused core's members)
            [(o.cells_used, (o.axons_used, o.neurons_used), t) for o, t in zip(occupancy, tiles)],
            frozenset(h for h, pin in enumerate(pinned) if pin))
        only = operand_only_tiles(per_core(lambda s: operand_only_by_core(s.hard_core_mapping, banks)), tiles) \
            if banks else frozenset()
        dark = expand_to_tiles([(0, None, t) for t in tiles], union.dark)[1]  # [U-F4]
        operand = operand_cells_per_tile(operand, tiles)
        if union.loader is not None:
            held = list(accumulate((len(t) for t in tiles), initial=0))[:-1]
        rows.append(PassRow(
            segment_index=int(stage.schedule_segment_index if stage.schedule_segment_index is not None
                              else len(rows)),
            resident=union.loader is None,
            **producer_split(cells, operand), operand_only_cores=only, marks=marks, core_extents=extents,
            compute_steps=None, stage_latencies=latencies, core_types=types, dark=dark,
            core_sign_rows=tuple(r for c, o, t in zip(cores, occupancy, tiles)
                                 for r in tile_rows(core_sign_rows(c, o), t)),
            slots=slots, interval=barrier_interval(stage), ordinals=None if union.ordinals is None else tuple(
                held[o] + j for o, t in zip(union.ordinals, tiles) for j in range(len(t))),
        ))
    widths, onchip = _split_widths(carried_wire_spans(stages), delayed_input_slices(stages), stage_groups(stages),
                                   lambda _node, index: position[index])
    return ProgramPasses(rows=tuple(rows), boundary_widths=widths, onchip_boundary_widths=onchip,
                         transfers=program_transfers(stages), overlap=stated_overlap(hybrid_mapping))


def _neural_passes(stages: Sequence[Any]) -> List[List[int]]:
    """[thru:w3] The neural stages' indices grouped as the passes they run as: each stage its own pass, or under the
    batch pipeline the stages of one (segment, pass index), one per input slot, as one (``pass_positions``)."""
    neural = [index for index, stage in enumerate(stages) if stage.kind == "neural"]
    positions = pass_positions(stages)
    if positions is None:
        return [[index] for index in neural]
    groups: Dict[int, List[int]] = {}
    for index in neural:
        groups.setdefault(positions[index], []).append(index)
    return [groups[p] for p in sorted(groups)]


def _stage_union(stages: Sequence[Any], members: Sequence[int]) -> Tuple[PassUnion, Any, Optional[FrozenSet[int]]]:
    """[thru:w3] One pass's stages as one pass (``pass_union``), its leading stage (the loading one, else the first)
    and the input slots it serves (None without the batch pipeline)."""
    union = pass_union([(len(stages[i].hard_core_mapping.cores), getattr(stages[i], SCHEDULE_CORE_ORDINALS, None),
                         dark_cores(stages[i]), bool(getattr(stages[i], "schedule_weights_resident", False)))
                        for i in members])
    slots = [input_slot(stages[i]) for i in members]
    lead = stages[members[union.loader if union.loader is not None else 0]]
    return union, lead, None if any(s is None for s in slots) else frozenset(int(s.slot) for s in slots if s is not None)
