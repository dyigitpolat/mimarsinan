"""A candidate's passes, one row per (planned pass, segment)."""

from __future__ import annotations

from itertools import accumulate
from typing import Any, Dict, List, Optional, Sequence, Tuple
from mimarsinan.chip_simulation.stage_timesteps import semantics_program_steps
from mimarsinan.deployment_record.build.pass_carry import (  # the candidate's carry census: re-exported
    candidate_carry_census as candidate_carry_census, candidate_transfers,
)
from mimarsinan.deployment_record.build.payload_sizes import (  # the candidate's one programming census and its type
    CandidateProgramming as CandidateProgramming, candidate_programming_census as candidate_programming_census,
    pass_program_bytes as pass_program_bytes,
)
from mimarsinan.deployment_record.build.producer_census import (
    candidate_operand_cells, candidate_operand_only, operand_cells_per_tile,
    operand_only_tiles, producer_split,
)
from mimarsinan.deployment_record.build.write_census import (
    BoundaryWidths, PassRow, ProgramPasses,
)
from mimarsinan.mapping.noc.fragments import delayed_carry_wires, execution_stage_latencies, spec_segments
from mimarsinan.mapping.noc.stages import execution_stage_depths, program_stage_wiring
from mimarsinan.mapping.support.period_census import (
    resident_core_indices,
)
from mimarsinan.mapping.support.schedule.pass_carry import (
    carried_softcore_spans,
)
from mimarsinan.mapping.support.wavefront_stages import (
    program_groups)
from mimarsinan.deployment_record.build.program_census.pass_rows import _split_widths


#: Why each plane that cannot see operand regions states none (N2): its write terms refuse under an operand core type.
CANDIDATE_OPERANDS_UNSTATED = ("the candidate plane does not lower products onto operand cores (they stay host ops "
                               "there), so it states no operand regions")


def candidate_program_passes(softcores: Sequence[Any], noc: Any, *, semantics: Any,
                             timesteps: Optional[int], dynamic_banks=None) -> Optional[ProgramPasses]:
    """A candidate's passes, one row per (planned pass, segment), with the spiking rule's steps; ``dynamic_banks``
    (the program's bound banks) states its operand regions, None that the plane does not lower products.

    A hard core a shape-only pack shares between segments belongs to its lowest segment, so no core
    is counted twice (the builder never shares one). ``semantics`` duck-types the executed-window
    branch (``retimed``, ``is_cycle``, ``is_cascade``, ``latency_group_count``, ``chip_latency``).
    A pass program that states each core's ``core_geometry`` (axons, neurons) types its cores;
    otherwise the census types them only on a chip of one core type. One entry per physical tile (its cells, sign
    rows and operand cells), a fused core's members per ``PassProgram.core_tile_cells``.
    """
    if noc is None:
        return None
    runs = getattr(noc, "runs", None)
    segment_of = spec_segments(softcores, runs)
    wiring = None if noc.census is None else program_stage_wiring(softcores, noc.census, runs)  # once, not per pass
    pass_slots, intervals = getattr(noc, "pass_slots", None), getattr(noc, "pass_intervals", None)
    rows: List[PassRow] = []
    held: List[int] = []  # per core of the last load, its first tile
    position: Dict[Tuple[int, int], int] = {}
    for index, (placements, program) in enumerate(zip(noc.pass_placements, noc.pass_programs)):
        kept = resident_core_indices(program, program.cores)
        geometry = getattr(program, "core_geometry", None)
        signs = tuple(getattr(program, "core_sign_rows", ()) or ())
        split = getattr(program, "core_tile_cells", ())  # one row entry per physical tile (a fused core's members)
        split_signs = getattr(program, "core_tile_sign_rows", ())
        owner: Dict[int, int] = {}
        for softcore, hardcore in placements:
            previous = owner.get(hardcore)
            owner[hardcore] = segment_of[softcore] if previous is None else min(previous, segment_of[softcore])
        dark = frozenset(getattr(program, "dark_cores", None) or ())  # [U-F4] loaded by the pass, unused by it
        owner.update({h: min(owner.values()) for h in dark})
        inputs = None if pass_slots is None else pass_slots[index]  # [thru:w3] each placement's input slot
        for segment in sorted({segment_of[softcore] for softcore, _ in placements}):
            cores = sorted(h for h, s in owner.items() if s == segment)
            own = [[pl for pl in placements if segment_of[pl[0]] == segment]]
            wave, retimed = (bool(getattr(program, "wavefront", False)),), bool(semantics.retimed)
            latencies = execution_stage_latencies(softcores, own, retimed=retimed, runs=runs, transparent=wave,
                                                  segment_of=segment_of)
            depths = execution_stage_depths(softcores, own, retimed=retimed, census=noc.census, runs=runs,
                                            transparent=wave, program=wiring)  # [U-LIF2 W11] depth from the wiring
            position[(index, segment)] = len(rows)
            tiles = [split[h] if split else (program.core_cells[h],) for h in cores]
            first = list(accumulate((len(t) for t in tiles), initial=0))[:-1]
            on = getattr(program, "core_ordinals", None)
            held = held if program.resident else first
            operand = operand_cells_per_tile(
                candidate_operand_cells(softcores, placements, cores, dynamic_banks or ()), tiles)
            rows.append(PassRow(
                segment_index=segment, resident=bool(program.resident),
                **producer_split([int(c) for t in tiles for c in t], operand),
                operand_only_cores=operand_only_tiles(
                    candidate_operand_only(softcores, placements, cores, dynamic_banks or ()), tiles),
                marks=frozenset(first[i] + j for i, h in enumerate(cores) if h in kept for j in range(len(tiles[i]))),
                dark=frozenset(first[i] + j for i, h in enumerate(cores) if h in dark for j in range(len(tiles[i]))),
                core_extents=None,
                compute_steps=semantics_program_steps(semantics, latencies, depths, timesteps),
                stage_latencies=tuple(latencies),
                core_types=None if geometry is None else tuple(  # a fused core's members are of one type
                    (int(geometry[h][0]) // len(t), int(geometry[h][1])) for h, t in zip(cores, tiles) for _ in t),
                core_sign_rows=tuple(r for h, t in zip(cores, tiles) for r in (
                    split_signs[h] if split_signs else (int(signs[h]),) + (0,) * (len(t) - 1))) if signs else (),
                slots=None if inputs is None else frozenset(
                    int(b) for (spec, _core), b in zip(placements, inputs) if segment_of[spec] == segment),
                interval=None if intervals is None else int(intervals[index]),
                ordinals=None if on is None else tuple(held[on[h]] + j for h, t in zip(cores, tiles) for j in range(len(t))),
            ))
    widths: Tuple[BoundaryWidths, ...] = ()
    onchip: Tuple[BoundaryWidths, ...] = ()
    if noc.census is not None:
        widths, onchip = _split_widths(
            carried_softcore_spans(softcores, noc.pass_placements, noc.census.pair_wires, segment_of,
                                   getattr(noc, "pass_slots", None)),
            delayed_carry_wires(softcores, noc), program_groups(noc.pass_programs),
            lambda node, made: position[(made, segment_of[node])])
    return ProgramPasses(rows=tuple(rows), boundary_widths=widths, onchip_boundary_widths=onchip,
                         transfers=candidate_transfers(softcores, noc),
                         operands_unstated=None if dynamic_banks is not None else CANDIDATE_OPERANDS_UNSTATED)
