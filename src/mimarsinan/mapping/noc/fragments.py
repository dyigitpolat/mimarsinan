"""Per-pass softcore placements + wire census — a candidate's NoC fragments."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from mimarsinan.mapping.layout.layout_packer import pack_layout
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.noc.pass_program import PassProgram, packed_pass_program
from mimarsinan.mapping.noc.wavefront_fragments import pinned_layers, wavefront_passes
from mimarsinan.mapping.noc.wire_census import LayoutWireCensus, timed_wires
from mimarsinan.mapping.packing.infeasibility_proofs import CoreCapacityRefusal
from mimarsinan.mapping.packing.pass_timing import project_planned_passes
from mimarsinan.mapping.noc.stages import (  # the stage rules, re-exported
    execution_stage_latencies as execution_stage_latencies, execution_stage_placements as execution_stage_placements,
    spec_segments as spec_segments)
from mimarsinan.mapping.platform.mapping_structure import ResidencyPlanError
from mimarsinan.mapping.support.carried_softcore_spans import softcore_group_reads
from mimarsinan.mapping.support.group_carry import group_reloads
from mimarsinan.mapping.support.pipelined_multiplexing import census_producers
from mimarsinan.mapping.support.wavefront_stages import program_groups
from mimarsinan.mapping.support.plan_declarations import stationary_layers
from mimarsinan.mapping.support.residency_rules import (
    ProgramGraph, fit_rule_applies, unscheduled_pack_holds)
from mimarsinan.mapping.support.schedule.pass_planner import plan_program_passes
from mimarsinan.mapping.support.schedule.residency_composition import ResidencyComposition, ShapeOnlyResidency
from mimarsinan.mapping.packing.residency_tiles import CoreTiles
from mimarsinan.mapping.noc.resident_programs import (
    _pinned_programs as _pinned_programs, _resident_programs as _resident_programs)


@dataclass(frozen=True)
class LayoutNocFragments:
    """Shape-only pass structure of one candidate.

    ``pass_placements``: per pass, ``(global softcore index, hardcore index)`` for every placed unit (fragments repeat
    their origin). ``census``: the distinct-wire counts of the walked graph. ``pass_programs``: per pass, the
    occupied-core payload census and its residency. Together with the candidate's resolved floorplan and declared
    activity these are everything the NoC, latency and programming models need.
    """

    pass_placements: Tuple[Tuple[Tuple[int, int], ...], ...]
    #: None when no traffic axis asked for it — the placements (cheap) are
    #: always produced because the LATENCY model needs the pass structure.
    census: Optional[LayoutWireCensus]
    pass_programs: Tuple[PassProgram, ...] = ()
    #: [R3] Per-EXECUTION-STAGE placements (stage-local hardcore indices) —
    #: what the runner actually maps; None until the caller that knows the
    #: firing semantics derives them (``execution_stage_placements``).
    stage_placements: Optional[Tuple[Tuple[Tuple[int, int], ...], ...]] = None
    #: [U1 W9] Per spec, the builder segment (IR run, ``spec_runs``) the passes were planned in; None: planned by
    #: the specs' depth segments (no runs stated, or [fix_b] a declared plan's composition, which plans on them).
    #: Every consumer of the fragments reads this one segmentation (``spec_segments``).
    runs: Optional[Tuple[int, ...]] = None
    #: [U-PP P-1] ``(pass_count, sync_count)`` of the program these passes are, by the sealed record's rule
    #: (``from_mapping._pass_census``): the planner's passes per segment (passes, passes less segments) when the
    #: program is the planner's; (0, 0) for the single pool (no scheduling, or [fix_b] the fit rule), whose stages
    #: carry no pass index. None where no planner stated it (fragments built by hand).
    schedule_census: Optional[Tuple[int, int]] = None
    #: [thru:w3] Under the batch pipeline, per pass the input slot of each of its placements (``pass_placements``
    #: order): a run serves B inputs, and each placement is one input's instance. None: one input per run.
    pass_slots: Optional[Tuple[Tuple[int, ...], ...]] = None
    #: Under a declared ``products_per_barrier``, per pass its barrier interval over the program; None: one per pass.
    pass_intervals: Optional[Tuple[int, ...]] = None


def collect_noc_fragments(
    *,
    softcores: Sequence[LayoutSoftCoreSpec],
    core_types: Sequence[LayoutHardCoreType],
    census: Optional[LayoutWireCensus],
    allow_scheduling: bool, allow_neuron_splitting: bool, allow_coalescing: bool,
    max_schedule_passes: int,
    residency_plan: Optional[dict] = None,
    program: Optional[ProgramGraph] = None,
    runs: Optional[Sequence[int]] = None,
    declared_cores: Sequence[Mapping[str, Any]] = (),
    position_multiplexing: Optional[bool] = None,
    pipelined_multiplexing: Optional[bool] = None,
    multiplexed_layers: Optional[Sequence[int]] = None,
    layer_replication: Optional[bool] = None,
    wavefront_group_cores: Optional[int] = None,
    batch_pipeline_slots: Optional[int] = None,
    carry_input_slots: Optional[int] = None,
    layer_copies: Optional[Mapping[str, Any]] = None,
    wavefront_group_ends: Optional[Sequence[int]] = None,
    products_per_barrier: Optional[int] = None,
    unshared_layers_share_passes: Optional[bool] = None,
) -> LayoutNocFragments:
    """Place every pass of the candidate program and seal the placements.

    Consumes the ONE planner ``compute_mapping_stats`` and the builder consume [U1] but packs EVERY pass — the NoC
    estimate needs all placements, not just the worst pass's census. Cross-pass producer/consumer pairs are carry
    traffic, not mesh traffic; the estimator excludes them by pass membership. [E85] A declared ``residency_plan`` is
    planned with the walk's ``program`` graph, under the builder's refusal rules. [U1 W9] With the walk's ``runs``
    (``spec_runs``; read off ``program``, else [fix_b] the census, when not given) the specs are grouped by the
    builder's segments and each is planned as the builder plans it; without them by their depth segments, which
    equals the builder wherever the two segmentations group the specs alike (every tier-0 template); the fragments
    state the segments planned (``runs``). [fix_b] Where U1's passes are not pinned (they do not fit the pool side
    by side) while the program's unscheduled pack holds on the declared pool (``unscheduled_pack_holds``), that pack
    is the program, pinned, as the builder builds its single pool (``hybrid_build_fit``); [fix_c] likewise under a
    declared plan whose passes are not pinned whole (``fit_rule_applies``: every plan but the stateless baseline).
    [E-3] With the runs, that unscheduled pack is the builder's single pool (``pack_layout(runs=...)``: segment by
    segment from one pool), and the fit's program is one pinned pass per segment on the segment's own cores, as the
    builder's single pool runs one stage per segment. [E-3, targeted pass] On a chip without scheduling the one
    planned pass is packed as that single pool too (``pack_layout(runs=...)``; one execution stage per segment, each
    on its segment's cores, pinned by the builder's rule ``fit_pins``), so ``compute_mapping_stats``, these fragments
    and the builder judge one program, or refuse by one name (``CoreCapacityRefusal``).
    [CL-SG] ``declared_cores`` (the platform's ``cores``) signs each packed core of a per-axon type
    (``carries_sign_register``): its used rows ride the pass program for the payload rule. [U-PP P-1] The fragments
    state their program's schedule census (``schedule_census``), the one every candidate quantity of the passes reads.
    [thru:k] The layer copies' keys reach the one planner as the builder's do, [thru:w2] as do the batch pipeline's.
    """
    softcores = list(softcores)
    runs = runs if runs is not None else walk_runs(program, len(softcores))
    runs = runs if runs is not None or census is None else census.spec_runs
    runs = None if runs is None else tuple(int(r) for r in runs)
    global_index = {id(sc): i for i, sc in enumerate(softcores)}
    if residency_plan is not None and not allow_scheduling:
        raise ResidencyPlanError("residency_plan is declared but allow_scheduling is not")
    residency: Optional[ResidencyComposition] = None
    schedule_census = (0, 0)  # [U-PP P-1] the single pool's, until the planner's program stands

    if allow_scheduling:
        plan = plan_program_passes(
            softcores, core_types, allow_coalescing=allow_coalescing, allow_splitting=allow_neuron_splitting,
            max_schedule_passes=max_schedule_passes,
            residency=None if residency_plan is None else ShapeOnlyResidency(residency_plan, census, program),
            runs=runs,
            position_multiplexing=position_multiplexing,
            pipelined_multiplexing=pipelined_multiplexing,
            producers=census_producers(census, len(softcores)) if pipelined_multiplexing else None,
            multiplexed_layers=multiplexed_layers,
            layer_replication=layer_replication, wavefront_group_cores=wavefront_group_cores,
            batch_pipeline_slots=batch_pipeline_slots, carry_input_slots=carry_input_slots,
            layer_copies=layer_copies, wavefront_group_ends=wavefront_group_ends,
            products_per_barrier=products_per_barrier,
            unshared_layers_share_passes=unshared_layers_share_passes,
        )
        residency = plan.residency
        if not plan.feasible:  # [W04] the capacity refusal both planes name
            raise CoreCapacityRefusal(f"NoC fragments need a schedulable candidate; segment(s) "
                                      f"{list(plan.infeasible_segments())} hold a softcore no pass can pack")
        pass_lists = [list(chunk) for chunk in plan.pass_lists]
        schedule_census = (int(plan.total_pass_count), int(plan.sync_count))
        input_slots, intervals = _input_slots(plan), plan.pass_intervals
        # Residency is a per-SEGMENT question: only a segment whose passes
        # the residency composition produced keeps weights installed.
        pass_resident = list(plan.resident_flags)
        kept = stationary_layers(layer_copies)  # [partition]
        layouts = wavefront_passes(plan, softcores, global_index, core_types, allow_neuron_splitting,
                                   allow_coalescing, declared_cores, _core_operand_axons, kept)
    else:
        pass_lists = [softcores]
        pass_resident = [False]
        layouts, kept = {}, ()
        input_slots = intervals = None
    # [E-3, targeted pass] Without scheduling the one planned pass is packed as the builder's single pool (segment by
    # segment from one pool, ``pack_layout(runs=...)``), the pack ``compute_mapping_stats`` judges.
    pass_runs = [runs] if not allow_scheduling and runs is not None else None
    per_pass, programs, slots = _placed_passes(pass_lists, pass_resident, global_index, core_types, residency,
                                               allow_neuron_splitting, allow_coalescing, declared_cores, pass_runs,
                                               layouts, input_slots, kept)
    fit = allow_scheduling and fit_rule_applies(residency_plan) and not all(
        p.schedule_resident_cores == frozenset(range(p.cores)) for p in programs) and unscheduled_pack_holds(
        pack_layout(softcores=softcores, core_types=core_types, allow_neuron_splitting=allow_neuron_splitting,
                    allow_coalescing=allow_coalescing, runs=runs), core_types)
    if fit:  # [fix_b, fix_c] the fit rule, under U1 and every declared plan but the stateless baseline
        per_pass, programs = _single_pool_passes(softcores, runs, global_index, core_types, allow_neuron_splitting,
                                                 allow_coalescing, declared_cores)
        slots = intervals = None
    return LayoutNocFragments(
        pass_placements=tuple(per_pass), census=census, pass_programs=tuple(programs),
        runs=None if residency_plan is not None and not fit else runs,
        schedule_census=(0, 0) if fit else schedule_census, pass_slots=slots, pass_intervals=intervals)


def _input_slots(plan: Any) -> Optional[List[Tuple[int, ...]]]:
    """[thru:w3] Per planned pass, the input slot of each of its specs (``SegmentPassPlan.input_slots``, segment by
    segment), or None where no segment plans input slots (one input per run)."""
    if all(getattr(segment, "input_slots", None) is None for _sid, segment in plan.segments):
        return None
    return [tuple(int(b) for b in slots) for _sid, segment in plan.segments for slots in segment.input_slots]


def _placed_passes(pass_lists, pass_resident, global_index, core_types, residency, allow_neuron_splitting,
                   allow_coalescing, declared_cores, pass_runs=None, layouts=None, input_slots=None, stationary=()
                   ) -> Tuple[List[Tuple[Tuple[int, int], ...]], List[PassProgram], Optional[Tuple]]:
    """Every planned pass packed with its placements, and its programs (``packed_pass_program``: per physical tile
    its cells and signed rows, per core its geometry) with the residency marks. ``pass_runs`` (per pass, its specs'
    builder segments, or None): [E-3, targeted pass] a pass packed as the builder's single pool. [U-F4] ``layouts``:
    the wavefront passes, placed on their group's layout (``wavefront_fragments``). [thru:w3] ``input_slots`` (per
    pass, each spec's input slot, or None): the third value states each placement's slot (None without them).
    ``stationary``: [partition] the layers whose cores stay over the whole program, pinned in every pass."""
    per_pass: List[Tuple[Tuple[int, int], ...]] = []
    programs: List[PassProgram] = []
    pass_types: List[Tuple[CoreTiles, ...]] = []
    slots: List[Tuple[int, ...]] = []
    for index, (pass_softcores, resident) in enumerate(zip(pass_lists, pass_resident)):
        if layouts and index in layouts:
            placed, placed_program, placed_tiles, placed_slots = layouts[index]
            per_pass.append(placed)
            programs.append(placed_program)
            pass_types.append(placed_tiles)
            slots.append(placed_slots or ())
            continue
        pack = pack_layout(
            softcores=pass_softcores, core_types=core_types,
            allow_neuron_splitting=allow_neuron_splitting,
            allow_coalescing=allow_coalescing,
            collect_placements=True,
            runs=None if pass_runs is None else pass_runs[index],
        )
        if not pack.feasible or pack.placements is None:
            raise CoreCapacityRefusal(f"NoC fragments: a planned pass does not pack ({pack.error})")
        per_pass.append(tuple(
            (global_index[id(pass_softcores[local])], hardcore)
            for local, hardcore in pack.placements
        ))
        if input_slots is not None:
            slots.append(tuple(input_slots[index][int(local)] for local, _hardcore in pack.placements))
        pass_program, tiles = packed_pass_program(pack.used_core_snapshots or (), resident=bool(resident),
                                                  core_types=core_types, declared_cores=declared_cores,
                                                  operand_axons=_core_operand_axons(pass_softcores, pack))
        if stationary:
            pass_program = pinned_layers(pass_program, pack.placements, pass_softcores, stationary, f"pass {index}")
        programs.append(pass_program)
        pass_types.append(tiles)
    return (per_pass, _resident_programs(programs, pass_types, residency, core_types, bool(stationary)),
            None if input_slots is None else tuple(slots))


def _single_pool_passes(softcores, runs, global_index, core_types, allow_neuron_splitting, allow_coalescing,
                        declared_cores) -> Tuple[List[Tuple[Tuple[int, int], ...]], List[PassProgram]]:
    """[E-3] The fit's program: the builder's single pool, one pass per segment (one co-pack without runs), each on
    the cores of its segment in one segment-by-segment pack of the declared pool, every core pinned (the pack holds
    on the pool, so its passes fit side by side)."""
    if runs is None:
        per_pass, programs, _slots = _placed_passes([softcores], [False], global_index, core_types, None,
                                                    allow_neuron_splitting, allow_coalescing, declared_cores)
    else:
        pack = pack_layout(softcores=softcores, core_types=core_types, allow_neuron_splitting=allow_neuron_splitting,
                           allow_coalescing=allow_coalescing, collect_placements=True, runs=runs)
        if not pack.feasible or pack.placements is None or pack.segment_cores is None:
            raise CoreCapacityRefusal(f"NoC fragments: the single pool does not pack ({pack.error})")
        snapshots = tuple(pack.used_core_snapshots or ())
        per_pass, programs, start = [], [], 0
        for count in pack.segment_cores:
            per_pass.append(tuple((origin, core - start) for origin, core in pack.placements
                                  if start <= core < start + count))
            port = _core_operand_axons(softcores, pack)
            program, _tiles = packed_pass_program(snapshots[start:start + count], resident=False,
                                                  core_types=core_types, declared_cores=declared_cores,
                                                  operand_axons=port[start:start + count])
            programs.append(program)
            start += count
    return per_pass, [replace(p, schedule_resident_cores=frozenset(range(p.cores))) for p in programs]


def _core_operand_axons(softcores: Sequence[LayoutSoftCoreSpec], pack: Any) -> Tuple[int, ...]:
    """[U-E2 H-1] Per packed core, the fused-add operand rows of the specs placed on it (each placed fragment keeps
    its spec's rows, as a built core sums its soft cores'); () where no spec carries any."""
    if not any(int(s.operand_axons) for s in softcores):
        return ()
    port = [0] * len(pack.used_core_snapshots or ())
    for origin, core in pack.placements or ():
        port[int(core)] += int(softcores[int(origin)].operand_axons)
    return tuple(port)


def delayed_carry_wires(softcores: Sequence[LayoutSoftCoreSpec], frag: LayoutNocFragments,
                        runs: Optional[Sequence[int]] = None) -> Tuple[Tuple[int, int, int], ...]:
    """[U1 W10] ``(producer, width, consuming pass)`` per delayed carried slice the builder adds beyond one per
    producer and pass: each crosses the chip boundary once more (the boundary-in term). ``runs``: the fragments'
    own when not given. [thru:w3] Under the batch pipeline each input slot's passes are projected apart (a slot's
    instances read only its slot's values). Where passes share barriers, a value that several wavefront groups read is
    loaded once per group (``group_reloads``)."""
    if frag.census is None:
        return ()
    segments = spec_segments(softcores, getattr(frag, "runs", None) if runs is None else runs)
    widths = [int(s.output_count) for s in softcores]
    slots = getattr(frag, "pass_slots", None)
    members = [[[i for i, _ in p] for p in frag.pass_placements]] if slots is None else [
        [[i for (i, _), b in zip(p, ps) if b == slot] for p, ps in zip(frag.pass_placements, slots)]
        for slot in sorted({b for ps in slots for b in ps})]
    out = []
    for passes in members:
        projection = project_planned_passes(widths, passes, timed_wires(frag.census), segments)
        out += [(p, w, q) for q, extra in enumerate(projection.extra_slices) for p, w in extra]
    if getattr(frag, "pass_intervals", None) is not None:
        out += group_reloads(softcore_group_reads(softcores, frag.pass_placements, frag.census.pair_wires, segments, slots,
                                                  program_groups(frag.pass_programs)))
    return tuple(out)


def walk_runs(program: Optional[ProgramGraph], count: int) -> Optional[Tuple[int, ...]]:
    """Per spec, its IR-run segment read off the walk's program graph (``ProgramGraph.spec_runs``); None without one."""
    return None if program is None else program.spec_runs(count)
