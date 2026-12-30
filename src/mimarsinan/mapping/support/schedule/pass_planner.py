"""One pass planner for every plane: residency-first, capacity fallback.

[U1] The ``schedule_policy`` enum is retired. Weight programming is the primary scheduling objective (owner
directive): whenever the bank-clustered law composes a residency streaming for a segment — every core reads a shared
bank, one latency level, every chunk packs — that composition IS the schedule; everything else takes the validated
capacity split. The shape-only answer (search candidates, wizard preview, agent introspection) and the hard-core
builder both consume THIS planner, so the composed program cannot fork between planes. Pass-count dominance was
deliberately rejected: a fitting flat pack programs one bank copy PER INSTANCE, while the residency composition programs
only the resident set — fewer programmed copies always, with pass inflation bounded by ``max_schedule_passes`` (the
law's floor) and its sync cost priced where schedules are priced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from mimarsinan.mapping.packing.canonical import OPERAND_ROLE
from mimarsinan.mapping.platform.mapping_structure import (
    PositionMultiplexingError, products_between_barriers, refuse_batch_slots, refuse_layers_with_copies,
    refuse_slots_beside_operands, unshared_layers_join)
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.support.barrier_intervals import plan_intervals, program_intervals, slot_turn_plan
from mimarsinan.mapping.support.pipelined_multiplexing import (
    WavefrontPlan, pipelined_segment_passes, refuse_layer_copies, segment_producers)
from mimarsinan.mapping.support.position_multiplexing import layer_shares, multiplexed_segment_passes, shares_a_bank
from mimarsinan.mapping.support.segment_keys import refuse_ends_outside_a_wavefront, resolve_segment_keys
from mimarsinan.mapping.support.stationary_cores import StationaryCores, refuse_reloaded_stationary
from mimarsinan.mapping.support.wavefront_groups import segment_levels
from mimarsinan.mapping.support.schedule.bank_clustered_law import placement_regions_hold
from mimarsinan.mapping.support.schedule.residency_composition import (
    ResidencyComposition, ShapeOnlyResidency, compose_shape_only_program)
from mimarsinan.mapping.support.schedule.schedule_budget import declared_core_budget
from mimarsinan.mapping.support.schedule.schedule_partitioner import estimate_passes_for_layout_validated
from mimarsinan.mapping.support.pass_rules import (
    resident_passes as resident_passes,
    compute_schedule_sync_count as compute_schedule_sync_count,
    _has_intra_segment_dependency as _has_intra_segment_dependency,
    bank_clustered_layout_passes as bank_clustered_layout_passes,
)


@dataclass(frozen=True)
class SegmentPassPlan:
    """One segment's composed passes and how they were composed."""

    pass_lists: Tuple[Tuple[LayoutSoftCoreSpec, ...], ...]
    feasible: bool
    residency_applied: bool
    #: [W02] Under position multiplexing, per pass: True where it programs its weights (a run's first pass).
    run_heads: Optional[Tuple[bool, ...]] = None
    #: [U-F4] Under pipelined position multiplexing, the wavefront composition (groups, each spec's pass).
    wavefront: Optional[WavefrontPlan] = None
    #: [thru:w2] Under a declared ``batch_pipeline_slots``: B, and per pass the input slot of each of its specs
    #: (``pass_lists[q][k]`` serves input slot ``input_slots[q][k]``). None undeclared (one input per run).
    slots: Optional[int] = None
    input_slots: Optional[Tuple[Tuple[int, ...], ...]] = None
    #: Under a declared ``products_per_barrier``, per pass its barrier interval (``barrier_intervals``); None undeclared.
    intervals: Optional[Tuple[int, ...]] = None

    @property
    def pass_count(self) -> int:
        return len(self.pass_lists)

    @property
    def barrier_count(self) -> int:
        """The barriers inside the segment: one between any two passes, or between any two stated intervals."""
        return max(self.pass_count - 1, 0) if self.intervals is None else max(self.intervals, default=0)

    @property
    def resident_flags(self) -> Tuple[bool, ...]:
        if self.run_heads is not None:
            return tuple(not head for head in self.run_heads)
        return resident_passes(self.pass_count, policy_applied=self.residency_applied)


def plan_segment_passes(
    softcores: Sequence[LayoutSoftCoreSpec],
    budget: int,
    *,
    core_types: Sequence[LayoutHardCoreType],
    allow_coalescing: bool = False,
    allow_splitting: bool = False,
    max_schedule_passes: int = 8,
    coalescing_group_ids: "Optional[Sequence[Optional[int]]]" = None,
    position_multiplexing: Optional[bool] = None,
    shares: Optional[Sequence[bool]] = None,
    pipelined_multiplexing: Optional[bool] = None,
    producers: Optional[Sequence[frozenset]] = None,
    layer_replication: Optional[bool] = None,
    wavefront_group_cores: Optional[int] = None,
    batch_pipeline_slots: Optional[int] = None,
    carry_input_slots: Optional[int] = None,
    layer_copies: Optional[Mapping[int, int]] = None,
    wavefront_group_ends: Optional[Sequence[int]] = None,
    stationary: Optional[StationaryCores] = None,
    products_per_barrier: Optional[int] = None,
    unshared_layers_share_passes: Optional[bool] = None,
) -> SegmentPassPlan:
    """One segment's passes: the residency composition whenever the law
    composes one and every chunk packs, else the validated capacity split.
    [W02] Declared ``position_multiplexing``: one copy per shared bank serves its instances
    in turn (``shares``: which instances read their bank's copy; default all); [U-F4] with ``pipelined_multiplexing``
    its levels share passes as a wavefront (``producers``: per spec, the segment positions it reads). [thru:w1] With
    ``layer_replication`` each wavefront group's free cores hold copies of its banks (``wavefront_group_cores``: the
    cores one copy of a group may take); a declaration it cannot serve refuses by name (``refuse_layer_copies``).
    [thru:w2] With ``batch_pipeline_slots`` B a run serves B inputs: they share each wavefront group's passes, and
    [thru:w5] every pass outside the wavefront serves them in turn under one load (``_slot_turns``), the pass budget
    counted per run; a B the chip cannot serve (``carry_input_slots``) refuses by name (``refuse_batch_slots``).
    [resident] ``layer_copies``: the resolved allotment of the layer copies (per perceptron index, the copies of each
    of its banks; ``resident_copies.resolve_layer_copies``), which replaces the fill rule in every wavefront group.
    [partition] ``wavefront_group_ends``: this segment's declared group ends, ``stationary``: its share of the
    program's stationary layers, whose cores every other group leaves alone (``segment_keys``). ``products_per_barrier``:
    the passes state the intervals between whose passes no barrier stands (``barrier_intervals``).
    ``unshared_layers_share_passes``: a layer whose weights serve one instance joins the wavefront groups.

    A composition that cannot pack is not the program deployment runs;
    it is declined rather than reported as an infeasible layout.
    ``coalescing_group_ids`` (aligned with *softcores*) keeps a coalesced
    wide-fan-in's fragments in ONE pass on the capacity path; [W04] absent, the
    specs' own groups (``coalescing_group_id``), so both planes keep them alike. A segment holding a dynamic
    operand bank's instances takes the capacity split (N2) whatever is declared: the shared copies are decided per
    segment. Its payload is another for every input, so ``batch_pipeline_slots`` refuses it by name.
    """
    refuse_layer_copies(layer_replication, wavefront_group_cores, pipelined_multiplexing, layer_copies, wavefront_group_ends)
    refuse_batch_slots(batch_pipeline_slots, carry_input_slots, pipelined_multiplexing)
    products = products_between_barriers(products_per_barrier, pipelined_multiplexing)
    join = unshared_layers_join(unshared_layers_share_passes, pipelined_multiplexing)
    if coalescing_group_ids is None and any(getattr(s, "coalescing_group_id", None) is not None for s in softcores):
        coalescing_group_ids = [getattr(s, "coalescing_group_id", None) for s in softcores]
    # N2: an operand bank's payload is rewritten every pass (design §2.7), so neither the residency composition nor
    # W02's one copy (whose later passes are weight-resident) holds one: its segment takes the capacity split.
    operand = any(getattr(s, "core_role", None) == OPERAND_ROLE for s in softcores)
    if operand:
        refuse_slots_beside_operands(batch_pipeline_slots)
    shared = bool(position_multiplexing) and not operand and shares_a_bank(softcores, shares)
    if shared and pipelined_multiplexing:
        if producers is None:
            raise PositionMultiplexingError("pipelined_multiplexing orders a segment's instances by the instances "
                                            "they read, and this plan was given no producers")
        wave = pipelined_segment_passes(
            softcores, core_types, producers=producers, budget=budget, allow_coalescing=allow_coalescing,
            allow_splitting=allow_splitting, max_schedule_passes=max_schedule_passes, shares=shares,
            coalescing_group_ids=coalescing_group_ids, layer_replication=layer_replication,
            wavefront_group_cores=wavefront_group_cores, batch_pipeline_slots=batch_pipeline_slots,
            carry_input_slots=carry_input_slots, layer_copies=layer_copies,
            wavefront_group_ends=wavefront_group_ends, stationary=stationary, products=products, unshared=join)
        return SegmentPassPlan(wave.pass_lists, wave.feasible, False, run_heads=wave.run_heads, wavefront=wave,
                               slots=wave.slots, input_slots=wave.entry_slots, intervals=wave.intervals)
    refuse_ends_outside_a_wavefront(wavefront_group_ends, softcores)
    levels = segment_levels(softcores)
    if stationary is not None:
        core_types = stationary.cores_of(levels)
        budget = declared_core_budget(core_types)

    def once(plan: SegmentPassPlan) -> SegmentPassPlan:
        refuse_reloaded_stationary(stationary, levels, sum(not kept for kept in plan.resident_flags), "a segment")
        return plan_intervals(slot_turn_plan(plan, batch_pipeline_slots, max_schedule_passes), softcores, producers,
                              products)

    if shared:
        mux = multiplexed_segment_passes(
            softcores, core_types, budget=budget, allow_coalescing=allow_coalescing, allow_splitting=allow_splitting,
            max_schedule_passes=max_schedule_passes, shares=shares, coalescing_group_ids=coalescing_group_ids)
        return once(SegmentPassPlan(mux.pass_lists, mux.feasible, False, run_heads=mux.run_heads))
    chunks = None if operand else bank_clustered_layout_passes(
        softcores, core_types, max_schedule_passes=max_schedule_passes)
    if chunks is not None and placement_regions_hold(
        chunks, core_types, allow_coalescing=allow_coalescing, allow_splitting=allow_splitting,
    ):
        return once(SegmentPassPlan(tuple(tuple(chunk) for chunk in chunks), feasible=True, residency_applied=True))

    if budget <= 0:
        return once(SegmentPassPlan(pass_lists=(tuple(softcores),), feasible=True, residency_applied=False))
    _, pass_lists, ok = estimate_passes_for_layout_validated(
        softcores, budget,
        max_hw_axons=max(ct.max_axons for ct in core_types) if core_types else 0,
        max_hw_neurons=max(ct.max_neurons for ct in core_types) if core_types else 0,
        allow_coalescing=allow_coalescing, allow_splitting=allow_splitting, core_types=core_types,
        coalescing_group_ids=coalescing_group_ids)
    return once(SegmentPassPlan(tuple(tuple(chunk) for chunk in pass_lists), feasible=ok, residency_applied=False))


@dataclass(frozen=True)
class ProgramPassPlan:
    """Every segment's plan, in segment order — the program the chip runs."""

    segments: Tuple[Tuple[int, SegmentPassPlan], ...]
    budget: int
    residency: Optional[ResidencyComposition] = None  # [E85] set under a declared residency_plan
    #: [resident] The allotment of the layer copies the program was planned with (per perceptron index, the copies of
    #: each of its banks), under a declared ``layer_copies``; None undeclared.
    copies: Optional[Dict[int, int]] = None

    @property
    def feasible(self) -> bool:
        return all(plan.feasible for _, plan in self.segments)

    @property
    def pass_lists(self) -> Tuple[Tuple[LayoutSoftCoreSpec, ...], ...]:
        return tuple(
            chunk for _, plan in self.segments for chunk in plan.pass_lists
        )

    @property
    def resident_flags(self) -> Tuple[bool, ...]:
        return tuple(
            flag for _, plan in self.segments for flag in plan.resident_flags
        )

    @property
    def per_segment_passes(self) -> Dict[int, int]:
        return {sid: max(plan.pass_count, 1) for sid, plan in self.segments}

    @property
    def total_pass_count(self) -> int:
        return sum(self.per_segment_passes.values())

    @property
    def sync_count(self) -> int:
        return sum(plan.barrier_count for _, plan in self.segments)

    @property
    def pass_intervals(self) -> Optional[Tuple[int, ...]]:
        """Per pass of ``pass_lists``, its barrier interval numbered over the program (None: a barrier per pass)."""
        return program_intervals((plan.pass_count, plan.intervals) for _, plan in self.segments)

    def infeasible_segments(self) -> Tuple[int, ...]:
        return tuple(sid for sid, plan in self.segments if not plan.feasible)


def plan_program_passes(
    softcores: Sequence[LayoutSoftCoreSpec],
    core_types: Sequence[LayoutHardCoreType],
    *,
    allow_coalescing: bool = False, allow_splitting: bool = False, max_schedule_passes: int = 8,
    residency: Optional[ShapeOnlyResidency] = None,
    runs: Optional[Sequence[int]] = None,
    position_multiplexing: Optional[bool] = None,
    pipelined_multiplexing: Optional[bool] = None,
    producers: Optional[Sequence[Collection[int]]] = None,
    multiplexed_layers: Optional[Collection[int]] = None,
    layer_replication: Optional[bool] = None,
    wavefront_group_cores: Optional[int] = None,
    batch_pipeline_slots: Optional[int] = None,
    carry_input_slots: Optional[int] = None,
    layer_copies: Optional[Mapping[str, Any]] = None,
    wavefront_group_ends: Optional[Sequence[int]] = None,
    products_per_barrier: Optional[int] = None,
    unshared_layers_share_passes: Optional[bool] = None,
) -> ProgramPassPlan:
    """Group by the specs' own ``segment_id`` and plan each segment. [U1 W9] ``runs`` (aligned with *softcores*: the
    walk's IR-run segment of each spec, ``residency_rules.spec_runs``) groups them by the builder's segments
    (``partition_ir_graph``), each planned as the builder plans it (``plan_segment_passes`` over the segment's specs,
    whose capacity split cuts at their ``segment_id``), so the plane's passes and pass counts are the builder's.
    [U-F4] ``producers``: per spec, the program indices of the specs it reads (each segment reads its own).
    ``multiplexed_layers``: under position multiplexing only the banks of these perceptrons share one copy. [thru:k]
    The layer copies' keys reach every segment's plan (``plan_segment_passes``), [thru:w2] as do the batch
    pipeline's. [merge] ``multiplexed_layers`` beside either is refused by name (``refuse_layers_with_copies``).
    [resident] ``layer_copies`` (declared ``{allocation, copies}``) and [partition] ``wavefront_group_ends`` (program
    levels) are resolved once over every segment (``segment_keys.resolve_segment_keys``) and each is planned with
    its own share."""
    refuse_layer_copies(layer_replication, wavefront_group_cores, pipelined_multiplexing, layer_copies, wavefront_group_ends)
    refuse_batch_slots(batch_pipeline_slots, carry_input_slots, pipelined_multiplexing)
    refuse_layers_with_copies(multiplexed_layers, layer_replication, batch_pipeline_slots)
    if residency is not None:  # [E85] one residency composition over the whole program, the builder's refusal rules
        comp = compose_shape_only_program(softcores, core_types, residency, allow_coalescing=allow_coalescing,
                                          allow_splitting=allow_splitting, max_schedule_passes=max_schedule_passes)
        return ProgramPassPlan(tuple((s, SegmentPassPlan(tuple(tuple(softcores[i] for i in m) for m in ps), True, False))
                                     for s, ps in sorted(comp.segment_passes().items())), comp.budget, comp)
    budget = declared_core_budget(core_types)

    seg_softcores: Dict[int, List[LayoutSoftCoreSpec]] = {}
    seg_members: Dict[int, List[int]] = {}
    for index, sc in enumerate(softcores):
        sid = int(runs[index]) if runs is not None else (sc.segment_id if sc.segment_id is not None else 0)
        seg_softcores.setdefault(sid, []).append(sc)
        seg_members.setdefault(sid, []).append(index)

    order = sorted(seg_softcores)
    shares = {sid: layer_shares(seg_softcores[sid], multiplexed_layers) for sid in order}

    def plan_all(keys: Sequence[Dict[str, Any]]) -> List[SegmentPassPlan]:
        return [
            plan_segment_passes(
                seg_softcores[sid], budget, core_types=core_types, allow_coalescing=allow_coalescing,
                allow_splitting=allow_splitting, max_schedule_passes=max_schedule_passes,
                position_multiplexing=position_multiplexing, pipelined_multiplexing=pipelined_multiplexing,
                producers=segment_producers(producers, seg_members[sid]), shares=shares[sid],
                layer_replication=layer_replication, wavefront_group_cores=wavefront_group_cores,
                batch_pipeline_slots=batch_pipeline_slots, carry_input_slots=carry_input_slots,
                products_per_barrier=products_per_barrier, unshared_layers_share_passes=unshared_layers_share_passes, **own)
            for sid, own in zip(order, keys)
        ]

    copies, keys = resolve_segment_keys(
        [(seg_softcores[sid], shares[sid]) for sid in order], plan_all, core_types, layer_copies=layer_copies,
        wavefront_group_ends=wavefront_group_ends, allow_coalescing=allow_coalescing, allow_splitting=allow_splitting)
    return ProgramPassPlan(segments=tuple(zip(order, plan_all(keys))), budget=budget, copies=copies)
