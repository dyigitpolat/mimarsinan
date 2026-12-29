"""[U-F4] Pipelined position multiplexing: under position multiplexing, levels share passes as a wavefront.

A declared cost-only decision of the pass planner (``pipelined_multiplexing``). Consecutive levels of a segment form a
group while one instance of every copy key of the group packs on the declared cores (the packer's own feasibility); a
group's first pass loads that layout (every key's copy) and every later pass of the group runs on it. An instance runs
in the first pass after (i) every instance it reads and (ii) the previous instance of its own copy (one copy computes
one instance per pass); the fragments of one coalescing group run together. Every read is then of a value an EARLIER
pass produced (pass transparency), so a pass's cores are independent and the program computes what the one-level-per-
pass program computes. A level that holds owned cores, or whose keys do not pack even alone, keeps W02's own runs as
a group of its own. Undeclared, the planner composes W02's passes byte for byte.

[thru:w1] Layer copies (declared ``layer_replication``): the cores a group's layout leaves free take more copies of
its keys, one at a time, each to the key with the most instances per copy, while the layout packs on the declared
cores; an instance runs on its key's copy that is free earliest. ``wavefront_group_cores`` bounds the cores (physical
tiles) one copy of a group's keys may take, so a group closes earlier and leaves more cores to copies; a bound below
one copy of a level is refused by name. Undeclared or false, one copy per key, byte for byte.

[resident] A declared allotment (``layer_copies``, resolved by ``resident_copies.resolve_layer_copies``: per perceptron
index, the copies of each of that layer's banks) replaces the fill rule: each key of a group takes its layer's allotted
copies, at most one per instance, and the group's layout must pack on the declared cores, else it is refused by name.
The program-level rule that partitions the chip's cores among the groups so that every group's layout stays loaded
together is ``resident_copies.resident_allotment``. Undeclared, the fill rule above, byte for byte.

[thru:w2] The batch pipeline (declared ``batch_pipeline_slots`` B): a run of the program serves B inputs. The instances
of input 1, then input 2, and so on share each wavefront group's passes, each in the first pass after its own input's
producers, on its key's copy that is free earliest (a copy computes one instance per pass, of whichever input), so a
group's start-up passes are paid once per run. [thru:w5] A pass outside every wavefront group (a W02 group's, or a
segment's outside the wavefront) holds by the group rule as a group of one pass (``slot_turns``): it serves the run's
inputs as slot stages under one load, input slot 0 to B-1 in consecutive passes (its one copy computes one instance per
pass), the first with the pass's own load and every other resident on it. The pass budget is counted per run. The chip
states how many inputs' carried values it holds at once (``carry_input_slots``): none stated, or fewer than B, refuses B
by name (``refuse_batch_slots``). Undeclared, one input per run, byte for byte.

[partition] Where the groups end is the closing rule's (``wavefront_groups.level_plan``) or a declaration's
(``wavefront_group_ends``, resolved per segment). Declared stationary layers (``stationary_cores``) keep their cores
over every group, and each group plans on the cores the others' leave it. Undeclared, byte for byte.

Declared ``unshared_layers_share_passes``, an instance that shares its weights with no other one (a classifier) is a
copy key of its own (``own_keys``), so its level joins the groups by the same rules: one copy, one instance per input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, cast

from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.platform.mapping_structure import PositionMultiplexingError, refuse_batch_slots
from mimarsinan.mapping.support.barrier_intervals import interval_wavefront, pass_intervals
from mimarsinan.mapping.support.position_multiplexing import CopyKey, copy_keys, multiplexed_segment_passes
from mimarsinan.mapping.support.schedule.schedule_budget import declared_core_budget
from mimarsinan.mapping.support.stationary_cores import StationaryCores, refuse_reloaded_stationary
from mimarsinan.mapping.support.wavefront_groups import level_plan
from mimarsinan.mapping.support.wavefront_rules import (
    segment_producers as segment_producers,
    census_producers as census_producers,
    refuse_without_wire_census as refuse_without_wire_census,
    refuse_layer_copies as refuse_layer_copies,
    Entry as Entry,
    slot_turns as slot_turns,
)
from mimarsinan.mapping.support.wavefront_copies import (
    layout_specs as layout_specs,
    _packs as _packs,
    _replicate as _replicate,
    _replicate_stepwise as _replicate_stepwise,
    allotted_copies as allotted_copies,
)

__all__ = ["WavefrontGroup", "WavefrontPlan", "allotted_copies", "census_producers", "layout_specs",
           "pipelined_segment_passes", "refuse_layer_copies", "refuse_without_wire_census", "segment_producers",
           "slot_turns"]


@dataclass(frozen=True)
class WavefrontGroup:
    """One group of a segment: its levels, its passes ``[first_pass, end_pass)``, whether it is a wavefront (else
    W02's runs), its layout's copy keys in order and, per key, the segment position of its first instance. [thru:w1]
    Under a declared ``layer_replication``, per key its copies (the layout holds them key by key, then copy by copy);
    None undeclared (one copy per key)."""

    levels: Tuple[int, ...]
    first_pass: int
    end_pass: int
    pipelined: bool
    keys: Tuple[CopyKey, ...]
    template: Tuple[int, ...]
    copies: Optional[Tuple[int, ...]] = None


@dataclass(frozen=True)
class WavefrontPlan:
    """One segment's composed passes: per pass its specs and whether it programs its weights (a wavefront group's
    first pass, a W02 run's first pass), the groups, per spec (segment position: ``specs``) its pass and copy key.
    [thru:w1] Under a declared ``layer_replication``, per spec the copy of its key it runs on (0 outside every
    wavefront group); None undeclared."""

    pass_lists: Tuple[Tuple[LayoutSoftCoreSpec, ...], ...]
    run_heads: Tuple[bool, ...]
    groups: Tuple[WavefrontGroup, ...]
    pass_of: Tuple[int, ...]
    keys: Tuple[Optional[CopyKey], ...]
    feasible: bool
    specs: Tuple[LayoutSoftCoreSpec, ...] = ()
    copy_of: Optional[Tuple[int, ...]] = None
    #: [thru:w2] Under a declared ``batch_pipeline_slots``: B, and per pass the input slot of each of its entries
    #: (``pass_lists[q][k]`` serves input slot ``entry_slots[q][k]``; a spec appears once per input) and, under layer
    #: copies, the copy of its key each entry runs on; ``pass_of`` and ``copy_of`` then state input slot 0's. None
    #: undeclared (one input per run).
    slots: Optional[int] = None
    entry_slots: Optional[Tuple[Tuple[int, ...], ...]] = None
    entry_copies: Optional[Tuple[Tuple[int, ...], ...]] = None
    #: Under a declared ``products_per_barrier``, per pass its barrier interval (``barrier_intervals``); None undeclared.
    intervals: Optional[Tuple[int, ...]] = None

    def group_of_pass(self) -> Tuple[int, ...]:
        return tuple(g for g, group in enumerate(self.groups) for _ in range(group.first_pass, group.end_pass))


def own_keys(keys: Sequence[Optional[CopyKey]], specs: Sequence[LayoutSoftCoreSpec]) -> List[Optional[CopyKey]]:
    """``keys`` with a key of its own (a negative bank number) for each spec that has none."""
    return [key if key is not None else (-1 - i, int(spec.input_count), int(spec.output_count))
            for i, (key, spec) in enumerate(zip(keys, specs))]


def _wavefront(members: Sequence[int], keys, producers, start: int, coalescing, label: str,
               copies: Optional[Dict[CopyKey, int]] = None, inputs: int = 1
               ) -> Tuple[Dict[Entry, int], Dict[Entry, int]]:
    """Per entry (input slot, member) its pass and its copy: the first pass after its producers of its own input inside
    the group and after its copy's previous instance, on its key's copy free earliest ([thru:w1] one copy per key
    undeclared), the members of one coalescing group together; a producer not yet composed refuses by name. [thru:w2]
    Input 0's members first, then input 1's, and so on (``inputs``: one undeclared); the copies are every input's."""
    member_set = set(members)
    units: Dict[object, List[int]] = {}
    for i in members:
        group = coalescing[i] if coalescing is not None and coalescing[i] is not None else ("own", i)
        units.setdefault(group, []).append(i)
    t: Dict[Entry, int] = {}
    copy_of: Dict[Entry, int] = {}
    free: Dict[CopyKey, List[int]] = {}   # per key, per copy: the first pass it is free in
    for b in range(int(inputs)):
        for unit in units.values():
            ready = start
            chosen: List[Tuple[int, int]] = []
            for i in unit:
                for p in producers[i]:
                    if p not in member_set:
                        continue
                    if (b, p) not in t:
                        raise PositionMultiplexingError(
                            f"pipelined_multiplexing: in {label}, spec {i} reads spec {p}, which is composed after "
                            "it; pass transparency needs every read from an earlier pass")
                    ready = max(ready, t[(b, p)] + 1)
                copy_free = free.setdefault(keys[i], [start] * (1 if copies is None else int(copies[keys[i]])))
                taken = {c for j, c in chosen if keys[j] == keys[i]}
                c = min((c for c in range(len(copy_free)) if c not in taken), key=lambda c: (copy_free[c], c),
                        default=0)
                ready = max(ready, copy_free[c])
                chosen.append((i, c))
            for i, c in chosen:
                t[(b, i)] = ready
                copy_of[(b, i)] = c
                free[keys[i]][c] = ready + 1
    return t, copy_of


def pipelined_segment_passes(
    specs: Sequence[LayoutSoftCoreSpec],
    core_types: Sequence[LayoutHardCoreType],
    *,
    producers: Sequence[frozenset],
    budget: int,
    allow_coalescing: bool,
    allow_splitting: bool,
    max_schedule_passes: int,
    shares: Optional[Sequence[bool]] = None,
    coalescing_group_ids: Optional[Sequence[Optional[int]]] = None,
    label: str = "segment",
    layer_replication: Optional[bool] = None,
    wavefront_group_cores: Optional[int] = None,
    batch_pipeline_slots: Optional[int] = None,
    carry_input_slots: Optional[int] = None,
    layer_copies: Optional[Mapping[int, int]] = None,
    wavefront_group_ends: Optional[Sequence[int]] = None,
    stationary: Optional[StationaryCores] = None,
    products: Optional[int] = None,
    unshared: bool = False,
) -> WavefrontPlan:
    """The segment's groups in level order, each a wavefront (or W02's runs), the passes numbered across groups.
    [thru:w1] Under ``layer_replication`` each wavefront group's free cores hold copies of its keys
    (``wavefront_group_cores``: the cores one copy of a group may take). [thru:w2] Under ``batch_pipeline_slots`` B
    the run serves B inputs: they share each wavefront group's passes, and [thru:w5] each pass of a W02 group serves
    them in turn under one load (``slot_turns``). [resident] ``layer_copies``: the resolved allotment (per perceptron
    index, the copies of each of its banks), which replaces the fill rule (``allotted_copies``). [partition]
    ``wavefront_group_ends``: the segment's own declared ends (positions in its levels); ``stationary``: its share of
    the program's stationary layers. ``products`` (at least 2, None: one): the products of a core between two barriers
    (``barrier_intervals``), each group's first pass starting an interval. ``unshared``: an instance that shares its
    weights with no other one is a key of its own (``own_keys``)."""
    refuse_layer_copies(layer_replication, wavefront_group_cores, True, layer_copies, wavefront_group_ends)
    refuse_batch_slots(batch_pipeline_slots, carry_input_slots, True)
    inputs = 1 if batch_pipeline_slots is None else int(batch_pipeline_slots)
    keys = own_keys(copy_keys(specs, shares), specs) if unshared else copy_keys(specs, shares)
    level_of = [int(s.latency_tag or 0) for s in specs]
    levels = sorted(set(level_of))
    by_level = {lv: [i for i in range(len(specs)) if level_of[i] == lv] for lv in levels}
    pass_lists: List[List[Entry]] = []   # per pass, its entries (input slot, spec position)
    heads: List[bool] = []
    intervals: List[int] = []   # per pass its barrier interval, where passes share barriers
    groups: List[WavefrontGroup] = []
    pass_of: Dict[Entry, int] = {}
    copy_of: Dict[Entry, int] = {}
    feasible = True

    def cores_of(group: Sequence[int]) -> Sequence[LayoutHardCoreType]:
        return core_types if stationary is None else stationary.cores_of(group)

    for wavefront, group_levels in level_plan(specs, keys, by_level, levels, cores_of, allow_coalescing,
                                              allow_splitting, wavefront_group_cores if layer_replication else None,
                                              label, wavefront_group_ends):
        start, group_cores = len(pass_lists), cores_of(group_levels)
        members = [i for lv in group_levels for i in by_level[lv]]
        if not wavefront:
            sub = [specs[i] for i in members]
            mux = multiplexed_segment_passes(
                sub, group_cores, budget=budget if stationary is None else declared_core_budget(group_cores),
                allow_coalescing=allow_coalescing, allow_splitting=allow_splitting, max_schedule_passes=1 << 62,
                shares=None if shares is None else [shares[i] for i in members],
                coalescing_group_ids=None if coalescing_group_ids is None
                else [coalescing_group_ids[i] for i in members], label=label)
            feasible = feasible and mux.feasible
            refuse_reloaded_stationary(stationary, group_levels, sum(mux.run_heads), label)
            local = {id(specs[i]): i for i in members}
            for q, b, head in slot_turns(mux.run_heads, inputs):  # [thru:w5] each W02 pass serves the slots in turn
                pass_lists.append([(b, local[id(s)]) for s in mux.pass_lists[q]])
                heads.append(head)
            if products is not None:
                intervals.extend(pass_intervals(pass_lists[start:], heads[start:], producers, products,
                                                intervals[-1] + 1 if intervals else 0))
            groups.append(WavefrontGroup(tuple(group_levels), start, len(pass_lists), False, (), ()))
            continue
        order = cast(List[CopyKey], list(dict.fromkeys(keys[i] for i in members)))
        first = {k: next(i for i in members if keys[i] == k) for k in order}
        template = tuple(first[k] for k in order)
        if layer_replication and layer_copies is not None:
            copies = allotted_copies(specs, keys, members, order, template, layer_copies)
            if not _packs(layout_specs(specs, template, copies), group_cores, allow_coalescing, allow_splitting):
                raise PositionMultiplexingError(
                    f"layer_copies: the group of levels {list(group_levels)} in {label} with its allotted copies "
                    f"{list(copies)} does not pack on the declared cores"
                    f"{'' if stationary is None else ' the stationary layers leave it'}; allot fewer copies to its "
                    "layers")
        else:
            copies = _replicate(specs, keys, members, order, template, group_cores, allow_coalescing,
                                allow_splitting) if layer_replication else None
        held = None if copies is None else dict(zip(order, copies))
        if products is None:
            t, copied = _wavefront(members, keys, producers, start, coalescing_group_ids, label, held, inputs)
        else:
            t, copied, own = interval_wavefront(members, keys, producers, start, coalescing_group_ids, label, held,
                                                inputs, products)
            first_interval = intervals[-1] + 1 if intervals else 0
            intervals.extend(first_interval + e for e in own)
        copy_of.update(copied)
        end = max(t.values()) + 1
        pass_lists.extend([] for _ in range(start, end))
        heads.extend(p == start for p in range(start, end))
        for entry in sorted(t, key=lambda e: (t[e], e)):   # a pass lists input 0's specs, then input 1's, ...
            pass_lists[t[entry]].append(entry)
        groups.append(WavefrontGroup(tuple(group_levels), start, end, True, tuple(order),  # type: ignore[arg-type]
                                     template, copies))
    for q, chunk in enumerate(pass_lists):
        for entry in chunk:
            pass_of[entry] = q
    for b in range(inputs):
        for c in range(len(specs)):
            for p in producers[c]:
                if pass_of[(b, p)] >= pass_of[(b, c)]:
                    raise PositionMultiplexingError(
                        f"pipelined_multiplexing: in {label}, spec {c} (pass {pass_of[(b, c)]}) reads spec {p} of pass "
                        f"{pass_of[(b, p)]}{'' if batch_pipeline_slots is None else f' (input slot {b})'}; pass "
                        "transparency needs every read from an earlier pass")
    if len(pass_lists) > int(max_schedule_passes):
        raise PositionMultiplexingError(
            f"position_multiplexing: {label} needs {len(pass_lists)} passes (pipelined: levels sharing passes as a "
            f"wavefront), above max_schedule_passes {int(max_schedule_passes)}; declare a larger pass budget")
    slotted = batch_pipeline_slots is not None
    return WavefrontPlan(
        pass_lists=tuple(tuple(specs[i] for _b, i in chunk) for chunk in pass_lists), run_heads=tuple(heads),
        groups=tuple(groups), pass_of=tuple(pass_of[(0, i)] for i in range(len(specs))), keys=tuple(keys),
        feasible=feasible, specs=tuple(specs),
        copy_of=tuple(copy_of.get((0, i), 0) for i in range(len(specs))) if layer_replication else None,
        slots=inputs if slotted else None,
        entry_slots=tuple(tuple(b for b, _i in chunk) for chunk in pass_lists) if slotted else None,
        entry_copies=tuple(tuple(copy_of.get(entry, 0) for entry in chunk) for chunk in pass_lists)
        if slotted and layer_replication else None,
        intervals=None if products is None else tuple(intervals))
