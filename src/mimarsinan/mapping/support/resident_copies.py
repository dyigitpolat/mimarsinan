"""[resident] The layer copies' two allocations, one mechanism: the copies of a wavefront group's banks
(``layer_replication``) either take the chip's free cores with the group alone on it, a reload per group (the owner's
fill rule, ``pipelined_multiplexing._replicate``), or every group's layout, copies included, stays on the chip
together for the whole inference, so the program writes its weights once (the resident allocation).

A declared ``layer_copies`` (``{allocation, copies}``) selects the allocation and may state the allotment: per
perceptron index, the copies of each of that layer's banks (a search sets it). Declared ``resident`` without an
allotment, the planner's default allotment is ``resident_allotment``: every group's one-copy layout first, then the
chip's remaining cores go to copies step by step, each step lowering one group's passes to its next lower count (every
layer of the group above it takes ceil(n / P') copies) where it saves the most passes per added core, while the steps
fit a budget of cores; the budget is the largest (by bisection) whose allotment, planned and packed, keeps every
loading pass of the program on the chip side by side (the fit rule of ``residency_rules.fit_pins`` then pins every
core, and the program writes nothing after its first load). Both planes resolve the declaration through
``resolve_layer_copies`` over their own segments' plans, so the plans they price and build are one.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from mimarsinan.mapping.layout.layout_packer import pack_layout
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.support.pipelined_multiplexing import layout_specs
from mimarsinan.mapping.support.plan_declarations import (
    COPIES_RESIDENT, PositionMultiplexingError, layer_copies_declaration, refuse_resident_copies_on_role_pools)

__all__ = ["greedy_allotment", "loading_tiles", "resident_allotment", "resolve_layer_copies"]

#: The default allotment's budget is bisected to this fraction of the chip's spare cores.
BISECTION_PARTS = 128


def _tiles(specs: Sequence[LayoutSoftCoreSpec], core_types, allow_coalescing: bool, allow_splitting: bool
           ) -> Optional[int]:
    """The physical tiles ``specs`` pack on (a fused core counts its members), None where they do not pack."""
    if not specs:
        return 0
    packed = pack_layout(softcores=list(specs), core_types=core_types, allow_neuron_splitting=allow_splitting,
                         allow_coalescing=allow_coalescing)
    if not packed.feasible:
        return None
    return sum(int(c.tiles) for c in packed.used_core_snapshots or ())


def loading_tiles(plan: Any, core_types, allow_coalescing: bool, allow_splitting: bool) -> Optional[int]:
    """The physical tiles of one segment plan's passes that load their own weights, as the fit rule counts them: a
    wavefront group's layout (every copy, ``layout_specs``), each W02 run head's pass, each pass of any other
    composition that is not wholly resident. None where one of them does not pack."""
    total = 0
    wave = getattr(plan, "wavefront", None)
    if wave is None:
        parts = [p for p, resident in zip(plan.pass_lists, plan.resident_flags) if not resident]
    else:
        parts = []
        for group in wave.groups:
            if group.pipelined:
                parts.append(layout_specs(wave.specs, group.template, group.copies))
            else:
                parts += [wave.pass_lists[q] for q in range(group.first_pass, group.end_pass) if wave.run_heads[q]]
    for part in parts:
        tiles = _tiles(part, core_types, allow_coalescing, allow_splitting)
        if tiles is None:
            return None
        total += tiles
    return total


def _layer_table(plans: Sequence[Any], core_types, allow_coalescing: bool, allow_splitting: bool
                 ) -> Tuple[Dict[int, int], Dict[int, int], Dict[Tuple[int, int], List[int]]]:
    """Per layer of a wavefront group (perceptron index): the most instances one of its keys holds in one group
    (``n``), the tiles of one copy of its keys over every group (``t``), and per group (segment, group) its layers."""
    n: Dict[int, int] = {}
    t: Dict[int, int] = {}
    groups: Dict[Tuple[int, int], List[int]] = {}
    for s, plan in enumerate(plans):
        wave = getattr(plan, "wavefront", None)
        if wave is None:
            continue
        for g, group in enumerate(wave.groups):
            if not group.pipelined:
                continue
            passes = range(group.first_pass, group.end_pass)
            count: Dict[Any, int] = {}
            for i, key in enumerate(wave.keys):
                if key is not None and wave.pass_of[i] in passes:
                    count[key] = count.get(key, 0) + 1
            for key, first in zip(group.keys, group.template):
                layer = wave.specs[first].perceptron_index
                if layer is None:
                    continue
                layer = int(layer)
                tiles = _tiles([wave.specs[first]], core_types, allow_coalescing, allow_splitting) or 0
                n[layer] = max(n.get(layer, 0), int(count.get(key, 1)))
                t[layer] = t.get(layer, 0) + tiles
                if layer not in groups.setdefault((s, g), []):
                    groups[(s, g)].append(layer)
    return n, t, groups


def greedy_allotment(n: Mapping[int, int], t: Mapping[int, int], groups: Mapping[Any, Sequence[int]],
                     budget: int) -> Dict[int, int]:
    """Per layer, its copies: every layer at 1, then repeatedly, over the groups, the step that lowers a group's
    passes (the most among its layers, ceil(n / r)) to the next lower count P' by the most passes per added core
    (every layer of the group above P' takes r = ceil(n / P')), while a step fits the remaining ``budget`` cores
    (opt/plan_copies's greedy rule, per wavefront group). A layer of several groups pays its tiles once per step."""
    r = {layer: 1 for layer in n}
    of_layer: Dict[int, List[Any]] = {}
    for g, layers in groups.items():
        for layer in layers:
            of_layer.setdefault(layer, []).append(g)
    left = int(budget)

    def step(g):
        layers = groups[g]
        if not layers:
            return None
        p = max(-(-n[l] // r[l]) for l in layers)
        if p <= 1:
            return None
        new = {l: max(r[l], -(-n[l] // (p - 1))) for l in layers}
        cost = sum((new[l] - r[l]) * t[l] for l in layers)
        gain = p - max(-(-n[l] // new[l]) for l in layers)
        return None if gain <= 0 or cost <= 0 else (gain / cost, cost, new)

    candidates = {g: step(g) for g in groups}
    order = list(groups)
    while True:
        best = None
        for g in order:
            x = candidates[g]
            if x is not None and x[1] <= left and (best is None or x[0] > best[1][0]):
                best = (g, x)
        if best is None:
            break
        _g, (_score, cost, new) = best
        r.update(new)
        left -= cost
        for touched in {h for l in new for h in of_layer[l]}:
            candidates[touched] = step(touched)
    return {layer: copies for layer, copies in sorted(r.items()) if copies > 1}


def resident_allotment(plan_all: Callable[[Mapping[int, int]], Sequence[Any]],
                       core_types: Sequence[LayoutHardCoreType], *, allow_coalescing: bool, allow_splitting: bool,
                       label: str = "program") -> Dict[int, int]:
    """The resident allocation's default allotment (module docstring): ``plan_all`` plans every segment of the
    program under an allotment and returns the segment plans. The greedy rule spends a budget of cores, each copy
    priced at the tiles one copy of its keys packs on alone; the budget is then set by bisection to the largest one
    whose planned program, packed, fits the chip side by side (copies may share a core, so the packed program can
    take fewer cores than the budget states), to ``1 / BISECTION_PARTS`` of the chip's spare cores. A program whose
    one-copy loading passes do not fit the chip side by side holds no resident allocation and is refused by name."""
    refuse_resident_copies_on_role_pools(COPIES_RESIDENT, any(ct.accepted_roles is not None for ct in core_types))
    cores = sum(int(ct.count) for ct in core_types)

    def used(plans) -> Optional[int]:
        total = 0
        for plan in plans:
            tiles = loading_tiles(plan, core_types, allow_coalescing, allow_splitting)
            if tiles is None:
                return None
            total += tiles
        return total

    base = used(plan_all({}))
    if base is None or base > cores:
        raise PositionMultiplexingError(
            f"layer_copies resident: one copy of every wavefront group's layout and every other loading pass of "
            f"{label} take {base} cores side by side, above the declared {cores}; the chip holds no resident "
            "allocation (declare allocation 'group', or more cores)")
    n, t, groups = _layer_table(plan_all({}), core_types, allow_coalescing, allow_splitting)

    def fits(budget: int) -> Tuple[Dict[int, int], bool]:
        allotment = greedy_allotment(n, t, groups, budget)
        if not allotment:
            return allotment, True
        try:
            total = used(plan_all(allotment))
        except PositionMultiplexingError:
            total = None
        return allotment, total is not None and total <= cores

    full = sum((n[layer] - 1) * t[layer] for layer in n)
    best, ok = fits(full)
    if ok:
        return best
    lo, hi, best = 0, full, {}
    spare = cores - base
    first, ok = fits(min(spare, full))
    if ok:
        lo, best = min(spare, full), first
    else:
        hi = min(spare, full)
    tolerance = max(1, spare // BISECTION_PARTS)
    while hi - lo > tolerance:
        mid = (lo + hi) // 2
        allotment, ok = fits(mid)
        if ok:
            lo, best = mid, allotment
        else:
            hi = mid
    return best


def resolve_layer_copies(declaration: Optional[Mapping[str, Any]],
                         plan_all: Callable[[Mapping[int, int]], Sequence[Any]],
                         core_types: Sequence[LayoutHardCoreType], *, allow_coalescing: bool, allow_splitting: bool,
                         label: str = "program") -> Optional[Dict[int, int]]:
    """The allotment a declared ``layer_copies`` plans with: its own ``copies`` where it states them, the default
    (``resident_allotment``) under ``resident`` without them, and None (the owner's fill rule) under ``group``
    without them or undeclared."""
    if declaration is None:
        return None
    decl = layer_copies_declaration(declaration)
    if decl["copies"] is not None:
        return dict(decl["copies"])
    if decl["allocation"] == COPIES_RESIDENT:
        return resident_allotment(plan_all, core_types, allow_coalescing=allow_coalescing,
                                  allow_splitting=allow_splitting, label=label)
    return None
