"""[partition] Layers that stay on fixed cores over every wavefront group and every batch.

A declared ``layer_copies`` may name them (``stationary``): their copies are loaded once, no later pass is written
over them, and every other layer's groups run in turn on the cores they leave free. It is the resident allocation for
a part of the program, so it changes no value: a stationary core holds in every batch what its one load wrote (H10).

The planner reserves their cores before it plans (``StationaryCores``): per segment and level, the cores the packer
gives their copies. A group may use its own levels' share and every core that no stationary layer holds. Built or
planned, a pass's stationary cores are pinned (``schedule_resident_cores``) and the pins are checked against every
loading pass on the declared pool (``check_stationary_fit``). A core holding a stationary layer beside another one, a
layer the program does not have, and a stationary layer outside the wavefront groups whose passes load more than once
are each refused by name."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Collection, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from mimarsinan.mapping.layout.layout_packer import pack_layout
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.packing.canonical import OPERAND_ROLE
from mimarsinan.mapping.packing.residency_tiles import CoreTiles, core_type_tiles
from mimarsinan.mapping.platform.mapping_structure import PositionMultiplexingError
from mimarsinan.mapping.support.position_multiplexing import copy_keys
from mimarsinan.mapping.support.residency_rules import check_pinned_fit, declared_pool
from mimarsinan.mapping.support.wavefront_copies import allotted_copies, layout_specs

__all__ = ["StationaryCores", "check_stationary_fit", "kept_layers", "refuse_reloaded_stationary",
           "reserve_stationary", "stationary_pins"]

#: Per declared core geometry, a number of cores.
Tally = Dict[Tuple[int, int], int]


@dataclass(frozen=True)
class StationaryCores:
    """One segment's view of the program's stationary layers: the layers, the cores all of them hold and, per level
    of this segment, the cores its own hold."""

    layers: FrozenSet[int]
    core_types: Tuple[LayoutHardCoreType, ...]
    total: Mapping[Tuple[int, int], int]
    own: Mapping[int, Mapping[Tuple[int, int], int]]

    def cores_of(self, levels: Sequence[int]) -> List[LayoutHardCoreType]:
        """The declared cores a group of ``levels`` may use: all but those the other groups' stationary layers hold
        (none left refuses by name)."""
        others = {kind: n - sum(self.own.get(int(lv), {}).get(kind, 0) for lv in levels)
                  for kind, n in self.total.items()}
        left = []
        for ct in self.core_types:
            taken = min(int(ct.count), others.get((int(ct.max_axons), int(ct.max_neurons)), 0))
            if taken:
                others[(int(ct.max_axons), int(ct.max_neurons))] -= taken
            if int(ct.count) > taken:
                left.append(replace(ct, count=int(ct.count) - taken))
        if not left:
            raise PositionMultiplexingError(f"layer_copies stationary: the layers {sorted(self.layers)} hold every "
                                            f"declared core, and the levels {[int(lv) for lv in levels]} need some")
        return left

    def held_by(self, levels: Sequence[int]) -> bool:
        return any(self.own.get(int(lv)) for lv in levels)


def kept_layers(stationary: Optional[StationaryCores]) -> FrozenSet[int]:
    """The stationary layers a segment is planned with; none undeclared."""
    return frozenset() if stationary is None else stationary.layers


def reserve_stationary(layers: Collection[int], copies: Mapping[int, int],
                       segments: Sequence[Tuple[Sequence[LayoutSoftCoreSpec], Optional[Sequence[bool]]]],
                       core_types: Sequence[LayoutHardCoreType], *, allow_coalescing: bool, allow_splitting: bool
                       ) -> List[StationaryCores]:
    """Per segment (its specs and which of them share their bank's copy), its ``StationaryCores``: the layers'
    allotted copies at each level packed on the declared cores (a spec that shares no copy counts itself)."""
    named = frozenset(int(i) for i in layers)
    absent = sorted(named - {s.perceptron_index for specs, _shares in segments for s in specs})
    if absent:
        raise PositionMultiplexingError(f"layer_copies stationary names layers {absent}, which the program does not "
                                        "have (perceptron indices)")
    written = sorted({int(s.perceptron_index or 0) for specs, _shares in segments for s in specs
                      if s.perceptron_index in named and s.core_role == OPERAND_ROLE})
    if written:
        raise PositionMultiplexingError(f"layer_copies stationary names layers {written}, whose dynamic operand banks "
                                        "are written anew for every input, so they cannot stay")
    total: Tally = {}
    own: List[Dict[int, Tally]] = []
    for specs, shares in segments:
        keys, held = copy_keys(specs, shares), {}
        for level in sorted({int(specs[i].latency_tag or 0) for i in range(len(specs))
                             if specs[i].perceptron_index in named}):
            members = [i for i, s in enumerate(specs)
                       if s.perceptron_index in named and int(s.latency_tag or 0) == level]
            order = list(dict.fromkeys(keys[i] for i in members if keys[i] is not None))
            template = [next(i for i in members if keys[i] == k) for k in order]
            shared = [i for i in members if keys[i] is not None]
            layout = layout_specs(specs, template, allotted_copies(specs, keys, shared, order, template, copies))
            layout += [specs[i] for i in members if keys[i] is None]
            held[level] = _tally(layout, core_types, allow_coalescing, allow_splitting)
            for kind, n in held[level].items():
                total[kind] = total.get(kind, 0) + n
        own.append(held)
    pool = declared_pool(core_types)
    if any(n > pool.get(kind, 0) for kind, n in total.items()):
        raise PositionMultiplexingError(f"layer_copies stationary: the layers {sorted(named)} hold {total} cores (per "
                                        f"axons x neurons) at their copies, above the declared {pool}")
    return [StationaryCores(named, tuple(core_types), dict(total), held) for held in own]


def _tally(layout: Sequence[LayoutSoftCoreSpec], core_types, allow_coalescing: bool, allow_splitting: bool) -> Tally:
    packed = pack_layout(softcores=list(layout), core_types=core_types, allow_neuron_splitting=allow_splitting,
                         allow_coalescing=allow_coalescing)
    if not packed.feasible:
        raise PositionMultiplexingError("layer_copies stationary: the stationary layers of one level do not pack on "
                                        f"the declared cores at their copies ({packed.error})")
    out: Tally = {}
    for snap in packed.used_core_snapshots or ():
        for kind in core_type_tiles(snap.axons_per_core, snap.neurons_per_core, core_types, snap.component_axons):
            out[kind] = out.get(kind, 0) + 1
    return out


def refuse_reloaded_stationary(stationary: Optional[StationaryCores], levels: Sequence[int], loads: int, label: str
                               ) -> None:
    """Outside a wavefront group, the stationary layers of ``levels`` stay only where the levels' passes load once
    (a second load is written over the first); refused by name otherwise."""
    if stationary is not None and loads > 1 and stationary.held_by(levels):
        raise PositionMultiplexingError(f"layer_copies stationary: the levels {list(levels)} of {label} hold a "
                                        f"stationary layer outside every wavefront group and load {loads} times; leave "
                                        "the layer out of stationary")


def stationary_pins(layers_of_core: Sequence[Collection[Optional[int]]], layers: Collection[int], label: str
                    ) -> FrozenSet[int]:
    """The cores of one pass that hold stationary layers only (``layers_of_core``: per core, the layer of each copy
    it holds); a core holding a stationary layer beside another one is refused by name."""
    pins = []
    for core, held in enumerate(layers_of_core):
        kept = [layer in layers for layer in held]
        if any(kept) and not all(kept):
            raise PositionMultiplexingError(
                f"layer_copies stationary: core {core} of {label} holds a stationary layer beside another layer "
                f"(layers {sorted({-1 if x is None else int(x) for x in held})}), so it can neither stay nor be "
                "rewritten; make both stationary or neither")
        if kept and all(kept):
            pins.append(core)
    return frozenset(pins)


def check_stationary_fit(pass_tiles: Sequence[Sequence[CoreTiles]], resident: Sequence[bool],
                         pins: Sequence[FrozenSet[int]], core_types: Sequence[LayoutHardCoreType]) -> None:
    """Every loading pass beside every other loading pass's stationary cores fits the declared pool (a wholly
    resident pass runs on the cores its head loaded); refused by name otherwise."""
    loading = [q for q, whole in enumerate(resident) if not whole]
    check_pinned_fit([pass_tiles[q] for q in loading], [pins[q] for q in loading], declared_pool(core_types))
