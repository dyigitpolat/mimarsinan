"""One network on one chip as a partition problem: its segments, their levels, and what a copy of each layer takes.

The caller hands in the program's soft cores with their producers and builder segments (the walk every plane plans),
the chip's core type and the time constants. A segment whose levels share their banks is cut between levels; a level or
a segment that shares no bank is a unit of its own, planned by the pass planner on whatever cores are free. The chip is
one pool of equal cores: several core types are refused by name."""

from __future__ import annotations

import functools
from dataclasses import dataclass, field, replace
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.deployment_record.platform_physics.profile import PlatformPhysics
from mimarsinan.mapping.layout.layout_packer import pack_layout
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.noc.pass_program import packed_pass_program
from mimarsinan.mapping.packing.canonical import OPERAND_ROLE
from mimarsinan.mapping.support.position_multiplexing import CopyKey, copy_keys, shares_a_bank
from mimarsinan.mapping.support.schedule.pass_planner import plan_segment_passes
from mimarsinan.mapping.support.wavefront_rules import segment_producers
from mimarsinan.search.problems.partition.wave_count import SegmentWave

__all__ = ["ChipCores", "Layer", "PartitionError", "PlanTimes", "Unit", "partition_units"]


class PartitionError(ToolchainRefusal, ValueError):
    """A program or a chip the partition planners do not cover; the message names why."""


@dataclass(frozen=True)
class PlanTimes:
    """The chip's times a partition trades, in ns: one programmed byte, one pass with its barrier, and one value that
    crosses the chip boundary once (0 where the chip's estimate gives the carry no time)."""

    write_per_byte: float
    per_pass: float
    crossing_per_value: float = 0.0

    @classmethod
    def of(cls, physics: PlatformPhysics, *, steps_per_pass: int = 1, crossing_per_value: float = 0.0) -> "PlanTimes":
        """The nominal times of a declared physics: its program port, its cycle and its barrier (none where it states
        none, as the pricer reads it). A chip that programs by the row, the cell or the core states no time per byte
        and is refused by name."""
        missing = physics.missing(("t_program_per_byte", "t_cycle"))
        if missing or physics.has("t_core_program"):
            what = f"no {' and no '.join(missing)}" if missing else "a time per programmed core (t_core_program)"
            raise PartitionError(f"the partition planners time a load by its bytes and a pass by its cycles, and "
                                 f"{physics.name} declares {what}")
        barrier = physics.band("t_sync_barrier").nominal if physics.has("t_sync_barrier") else 0.0
        return cls(1e9 * physics.band("t_program_per_byte").nominal,
                   1e9 * (steps_per_pass * physics.band("t_cycle").nominal + barrier), crossing_per_value)


@dataclass(frozen=True)
class ChipCores:
    """The chip's one core type, its packing permissions and the bits of a stored weight."""

    core_type: LayoutHardCoreType
    weight_bits: int
    allow_coalescing: bool = False
    allow_splitting: bool = False

    @property
    def count(self) -> int:
        return int(self.core_type.count)

    @classmethod
    def of(cls, core_types: Sequence[LayoutHardCoreType], **kwargs: Any) -> "ChipCores":
        if len(core_types) != 1:
            raise PartitionError(f"the partition planners count one pool of equal cores, and the chip declares "
                                 f"{len(core_types)} core types")
        return cls(core_types[0], **kwargs)

    def load(self, specs: Sequence[LayoutSoftCoreSpec]) -> Tuple[int, float]:
        """The cores ``specs`` take side by side and the bytes a load of them programs, as the pricer counts them
        (a spec given twice is two copies: the packer tells soft cores apart by identity)."""
        wide = LayoutHardCoreType(self.core_type.max_axons, self.core_type.max_neurons, 1 << 20)
        pack = pack_layout(softcores=[replace(spec) for spec in specs], core_types=[wide],
                           allow_coalescing=self.allow_coalescing, allow_neuron_splitting=self.allow_splitting,
                           collect_placements=True)
        if not pack.feasible:
            raise PartitionError(f"a soft core of the program fits no core of the chip ({pack.error})")
        port = [0] * len(pack.used_core_snapshots or ())
        for origin, core in pack.placements or ():
            port[core] += int(specs[origin].operand_axons)
        program, _tiles = packed_pass_program(pack.used_core_snapshots or (), resident=False, core_types=[wide],
                                              declared_cores=(), operand_axons=port)
        return program.tiles, sum(program.core_cells) * self.weight_bits / 8


@dataclass(frozen=True)
class Layer:
    """The copy keys of one level that one allotment entry governs (``index``: the perceptron, None: a key that no
    allotment can name, held at one copy)."""

    index: Optional[int]
    keys: Tuple[CopyKey, ...]
    count: int

    def copies_at(self, passes: int) -> int:
        """The copies that serve the layer's instances in ``passes`` passes."""
        return 1 if self.index is None else -(-self.count // int(passes))


@dataclass
class Unit:
    """A run of levels the planners cut: a wavefront segment part between its ends, or one level (or segment) that
    shares no bank (``wave`` None: one indivisible step, its passes the pass planner's)."""

    segment: int
    first_level: int
    levels: List[List[Layer]]
    specs: List[LayoutSoftCoreSpec]
    chip: ChipCores
    wave: Optional[SegmentWave] = None
    #: Per level, (width, last reading level of the segment) of each value a later level reads.
    values: List[List[Tuple[int, int]]] = field(default_factory=list)
    _loads: Dict[Tuple[CopyKey, int], Tuple[int, float]] = field(default_factory=dict, repr=False)
    _owned: Dict[int, Optional[Tuple[int, int]]] = field(default_factory=dict, repr=False)

    def load(self, layer: Layer, copies: int) -> Tuple[int, float]:
        """The cores and the programmed bytes of ``copies`` copies of a layer's keys (a key holds at most one copy
        per instance)."""
        tiles, size = 0, 0.0
        for key in layer.keys:
            n = min(int(copies), self.instances[key])
            t, b = self._key_load(key, n)
            tiles, size = tiles + t, size + b
        return tiles, size

    @functools.cached_property
    def instances(self) -> Dict[CopyKey, int]:
        assert self.wave is not None
        return {key: n for tally in self.wave.count for key, n in tally.items()}

    @functools.cached_property
    def _template(self) -> Dict[CopyKey, LayoutSoftCoreSpec]:
        assert self.wave is not None
        return {key: self.specs[i] for i, key in reversed(list(enumerate(self.wave.keys)))}

    def _key_load(self, key: CopyKey, copies: int) -> Tuple[int, float]:
        """Copies that do not share a core with a second copy add up; copies that do are packed."""
        if (key, copies) not in self._loads:
            one = self._loads.setdefault((key, 1), self.chip.load([self._template[key]]))
            two = self._loads.setdefault((key, 2), self.chip.load([self._template[key]] * 2))
            self._loads[(key, copies)] = ((copies * one[0], copies * one[1]) if two[0] == 2 * one[0]
                                          else self.chip.load([self._template[key]] * copies))
        return self._loads[(key, copies)]

    def owned_passes(self, cores: int) -> Optional[Tuple[int, int]]:
        """The passes of a unit without a wavefront on ``cores`` free cores, and how many of them load; None where
        some soft core fits no pass of so few."""
        if cores not in self._owned:
            ct = LayoutHardCoreType(self.chip.core_type.max_axons, self.chip.core_type.max_neurons, int(cores))
            plan = plan_segment_passes(self.specs, int(cores), core_types=[ct], max_schedule_passes=1 << 62,
                                       allow_coalescing=self.chip.allow_coalescing,
                                       allow_splitting=self.chip.allow_splitting, position_multiplexing=True)
            self._owned[cores] = (len(plan.pass_lists), sum(not kept for kept in plan.resident_flags)
                                  ) if plan.feasible else None
        return self._owned[cores]


def partition_units(softcores: Sequence[LayoutSoftCoreSpec], producers: Sequence[Collection[int]],
                    chip: ChipCores, runs: Optional[Sequence[int]] = None) -> List[Unit]:
    """The program's units in order (``producers``: per soft core, the program indices it reads; ``runs``: its builder
    segment, else its own ``segment_id``)."""
    members: Dict[int, List[int]] = {}
    for i, spec in enumerate(softcores):
        members.setdefault(int(runs[i]) if runs is not None else int(spec.segment_id or 0), []).append(i)
    units: List[Unit] = []
    layer_at: Dict[int, int] = {}
    level = 0
    for ordinal, sid in enumerate(sorted(members)):
        specs = [softcores[i] for i in members[sid]]
        reads = segment_producers(producers, members[sid]) or []
        tags = sorted({int(s.latency_tag or 0) for s in specs})
        by_level = [[i for i, s in enumerate(specs) if int(s.latency_tag or 0) == tag] for tag in tags]
        for spec in specs:
            if spec.perceptron_index is None:
                continue
            at = level + tags.index(int(spec.latency_tag or 0))
            if layer_at.setdefault(int(spec.perceptron_index), at) != at:
                raise PartitionError(f"layer {spec.perceptron_index} runs in two levels, and an allotment states one "
                                     "copy count per layer")
        keys = copy_keys(specs, None)
        wavefront = shares_a_bank(specs) and all(s.core_role != OPERAND_ROLE for s in specs)
        shared = [wavefront and all(keys[i] is not None for i in lv) for lv in by_level]
        start = 0
        while start < len(tags):
            end = start + 1
            while end < len(tags) and (shared[start] and shared[end] or not wavefront):
                end += 1
            units.append(_unit(ordinal, level + start, by_level[start:end], specs, keys, reads, chip, shared[start]))
            start = end
        level += len(tags)
    return units


def _unit(segment: int, first_level: int, levels: Sequence[Sequence[int]], specs: Sequence[LayoutSoftCoreSpec],
          keys: Sequence[Optional[CopyKey]], reads: Sequence[frozenset], chip: ChipCores, wavefront: bool) -> Unit:
    """One unit over the segment positions of its ``levels``; values cross from a level to the last level reading
    them, a level of the segment beyond the unit included."""
    order = [i for level in levels for i in level]
    at = {i: k for k, i in enumerate(order)}
    depth = {i: d for d, level in enumerate(levels) for i in level}
    last: Dict[int, int] = {}
    for i, producers in enumerate(reads):
        for p in producers:
            if p in depth:
                last[p] = max(last.get(p, 0), depth.get(i, len(levels)))
    values = [[(int(specs[i].output_count), last[i]) for i in level if last.get(i, 0) > d]
              for d, level in enumerate(levels)]
    own = [specs[i] for i in order]
    if not wavefront:
        layers = [_layers(level, specs, [None] * len(specs)) for level in levels]
        return Unit(segment, first_level, layers, own, chip, None, values)
    wave = SegmentWave([[at[i] for i in level] for level in levels], [_key(keys[i]) for i in order],
                       [frozenset(at[p] for p in reads[i] if p in at) for i in order],
                       [specs[i].coalescing_group_id for i in order])
    return Unit(segment, first_level, [_layers(level, specs, keys) for level in levels], own, chip, wave, values)


def _key(key: Optional[CopyKey]) -> CopyKey:
    assert key is not None
    return key


def _layers(level: Sequence[int], specs: Sequence[LayoutSoftCoreSpec], keys: Sequence[Optional[CopyKey]]
            ) -> List[Layer]:
    tally: Dict[Optional[int], Dict[CopyKey, int]] = {}
    for i in level:
        held = tally.setdefault(specs[i].perceptron_index, {})
        if (key := keys[i]) is not None:
            held[key] = held.get(key, 0) + 1
    return [Layer(index, tuple(held), max(held.values(), default=0)) for index, held in tally.items()]
