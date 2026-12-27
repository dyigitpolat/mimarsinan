"""[thru:w1] The copies of a wavefront group's keys: its layout as the packer places it, the fill rule and the
allotment."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, cast
from mimarsinan.mapping.layout.layout_packer import pack_layout
from mimarsinan.mapping.layout.layout_types import LayoutSoftCoreSpec
from mimarsinan.mapping.support.position_multiplexing import CopyKey
from mimarsinan.mapping.support.wavefront_plan import (
    WavefrontGroup as WavefrontGroup,
    WavefrontPlan as WavefrontPlan,
    segment_producers as segment_producers,
    census_producers as census_producers,
    refuse_without_wire_census as refuse_without_wire_census,
    refuse_layer_copies as refuse_layer_copies,
    Entry as Entry,
    slot_turns as slot_turns,
)


def layout_specs(specs: Sequence[LayoutSoftCoreSpec], template: Sequence[int],
                 copies: Optional[Sequence[int]]) -> List[LayoutSoftCoreSpec]:
    """[thru:w1] A group's layout as the packer places it: per key its template spec, once per copy (key by key, then
    copy by copy), every copy past the first its own equal spec (the packer tracks specs by identity)."""
    if copies is None:
        return [specs[i] for i in template]
    return [specs[i] if c == 0 else replace(specs[i]) for i, n in zip(template, copies) for c in range(int(n))]


def _packs(specs: Sequence[LayoutSoftCoreSpec], core_types, allow_coalescing: bool, allow_splitting: bool,
           limit: Optional[int] = None) -> bool:
    """Whether ``specs`` pack on the declared cores; [thru:w1] with ``limit``, on at most that many of them (a fused
    core counts its physical tiles)."""
    if not specs:
        return False
    packed = pack_layout(softcores=list(specs), core_types=core_types, allow_neuron_splitting=allow_splitting,
                         allow_coalescing=allow_coalescing)
    return packed.feasible and (limit is None or sum(c.tiles for c in packed.used_core_snapshots or ()) <= limit)


def _replicate(specs, keys, members, order: Sequence[CopyKey], template: Sequence[int], core_types,
               allow_coalescing: bool, allow_splitting: bool) -> Tuple[int, ...]:
    """[thru:w1] Per key of ``order``, its copies: one each, then one more at a time to the open key with the most
    instances per copy (ties to the earlier key) while the layout packs on the declared cores; a key closes when it
    holds a copy per instance or its next copy does not pack.

    [merge:fast] The same rule with fewer packs. The order of the trials does not depend on whether they pack, only on
    the counts, so the chain of trials is known before any pack. The first trial that does not pack is found by
    bisection over the chain (each trial's layout holds every earlier trial's copies, and a layout that packs is read
    as packing every layout it contains). That key closes there and the chain resumes from the last trial that packed.
    One bisection per closed key replaces one pack per copy (``_replicate_stepwise``, the rule pack by pack)."""
    count = {k: 0 for k in order}
    for i in members:
        count[keys[i]] += 1

    def packs(copies: Dict[CopyKey, int]) -> bool:
        return _packs(layout_specs(specs, template, [copies[k] for k in order]), core_types, allow_coalescing,
                      allow_splitting)

    def walk(copies: Dict[CopyKey, int], open_: List[CopyKey], steps: Optional[int]):
        """The chain from ``copies``: after ``steps`` trials (all, when None), every trial read as packing; returns
        the copies, the open keys, the trials taken and the key of the next trial (None when the chain ends)."""
        copies, open_, taken = dict(copies), list(open_), 0
        while open_ and (steps is None or taken < steps):
            best = open_[0]
            for k in open_[1:]:
                if count[k] * copies[best] > count[best] * copies[k]:
                    best = k
            copies[best] += 1
            taken += 1
            if copies[best] >= count[best]:
                open_.remove(best)
        nxt = None
        if open_:
            nxt = open_[0]
            for k in open_[1:]:
                if count[k] * copies[nxt] > count[nxt] * copies[k]:
                    nxt = k
        return copies, open_, taken, nxt

    copies = {k: 1 for k in order}
    open_ = [k for k in order if count[k] > 1]
    while open_:
        final, _, total, _ = walk(copies, open_, None)
        if packs(final):
            return tuple(final[k] for k in order)
        lo, hi = 0, total  # trial lo packs (lo = 0: the start, which the caller's level plan packed), trial hi does not
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if packs(walk(copies, open_, mid)[0]):
                lo = mid
            else:
                hi = mid
        copies, open_, _, failed = walk(copies, open_, lo)
        open_.remove(cast(CopyKey, failed))  # the key of the first trial that does not pack closes, as the stepwise rule closes it
    return tuple(copies[k] for k in order)


def _replicate_stepwise(specs, keys, members, order: Sequence[CopyKey], template: Sequence[int], core_types,
                        allow_coalescing: bool, allow_splitting: bool) -> Tuple[int, ...]:
    """[thru:w1] The owner's rule pack by pack (the throughput branch's ``_replicate``), kept as the reference of
    ``_replicate``'s bisection (tests/unit/mapping/pipelined_multiplexing/test_layer_copies_fast.py)."""
    count = {k: 0 for k in order}
    for i in members:
        count[keys[i]] += 1
    copies = {k: 1 for k in order}
    open_ = [k for k in order if count[k] > 1]
    while open_:
        best = open_[0]
        for k in open_[1:]:
            if count[k] * copies[best] > count[best] * copies[k]:
                best = k
        trial = {**copies, best: copies[best] + 1}
        if _packs(layout_specs(specs, template, [trial[k] for k in order]), core_types, allow_coalescing,
                  allow_splitting):
            copies = trial
            if copies[best] < count[best]:
                continue
        open_.remove(best)
    return tuple(copies[k] for k in order)


def allotted_copies(specs: Sequence[LayoutSoftCoreSpec], keys, members: Sequence[int],
                    order: Sequence[Optional[CopyKey]], template: Sequence[int], allotment: Mapping[int, int]
                    ) -> Tuple[int, ...]:
    """[resident] Per key of ``order``, its allotted copies: the allotment of its layer (the template spec's
    ``perceptron_index``; 1 where the allotment names none), at most one per instance of the key in the group."""
    count = {k: 0 for k in order}
    for i in members:
        count[keys[i]] += 1
    return tuple(max(1, min(int(allotment.get(specs[t].perceptron_index, 1)), count[k]))  # type: ignore[arg-type]
                 for k, t in zip(order, template))
