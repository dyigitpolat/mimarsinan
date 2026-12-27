"""Where a segment's wavefront groups end: the closing rule (a group takes consecutive levels while one copy of each
of their keys packs together) or, declared (``wavefront_group_ends``), the partition stated as data.

[partition] The declaration names the program's levels after which a group ends, the levels numbered from 0 segment by
segment in the order the planner plans the segments; a segment's last level always ends its last group. Both planes
split it per segment by one rule (``segment_group_ends``). A partition moves no value and changes no operation: it
decides which passes share a load, so it is cost-only like the closing rule's own bound ``wavefront_group_cores``. A
group that one copy of each of its keys does not fit, a level that shares no bank inside a longer group, and a level
the program does not have are each refused by name."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from mimarsinan.mapping.platform.mapping_structure import PositionMultiplexingError
from mimarsinan.mapping.support.position_multiplexing import CopyKey
from mimarsinan.mapping.support.wavefront_copies import _packs

__all__ = ["level_plan", "segment_group_ends", "segment_levels"]

#: Per group: whether it is a wavefront (else W02's own runs) and its levels.
Groups = List[Tuple[bool, List[int]]]


def segment_levels(specs: Sequence[Any]) -> List[int]:
    """A segment's dependency levels (its specs' latency tags), in order."""
    return sorted({int(s.latency_tag or 0) for s in specs})


def segment_group_ends(ends: Optional[Sequence[int]], segments: Sequence[Sequence[Any]]
                       ) -> List[Optional[Tuple[int, ...]]]:
    """[partition] Per segment (its specs), the declared ends inside it as positions in its own levels; None per
    segment where nothing is declared. A level beyond the program's is refused by name."""
    if ends is None:
        return [None] * len(segments)
    out: List[Optional[Tuple[int, ...]]] = []
    first = 0
    for specs in segments:
        count = len(segment_levels(specs))
        out.append(tuple(int(e) - first for e in ends if first <= int(e) < first + count))
        first += count
    beyond = [int(e) for e in ends if int(e) >= first]
    if beyond:
        raise PositionMultiplexingError(f"wavefront_group_ends names program levels {beyond}, and the program has "
                                        f"{first} (numbered from 0, segment by segment)")
    return out


def level_plan(specs: Sequence[Any], keys: Sequence[Optional[CopyKey]], by_level: Dict[int, List[int]],
               levels: Sequence[int], cores_of: Callable[[Sequence[int]], Sequence[Any]], allow_coalescing: bool,
               allow_splitting: bool, limit: Optional[int] = None, label: str = "",
               ends: Optional[Sequence[int]] = None) -> Groups:
    """``(wavefront, levels)`` per group: consecutive levels while one copy of each of their keys packs together
    (within ``limit`` cores, where a group limit is declared), or the groups the declared ``ends`` state.
    ``cores_of``: the declared cores a group of the given levels may use."""
    first: Dict[CopyKey, int] = {}
    for i, key in enumerate(keys):
        if key is not None and key not in first:
            first[key] = i

    def level_keys(level: int) -> List[CopyKey]:
        return list(dict.fromkeys(k for i in by_level[level] if (k := keys[i]) is not None))

    def packs(group: Sequence[int], bound: Optional[int] = None) -> bool:
        return _packs([specs[first[k]] for lv in group for k in level_keys(lv)], cores_of(group), allow_coalescing,
                      allow_splitting, bound)

    def alone(level: int) -> bool:
        return all(keys[i] is not None for i in by_level[level]) and packs([level])

    def layout_packs(group: Sequence[int]) -> bool:  # the group's layout holds a key of two of its levels once
        return _packs([specs[first[k]] for k in dict.fromkeys(k for lv in group for k in level_keys(lv))],
                      cores_of(group), allow_coalescing, allow_splitting)

    if ends is not None:
        return _declared_groups(levels, ends, alone, layout_packs, label)
    plan: Groups = []
    current: List[int] = []
    for level in levels:
        if not alone(level):
            if current:
                plan.append((True, current))
            plan.append((False, [level]))
            current = []
            continue
        if limit is not None and not packs([level], limit):
            raise PositionMultiplexingError(
                f"layer_replication: wavefront_group_cores {int(limit)} is below one copy of level {level}'s banks in "
                f"{label}; declare a group limit of at least the cores one copy of every level takes")
        if current and not packs(current + [level], limit):
            plan.append((True, current))
            current = []
        current.append(level)
    if current:
        plan.append((True, current))
    return plan


def _declared_groups(levels: Sequence[int], ends: Sequence[int], alone: Callable[[int], bool],
                     packs: Callable[[Sequence[int]], bool], label: str) -> Groups:
    """[partition] The groups the declared ends state, each judged: every level of a longer group shares its banks
    and one copy of each of the group's keys packs; a level of its own that does not runs as W02's runs."""
    plan: Groups = []
    start = 0
    for end in dict.fromkeys([int(e) + 1 for e in ends] + [len(levels)]):
        group = [int(lv) for lv in levels[start:end]]
        wavefront = all(alone(lv) for lv in group)
        if len(group) > 1 and not wavefront:
            outside = [lv for lv in group if not alone(lv)]
            raise PositionMultiplexingError(
                f"wavefront_group_ends: the group of levels {group} in {label} holds levels {outside} that share no "
                "bank or whose banks do not pack alone; such a level is a group of its own (end a group before and "
                "after it)")
        if len(group) > 1 and not packs(group):
            raise PositionMultiplexingError(
                f"wavefront_group_ends: one copy of each bank of the group of levels {group} in {label} does not pack "
                "on the cores it may use; end the group earlier")
        plan.append((wavefront, group))
        start = end
    return plan
