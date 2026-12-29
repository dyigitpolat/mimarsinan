"""What the values that cross wavefront groups cost where passes share barriers: room in the on-chip buffer and loads.

A value that a later group reads leaves the chip after its group's pass and comes back once for each group that reads
it. It takes room in the buffer in the barrier interval that produces it, until it has left, and in every group that
reads it, from the first interval that reads it to the last one. Both planes state per value the groups that read it
(``GroupReads``), from the built stages (``stage_group_reads``) or from the planned placements
(``softcore_group_reads``), and one rule turns them into the buffer's spans (``crossing_spans``) and into the loads
beyond the first (``group_reloads``). A pass outside every group reads and stores for itself alone.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from mimarsinan.mapping.support.wavefront_stages import input_slot

#: ``(node, width, producing position, whether its own group reads it, ((reading group or None, first, last), ...))``
#: per value that another group reads.
GroupReads = Tuple[Tuple[int, int, int, bool, Tuple[Tuple[Optional[int], int, int], ...]], ...]
#: Per value its node, width, producing position and, per reading pass group, the first and the last read.
Reads = Dict[Any, Tuple[int, int, int, Dict[Any, List[int]]]]
_OWN = "own group"


def add_read(out: Reads, key: Any, node: int, width: int, made: int, reader: int,
             groups: Sequence[Optional[int]]) -> None:
    """One read of the value ``key`` by the pass at ``reader`` (``groups``: per pass, its group or None)."""
    group = groups[reader]
    reads = _OWN if group is not None and group == groups[made] else (group, None if group is not None else reader)
    held = out.setdefault(key, (node, width, made, {}))[3].setdefault(reads, [reader, reader])
    held[0], held[1] = min(held[0], reader), max(held[1], reader)


def group_reads(out: Reads) -> GroupReads:
    """The values of ``out`` that another group than their own reads."""
    return tuple((node, width, made, _OWN in spans,
                  tuple((key[0], first, last) for key, (first, last) in sorted(spans.items(), key=lambda kv: kv[1])
                        if key != _OWN))
                 for node, width, made, spans in out.values() if set(spans) - {_OWN})


def crossing_spans(reads: GroupReads, groups: Sequence[Optional[int]]) -> List[Tuple[int, int, int, int]]:
    """``(node, width, first, last)`` per stay of a crossing value in the buffer of a wavefront group, beside its stay
    for the reads of its own group (which the group's own spans state)."""
    out = []
    for node, width, made, own, spans in reads:
        if groups[made] is not None and not own:
            out.append((node, width, made, made))
        out.extend((node, width, first, last) for group, first, last in spans if groups[first] is not None)
    return out


def group_reloads(reads: GroupReads) -> List[Tuple[int, int, int]]:
    """``(node, width, first reading position)`` per group beyond the first that reads a crossing value: each loads it
    once more."""
    return [(node, width, first) for node, width, _made, _own, spans in reads for _group, first, _last in spans[1:]]


def interval_transfers(reads: GroupReads, groups: Sequence[Optional[int]], intervals: Optional[Sequence[int]]
                       ) -> Optional[Tuple[Tuple[int, int], ...]]:
    """Per barrier interval of a program (``intervals``: per pass position, its interval over the program), the values of
    other groups that it reads first, once per reading group, and the values it makes for other groups. None
    without stated intervals, or where a pass outside every group makes or reads such a value."""
    if intervals is None or any(groups[made] is None or any(g is None for g, _f, _l in spans)
                                for _node, _width, made, _own, spans in reads):
        return None
    out = [[0, 0] for _ in range(max(intervals, default=-1) + 1)]
    for _node, width, made, _own, spans in reads:
        out[intervals[made]][1] += width
        for _group, first, _last in spans:
            out[intervals[first]][0] += width
    return tuple((into, made) for into, made in out)


def spans_beside(reads: GroupReads, groups: Sequence[Optional[int]], intervals: Sequence[int]
                 ) -> List[Tuple[int, int, int]]:
    """``(width, first, last)`` over the intervals per stay of a crossing value in the buffer where values move beside
    the computation (``transfer_bytes_beside_pass``): from the interval before the first that reads it, and until the
    interval after the one that makes it. The runs of a load follow each other, so a value that the first interval of
    its group reads enters in the last one, and a value that the last one makes leaves in the first."""
    ends: Dict[int, Tuple[int, int]] = {}
    for position, group in enumerate(groups):
        if group is not None:
            first, last = ends.get(group, (intervals[position],) * 2)
            ends[group] = min(first, intervals[position]), max(last, intervals[position])
    out: List[Tuple[int, int, int]] = []
    for _node, width, made, own, spans in reads:
        group = groups[made]
        if group is not None:
            (first, last), at = ends[group], intervals[made]
            if at < last and not own:
                out.append((width, at, at + 1))
            elif at == last:  # its own group reads no value of its last interval
                out.append((width, at, at))
                out.extend([(width, first, first)] if first < last else [])
        for reader, begin, end in spans:
            if reader is None:
                continue
            (first, last), a, z = ends[reader], intervals[begin], intervals[end]
            out.append((width, max(a - 1, first), z))
            if a == first and z < last:
                out.append((width, last, last))
    return out


def stage_group_reads(stages: Sequence, groups: Sequence[Optional[int]]) -> GroupReads:
    """The values of a built program that another wavefront group than their own reads, by the reader rule of
    ``pass_carry.carried_wire_spans`` (``groups``: per stage, its group or None)."""
    reads = _stage_reads(stages)
    out: Reads = {}
    for index, stage in enumerate(stages):
        segment = _segment_of(stage)
        if segment is None:
            continue
        for slice_ in getattr(stage, "output_map", ()) or ():
            node = int(slice_.node_id)
            for reader in reads.get(node, ()):
                if reader > index and _segment_of(stages[reader]) == segment and same_input(stage, stages[reader]):
                    add_read(out, (index, node, int(slice_.offset)), node, int(slice_.size), index, reader, groups)
    return group_reads(out)


def _slot_of(stage) -> Optional[int]:
    slot = input_slot(stage)
    return None if slot is None else int(slot.slot)


def same_input(producer, reader) -> bool:
    """[thru:w3] Whether ``reader`` reads ``producer``'s values: always without the batch pipeline; under it only within
    one input slot (a stage that names no slot serves every input)."""
    a, b = _slot_of(producer), _slot_of(reader)
    return a is None or b is None or a == b


def _segment_of(stage):
    if getattr(stage, "kind", None) != "neural":
        return None
    return getattr(stage, "schedule_segment_index", None)


def _stage_reads(stages: Sequence) -> Dict[int, List[int]]:
    reads: Dict[int, List[int]] = {}
    for index, stage in enumerate(stages):
        if _segment_of(stage) is None:
            continue
        for slice_ in getattr(stage, "input_map", ()) or ():
            reads.setdefault(int(slice_.node_id), []).append(index)
    return reads
