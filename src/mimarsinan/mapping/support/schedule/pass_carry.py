"""The stage-level carry census: what crosses a program's pass boundaries.

:mod:`pass_cut` answers the question over a segment's CORE DAG, before packing. This
module answers it over the packed program's stages, which is what a record can seal and
a cost model can price. Both read the same rule — a wire read by a later PASS of the
same segment crosses verbatim or collapses; a wire read by a later SEGMENT is a host
boundary and always collapses.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from mimarsinan.mapping.support.carry_bytes import (
    boundary_transfer_bytes as boundary_transfer_bytes,
    carried_wire_bytes as carried_wire_bytes,
    peak_live as peak_live,
)
from mimarsinan.mapping.support.barrier_intervals import barrier_interval, position_intervals
from mimarsinan.mapping.support.group_carry import (
    GroupReads, _segment_of, _slot_of, _stage_reads, crossing_spans, group_reloads, interval_transfers, same_input,
    spans_beside, stage_group_reads)
from mimarsinan.mapping.support.wavefront_stages import input_slot, stage_groups
from mimarsinan.mapping.support.carried_softcore_spans import (
    carried_softcore_spans as carried_softcore_spans,
    _softcore_segment as _softcore_segment,
)

#: The census key of the buffer's peak, in values, where crossing values move beside the computation.
PEAK_BESIDE = "onchip_peak_beside_elements"


def carried_wire_spans(stages: Sequence, groups: Optional[Sequence[Optional[int]]] = None
                       ) -> Tuple[Tuple[int, int, int, int], ...]:
    """``(node_id, width, produced_in, last_consumed_in)`` per carried wire.

    The census twin of :func:`carried_outputs_by_stage`, over the same reader map:
    widths come from the producing stage's own output slice, so nothing re-derives a
    size the program already states. [thru:w3] Under the batch pipeline a wire is one
    input's: a stage of one input slot reads only its slot's values, so a producer's
    readers are the later stages of its own input (``same_input``), one span per input
    slot and node. ``groups`` (per stage, its wavefront group or None): only the reads
    inside the producer's own group.
    """
    reads = _stage_reads(stages)
    spans = []
    for index, stage in enumerate(stages):
        segment = _segment_of(stage)
        if segment is None:
            continue
        for slice_ in getattr(stage, "output_map", ()) or ():
            node_id = int(slice_.node_id)
            later = [
                reader for reader in reads.get(node_id, ())
                if reader > index and _segment_of(stages[reader]) == segment
                and same_input(stage, stages[reader])
                and (groups is None or (groups[index] is not None and groups[index] == groups[reader]))
            ]
            if later:
                spans.append((node_id, int(slice_.size), index, max(later)))
    return tuple(spans)


def delayed_input_slices(stages: Sequence) -> Tuple[Tuple[int, int, int], ...]:
    """[U1 W10] ``(node_id, width, reading stage)`` per carried input slice a pass reads beyond its first slice of
    that producer: the builder replays a carried producer once per delivery delay (``pass_timing``), and each slice
    beyond the first crosses the chip boundary once more, at the producer's width (G5 report 23.6), the width the
    dense crossing counts too, also where the pass reads only part of the producer. The record twin of
    ``noc.fragments.delayed_carry_wires``. [thru:w3] Under the batch pipeline per input slot and node. Where passes
    share barriers, a value that several groups read is loaded once per group (``group_reloads``)."""
    produced: Dict[Tuple[Optional[int], Optional[int]], Dict[int, int]] = {}
    out = []
    for index, stage in enumerate(stages):
        segment = _segment_of(stage)
        if segment is None:
            continue
        carried = produced.setdefault((segment, _slot_of(stage)), {})  # [thru:w3] one input's producers
        seen: set = set()
        for slice_ in getattr(stage, "input_map", ()) or ():
            node_id = int(slice_.node_id)
            if node_id in carried and node_id in seen:
                out.append((node_id, carried[node_id], index))
            seen.add(node_id)
        for s in getattr(stage, "output_map", ()) or ():
            carried[int(s.node_id)] = carried.get(int(s.node_id), 0) + int(s.size)
    if any(barrier_interval(stage) is not None for stage in stages):
        out.extend(group_reloads(stage_group_reads(stages, stage_groups(stages))))
    return tuple(out)


def carry_census_from_spans(
    spans: Sequence[Tuple[int, int, int, int]],
    *,
    boundary_count: int,
    timesteps: int,
    transfer: str,
    extra_in: Sequence[Tuple[int, int, int]] = (),
    groups: Optional[Sequence[Optional[int]]] = None,
    own_reads: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    intervals: Optional[Sequence[int]] = None,
    crossing_reads: GroupReads = (),
) -> Dict[str, int]:
    """The carry census of ANY pass structure that can state its spans.

    ONE census for both completenesses: the record produces spans from its
    sealed hybrid stages (:func:`carried_wire_spans`), a search candidate from
    its planned pass placements (:func:`carried_softcore_spans`) — the same
    numbers because this is the same function. Wires whose live ranges do not
    overlap share the buffer, so the peak is the worst boundary rather than
    the total — the register-allocation shape, priced under whichever
    discipline the run actually executes. ``extra_in``: ``(node, width, pass)``
    per delayed slice beyond one per producer and pass (:func:`delayed_input_slices`,
    ``delayed_carry_wires``), each one more boundary-in crossing of the buffered raster. [U-F4] ``groups`` (per
    boundary position, its wavefront group or None) adds the share of the census held inside one group
    (``onchip_*``), which a declared on-chip carry buffer keeps off the boundary; its live peak is stated in carried
    values too (``onchip_peak_live_elements``), so each domain sizes it at its own grid. ``own_reads``: the spans up to
    the last read inside the producing group. A value that a later group reads too crosses the boundary, and it also
    takes room in the buffer until its own group has read it, so the peak counts it; without them the peak counts the
    values read by one group alone. ``intervals`` (per boundary position, its barrier interval, None: one per pass): a
    value stays from the interval that produces it until the interval that reads it last ends (``_peak``), and the
    buffer also holds the values that cross groups (``crossing_reads``, ``crossing_spans``); ``PEAK_BESIDE`` states the
    peak where these move beside the computation.
    """
    held = [(carried_wire_bytes(w, timesteps, transfer), start, end) for _, w, start, end in spans]
    total = sum(size for size, _, _ in held)
    peak = _peak(held, int(boundary_count), intervals)
    crossing = sum(
        boundary_transfer_bytes(width=w, timesteps=timesteps)
        for _, w, _, _ in spans
    )
    replayed = sum(boundary_transfer_bytes(width=w, timesteps=timesteps) for _, w, _ in extra_in)
    census = {
        "carried_wires": len(spans),
        "carried_bytes": total,
        "peak_live_bytes": peak,
        # [E3] Charged per DIRECTION: the two crossings ride different
        # channels and are priced by different constants.
        "boundary_out_bytes": crossing,
        "boundary_in_bytes": crossing + replayed,
    }
    if groups is not None and any(g is not None for g in groups):
        census.update(_onchip_share(spans, extra_in, groups, own_reads, timesteps=timesteps, transfer=transfer,
                                    intervals=intervals,
                                    crossing=() if intervals is None else crossing_spans(crossing_reads, groups)))
        if intervals is not None and own_reads is not None:
            census[PEAK_BESIDE] = _peak_beside(own_reads, crossing_reads, groups, intervals)
    return census


def _peak_beside(own_reads: Sequence[Tuple[int, int, int, int]], crossing_reads: GroupReads,
                 groups: Sequence[Optional[int]], intervals: Sequence[int]) -> int:
    """The most values the on-chip buffer holds in one interval where the values that cross groups move beside the
    computation (``spans_beside``)."""
    held = [(w, intervals[a], intervals[b] + 1) for _, w, a, b in own_reads]
    held += [(w, a, b + 1) for w, a, b in spans_beside(crossing_reads, groups, intervals)]
    return peak_live(held, max(intervals, default=-1) + 1)


def program_transfers(stages: Sequence) -> Optional[Tuple[Tuple[int, int], ...]]:
    """``interval_transfers`` of a built program, over the intervals of its neural stages."""
    positions = pass_positions(stages)
    at = list(range(len(stages))) if positions is None else list(positions)
    intervals, groups = position_intervals(stages, at), stage_groups(stages)
    if intervals is None:
        return None
    own = {n: k for k, n in enumerate(sorted({intervals[p] for p, s in zip(at, stages) if s.kind == "neural"}))}
    return interval_transfers(stage_group_reads(stages, groups), groups, [own.get(intervals[p], 0) for p in at])


def _peak(held: Sequence[Tuple[int, int, int]], count: int, intervals: Optional[Sequence[int]]) -> int:
    """The most the ``(size, producing position, last reading position)`` values hold at once: over the boundaries
    between passes, or, where passes share barriers, over the intervals from the producing to the last reading one, both
    included, since the order of an interval's passes on different cores is open."""
    if intervals is None:
        return peak_live(held, count)
    return peak_live([(size, intervals[a], intervals[b] + 1) for size, a, b in held], max(intervals, default=-1) + 1)


def group_held(spans, extra_in, groups) -> Tuple[list, list]:
    """[U-F4] The spans and delayed slices one wavefront group produces and reads itself (``groups``: per pass
    position, its group or None): the share a declared on-chip carry buffer keeps off the boundary. [U-J targeted M2]
    One rule for the census's bytes (``_onchip_share``) and the per-boundary split (``ProgramPasses``)."""
    inside = [(n, w, a, b) for n, w, a, b in spans if groups[a] is not None and groups[a] == groups[b]]
    held = {n: groups[a] for n, _w, a, _b in inside}
    return inside, [(n, w, reader) for n, w, reader in extra_in if n in held and groups[reader] == held[n]]


def _onchip_share(spans, extra_in, groups, own_reads, *, timesteps: int, transfer: str,
                  intervals: Optional[Sequence[int]] = None, crossing: Sequence[Tuple[int, int, int, int]] = ()
                  ) -> Dict[str, int]:
    """[U-F4] The census of the wires one wavefront group produces and reads: its crossings (out, and in with the
    group's own replays) and the peak live carry over its pass boundaries, in the transfer's buffered bytes and in
    carried values (every wire's bytes are its width times one per-value size, so one boundary holds both peaks). The
    peak reads ``own_reads``, which hold the values that a later group reads too, and the stays of the values that cross
    groups (``crossing``)."""
    inside, replays = group_held(spans, extra_in, groups)
    out = sum(boundary_transfer_bytes(width=w, timesteps=timesteps) for _, w, _, _ in inside)
    again = sum(boundary_transfer_bytes(width=w, timesteps=timesteps) for _n, w, _reader in replays)
    live = [*(inside if own_reads is None else own_reads), *crossing]
    peak = _peak([(carried_wire_bytes(w, timesteps, transfer), a, b) for _, w, a, b in live], len(groups), intervals)
    return {"onchip_out_bytes": out, "onchip_in_bytes": out + again, "onchip_peak_live_bytes": peak,
            "onchip_peak_live_elements": _peak([(w, a, b) for _, w, a, b in live], len(groups), intervals)}


def pass_carry_census(
    stages: Sequence, timesteps: int, transfer: str, groups: Optional[Sequence[Optional[int]]] = None,
) -> Dict[str, int]:
    """The sealed program's census — spans and delayed slices from its own hybrid stages (``groups``: per stage, its
    wavefront group, [U-F4]). [thru:w3] A program of input slots is read at its pass positions (``pass_positions``):
    the stages of one pass, one per input slot, run as one pass, so a span lives over passes, as the candidate plane
    counts it."""
    spans, extra = carried_wire_spans(stages), delayed_input_slices(stages)
    own = None if groups is None else carried_wire_spans(stages, groups)
    positions = pass_positions(stages)
    intervals = position_intervals(stages, range(len(stages)) if positions is None else positions)
    crossing = () if groups is None or intervals is None else stage_group_reads(stages, groups)
    if positions is None:
        return carry_census_from_spans(spans, boundary_count=len(stages), timesteps=timesteps, transfer=transfer,
                                       extra_in=extra, groups=groups, own_reads=own, intervals=intervals,
                                       crossing_reads=crossing)
    at = list(positions)
    placed: List[Optional[int]] = [None] * (max(at, default=-1) + 1)
    for index, group in enumerate(groups or ()):
        if group is not None:
            placed[at[index]] = group
    return carry_census_from_spans(
        [(n, w, at[a], at[b]) for n, w, a, b in spans], boundary_count=len(placed), timesteps=timesteps,
        transfer=transfer, extra_in=[(n, w, at[r]) for n, w, r in extra],
        groups=None if groups is None else placed,
        own_reads=None if own is None else [(n, w, at[a], at[b]) for n, w, a, b in own], intervals=intervals,
        crossing_reads=tuple((n, w, at[a], own_group, tuple((g, at[f], at[r]) for g, f, r in reads))
                             for n, w, a, own_group, reads in crossing),
    )


def pass_positions(stages: Sequence) -> Optional[Tuple[int, ...]]:
    """[thru:w3] Per stage of a program of input slots, its pass position: the stages of one (segment, pass index),
    one per input slot, share one, every other stage holds its own, in program order. None for a program without input
    slots (each stage its own position)."""
    if not any(input_slot(stage) is not None for stage in stages):
        return None
    out: List[int] = []
    seen: Dict[Tuple[int, int], int] = {}
    count = 0
    for stage in stages:
        key = None
        if getattr(stage, "kind", None) == "neural" and getattr(stage, "schedule_segment_index", None) is not None:
            key = (int(stage.schedule_segment_index), int(getattr(stage, "schedule_pass_index", 0) or 0))
        if key is not None and key in seen:
            out.append(seen[key])
            continue
        if key is not None:
            seen[key] = count
        out.append(count)
        count += 1
    return tuple(out)


def carried_outputs_by_stage(stages: Sequence) -> Dict[int, Tuple[int, ...]]:
    """``{stage_index: node_ids whose raster a LATER pass of the same segment reads}``.

    Duck-typed on the hybrid stages: a wire read by a later pass of the SAME segment
    is an intra-segment pass boundary and must cross verbatim; a wire read by a later
    SEGMENT crosses a host boundary and collapses to counts by design. Distinguishing
    them is the whole of the transfer rule, and it is one comparison. [thru:w3] Under
    the batch pipeline a later pass of another input slot never reads it (``same_input``).
    """
    reads: Dict[int, List[int]] = {}
    for index, stage in enumerate(stages):
        if getattr(stage, "kind", None) != "neural":
            continue
        if getattr(stage, "schedule_segment_index", None) is None:
            continue
        for slice_ in getattr(stage, "input_map", ()) or ():
            reads.setdefault(int(slice_.node_id), []).append(index)
    carried: Dict[int, Tuple[int, ...]] = {}
    for index, stage in enumerate(stages):
        if getattr(stage, "kind", None) != "neural":
            continue
        segment = getattr(stage, "schedule_segment_index", None)
        if segment is None:
            continue
        ids = []
        for slice_ in getattr(stage, "output_map", ()) or ():
            node_id = int(slice_.node_id)
            for reader in reads.get(node_id, ()):
                if reader <= index or not same_input(stage, stages[reader]):  # [thru:w3] one input's readers
                    continue
                if getattr(stages[reader], "schedule_segment_index", None) == segment:
                    ids.append(node_id)
                    break
        if ids:
            carried[index] = tuple(sorted(set(ids)))
    return carried
