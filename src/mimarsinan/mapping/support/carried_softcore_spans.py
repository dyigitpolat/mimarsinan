"""[H2] A candidate's carried-wire spans from its planned pass structure."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

from mimarsinan.mapping.support.group_carry import GroupReads, Reads, add_read, group_reads


def carried_softcore_spans(
    softcores: Sequence,
    pass_placements: Sequence[Sequence[Tuple[int, int]]],
    pair_wires,
    segment_of: Optional[Sequence[int]] = None,
    pass_slots: Optional[Sequence[Sequence[int]]] = None,
    groups: Optional[Sequence[Optional[int]]] = None,
) -> Tuple[Tuple[int, int, int, int], ...]:
    """[H2] A candidate's carried-wire spans, from its planned pass structure.

    The record's rule restated over layout facts: a producer read by a LATER
    pass of the SAME segment is carried, at the width of its whole published
    slice (the record sizes by the producing stage's output slice), live until
    its last consuming pass. Adjacency comes from the wire-census walk
    (``pair_wires``); membership from the planner's own placements — the same
    membership the NoC estimator prices carried re-entry traffic with [E5].
    ``segment_of``: each spec's segment the passes were planned in (the
    fragments' builder segments, ``noc.fragments.spec_segments``; [fix_b] the
    walk's runs), else its depth segment. [thru:w3] ``pass_slots`` (per pass, each
    placement's input slot, the fragments' ``pass_slots``): under the batch pipeline
    membership and spans are per input slot and spec, one span per input, as the
    record's stages carry them (``carried_wire_spans``). ``groups`` (per pass, its
    wavefront group or None): only the reads inside the producer's own group, so a
    span ends at the last pass that reads the value from the group's buffer.
    """
    segment_of = ([int(s) for s in segment_of] if segment_of is not None
                  else [_softcore_segment(softcore) for softcore in softcores])
    membership = _membership(pass_placements, pass_slots)
    last_read: Dict[Tuple[Optional[int], int], int] = {}
    for slot in sorted({b for b, _i in membership}, key=lambda b: -1 if b is None else b):
        for (producer, consumer) in pair_wires:
            produced = membership.get((slot, int(producer)))
            consumed = membership.get((slot, int(consumer)))
            if produced is None or consumed is None or consumed <= produced:
                continue
            if segment_of[int(producer)] != segment_of[int(consumer)]:
                continue  # a later SEGMENT is a host boundary, never a carry
            if groups is not None and (groups[produced] is None or groups[produced] != groups[consumed]):
                continue
            key = (slot, int(producer))
            last_read[key] = max(last_read.get(key, consumed), consumed)
    return tuple(
        (producer, int(softcores[producer].output_count),
         membership[(slot, producer)], last)
        for (slot, producer), last in sorted(last_read.items(), key=lambda kv: (-1 if kv[0][0] is None else kv[0][0],
                                                                                kv[0][1]))
    )


def _membership(pass_placements, pass_slots) -> Dict[Tuple[Optional[int], int], int]:
    """Per (input slot, spec) of the planned placements, its pass."""
    membership: Dict[Tuple[Optional[int], int], int] = {}
    for pass_index, placements in enumerate(pass_placements):
        slots = None if pass_slots is None else pass_slots[pass_index]
        for k, (softcore_index, _hardcore) in enumerate(placements):
            membership.setdefault((None if slots is None else int(slots[k]), int(softcore_index)), pass_index)
    return membership


def softcore_group_reads(softcores: Sequence, pass_placements: Sequence[Sequence[Tuple[int, int]]], pair_wires,
                         segment_of: Sequence[int], pass_slots: Optional[Sequence[Sequence[int]]],
                         groups: Sequence[Optional[int]]) -> GroupReads:
    """The values of a planned program that another wavefront group than their own reads (``groups``: per pass, its
    group or None): the candidate twin of ``pass_carry.stage_group_reads``, by the reader rule of
    :func:`carried_softcore_spans`."""
    membership = _membership(pass_placements, pass_slots)
    out: Reads = {}
    wires = sorted({(int(p), int(c)) for p, c in pair_wires if segment_of[int(p)] == segment_of[int(c)]})
    for slot in sorted({b for b, _i in membership}, key=lambda b: -1 if b is None else b):
        for producer, consumer in wires:
            made, read = membership.get((slot, producer)), membership.get((slot, consumer))
            if made is not None and read is not None and read > made:
                add_read(out, (slot, producer), producer, int(softcores[producer].output_count), made, read, groups)
    return group_reads(out)


def _softcore_segment(softcore) -> int:
    return int(getattr(softcore, "segment_id", 0) or 0)
