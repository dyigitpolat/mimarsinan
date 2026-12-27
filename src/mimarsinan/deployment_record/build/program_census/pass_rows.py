"""The rules the planes share: a schedule's segments as the passes they run as, and the boundary widths one group
holds itself."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple
from mimarsinan.deployment_record.build.pass_carry import (  # the candidate's carry census: re-exported
    boundary_widths_of, candidate_carry_census as candidate_carry_census,
)
from mimarsinan.deployment_record.build.payload_sizes import (  # the candidate's one programming census and its type
    CandidateProgramming as CandidateProgramming, candidate_programming_census as candidate_programming_census,
    pass_program_bytes as pass_program_bytes,
)
from mimarsinan.deployment_record.build.write_census import (
    BoundaryWidths,
)
from mimarsinan.deployment_record.schema import SegmentRecord
from mimarsinan.mapping.support.schedule.pass_carry import (
    group_held,
)
from mimarsinan.mapping.support.wavefront_stages import (
    pass_union)


def _split_widths(spans, replays, groups, at) -> Tuple[Tuple[BoundaryWidths, ...], Tuple[BoundaryWidths, ...]]:
    """[U-J targeted M2] A plane's per-boundary widths and their share one wavefront group holds itself
    (``pass_carry.group_held``, the carry census's rule), ``at`` the row of a span's (node, pass position)."""
    def widths(s, x) -> Tuple[BoundaryWidths, ...]:
        return boundary_widths_of(((w, at(n, a), at(n, b)) for n, w, a, b in s), ((w, at(n, r)) for n, w, r in x))

    return widths(spans, replays), widths(*group_held(spans, replays, groups))


def pass_segments(segments: Sequence[SegmentRecord]
                  ) -> List[Tuple[SegmentRecord, Optional[FrozenSet[int]], Tuple[int, ...]]]:
    """[thru:w3] A sealed schedule's segments as the passes they run as, each with the input slots it serves (None
    without the batch pipeline) and its members' stage indices: each segment its own pass, or, where the segments state
    input slots, the segments of one (segment, pass index), one per input slot, as one (``pass_union``): each core
    once, the loading segment's fields, the dark cores no member evaluates."""
    if all(segment.input_slot is None for segment in segments):
        return [(segment, None, (int(segment.stage_index),)) for segment in segments]
    groups: Dict[Tuple[int, int], List[SegmentRecord]] = {}
    for segment in segments:
        groups.setdefault((int(segment.segment_index), int(segment.pass_index)), []).append(segment)
    out = []
    for members in groups.values():
        union = pass_union([(len(m.cores), m.core_ordinals, frozenset(m.dark_core_indices or ()),
                             m.programming == "resident") for m in members])
        lead = members[union.loader if union.loader is not None else 0]

        def per_core(values_of) -> Optional[Tuple]:  # a member's per-core field at the pass's cores, None if unstated
            values = [values_of(m) for m in members]
            return None if any(v is None for v in values) else tuple(values[m][i] for m, i in union.cores)

        pins = per_core(lambda m: None if m.resident_core_indices is None else
                        [h in m.resident_core_indices for h in range(len(m.cores))])
        merged = replace(lead, cores=tuple(members[m].cores[i] for m, i in union.cores),
                         programming="resident" if union.loader is None else lead.programming,
                         dark_core_indices=tuple(sorted(union.dark)) or None, core_ordinals=union.ordinals,
                         resident_core_indices=None if pins is None else tuple(k for k, pin in enumerate(pins) if pin),
                         operand_core_cells=per_core(lambda m: m.operand_core_cells), input_slot=None)
        out.append((merged, frozenset(int(m.input_slot) for m in members if m.input_slot is not None),
                    tuple(int(m.stage_index) for m in members)))
    return out
