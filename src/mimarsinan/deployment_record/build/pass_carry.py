"""Seal what crossed the intra-segment pass boundaries, and under which discipline; the candidate's carry census and
each wavefront group's on-chip carry (the programming census is ``payload_sizes``' one census)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from mimarsinan.deployment_record.build.write_census import BoundaryWidths
from mimarsinan.mapping.noc.fragments import delayed_carry_wires, spec_segments
from mimarsinan.mapping.support.group_carry import interval_transfers
from mimarsinan.mapping.support.period_census import boundary_crossings
from mimarsinan.mapping.support.schedule.pass_carry import (
    PEAK_BESIDE,
    carried_softcore_spans,
    carried_wire_spans,
    carry_census_from_spans,
    pass_carry_census,
)
from mimarsinan.mapping.support.carried_softcore_spans import softcore_group_reads
from mimarsinan.deployment_record.schema import PassCarryRecord
from mimarsinan.mapping.support.wavefront_stages import program_groups, stage_groups


def carry_record_from_mapping(
    hybrid_mapping: Any, timesteps: Any, transfer: Any
) -> Optional[PassCarryRecord]:
    """The intra-segment pass-boundary census, or None when nothing crosses one.

    A program that DOES carry but was handed no timestep count or discipline would
    silently drop the fact that the two disciplines are different computations, so
    that combination raises rather than sealing a None.
    """
    if not carried_wire_spans(hybrid_mapping.stages):
        return None
    if timesteps is None or transfer is None:
        raise ValueError(
            "this program cuts a neural segment into passes, so the record must "
            "state what crossed those boundaries and under which discipline; "
            f"got timesteps={timesteps!r}, pass_transfer={transfer!r}"
        )
    census = pass_carry_census(hybrid_mapping.stages, int(timesteps), str(transfer))
    return PassCarryRecord(
        transfer=str(transfer), timesteps=int(timesteps), **census,
    )


def candidate_carry_census(softcores: Sequence[Any], noc: Any, *, timesteps: Any,
                           pass_transfer: Any) -> Optional[Dict[str, int]]:
    """[H2] The candidate's carry census, or None without the wire census, discipline or window.

    A pass structure with no crossing wire is a KNOWN zero, not an unknown. The spans and the delayed slices
    (``delayed_carry_wires``) are read in the segmentation the fragments were planned under.
    """
    if noc is None or noc.census is None or pass_transfer is None or timesteps is None:
        return None
    segments, groups = spec_segments(softcores, getattr(noc, "runs", None)), program_groups(noc.pass_programs)
    intervals = getattr(noc, "pass_intervals", None)

    def spans(own_group: Optional[Sequence[Optional[int]]] = None):
        return carried_softcore_spans(softcores, noc.pass_placements, noc.census.pair_wires, segments,
                                      getattr(noc, "pass_slots", None), own_group)  # [thru:w3] per input slot

    return carry_census_from_spans(
        spans(), boundary_count=len(noc.pass_placements), timesteps=int(timesteps), transfer=str(pass_transfer),
        extra_in=delayed_carry_wires(softcores, noc), groups=groups,
        own_reads=spans(groups) if any(g is not None for g in groups) else None,
        intervals=intervals, crossing_reads=() if intervals is None else softcore_group_reads(
            softcores, noc.pass_placements, noc.census.pair_wires, segments, getattr(noc, "pass_slots", None), groups),
    )


def candidate_transfers(softcores: Sequence[Any], noc: Any) -> Optional[Tuple[Tuple[int, int], ...]]:
    """The candidate twin of ``pass_carry.program_transfers``: per barrier interval, the carried values it first reads
    and makes for other groups; None without the wire census too."""
    intervals, groups = getattr(noc, "pass_intervals", None), program_groups(noc.pass_programs)
    if noc.census is None or intervals is None:
        return None
    return interval_transfers(softcore_group_reads(
        softcores, noc.pass_placements, noc.census.pair_wires, spec_segments(softcores, getattr(noc, "runs", None)),
        getattr(noc, "pass_slots", None), groups), groups, intervals)


def wavefront_carry(stages: Any, timesteps: Any, transfer: Any, beside: bool = False) -> Dict[int, Dict[str, int]]:
    """[U-F4] Per wavefront group (by its first pass's stage index), the census of the wires it produces and reads
    (``onchip_*``); empty for a program without one, or a build stating no window or discipline. ``beside``: with the
    buffer's peak where the values that cross groups move beside the computation (``PEAK_BESIDE``)."""
    groups = stage_groups(stages)
    if timesteps is None or transfer is None or not any(g is not None for g in groups):
        return {}
    out: Dict[int, Dict[str, int]] = {}
    for head in sorted({g for g in groups if g is not None}):
        own = tuple(g if g == head else None for g in groups)
        census = pass_carry_census(stages, int(timesteps), str(transfer), groups=own)
        out[head] = {k: int(census.get(k, 0)) for k in ("onchip_out_bytes", "onchip_in_bytes", "onchip_peak_live_bytes",
                                                        "onchip_peak_live_elements") + ((PEAK_BESIDE,) if beside else ())}
    return out


def boundary_widths_of(crossings: Iterable[Tuple[int, int, int]],
                       replayed: Iterable[Tuple[int, int]] = ()) -> Tuple[BoundaryWidths, ...]:
    """Per-boundary carried widths from ``(width, producing position, last consuming position)``:
    a wire is read out after its producing pass and re-injected before its last consuming pass
    (one crossing per direction, as the dense census counts); ``replayed``: ``(width, reading position)``
    per delayed slice beyond one per producer and pass, one more re-injection before its reading pass.
    The one rule of every plane, the plan's included [W03]: ``period_census.boundary_crossings``."""
    return boundary_crossings(crossings, replayed)
