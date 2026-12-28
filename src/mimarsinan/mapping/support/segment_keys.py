"""The plan keys declared over the whole program, resolved to what each segment is planned with: one rule for the
shape-only plane (``pass_planner.plan_program_passes``) and the builder (``packing.scheduled_plan_inputs``)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.platform.mapping_structure import PositionMultiplexingError
from mimarsinan.mapping.support.plan_declarations import layer_copies_declaration, stationary_layers
from mimarsinan.mapping.support.resident_copies import resolve_layer_copies
from mimarsinan.mapping.support.stationary_cores import StationaryCores, reserve_stationary
from mimarsinan.mapping.support.wavefront_groups import segment_group_ends, segment_levels

__all__ = ["refuse_ends_outside_a_wavefront", "resolve_segment_keys"]

#: Per segment, its specs and which of them read their bank's one copy (None: all).
Segments = Sequence[Tuple[Sequence[LayoutSoftCoreSpec], Optional[Sequence[bool]]]]


def resolve_segment_keys(segments: Segments, plan_all: Callable[[Sequence[Dict[str, Any]]], Sequence[Any]],
                         core_types: Sequence[LayoutHardCoreType], *, layer_copies: Optional[Mapping[str, Any]],
                         wavefront_group_ends: Optional[Sequence[int]], allow_coalescing: bool, allow_splitting: bool,
                         label: str = "program") -> Tuple[Optional[Dict[int, int]], List[Dict[str, Any]]]:
    """The allotment of the layer copies (``resolve_layer_copies``; ``plan_all`` plans every segment with the keys it
    is given) and, per segment, the keyword arguments of its plan (``plan_segment_passes``): the allotment, its own
    group ends and its share of the stationary layers. Undeclared, each is None."""
    ends = segment_group_ends(wavefront_group_ends, [specs for specs, _shares in segments])
    kept = stationary_layers(layer_copies)
    held: Sequence[Optional[StationaryCores]] = [None] * len(segments)
    if kept:
        held = reserve_stationary(kept, layer_copies_declaration(layer_copies)["copies"], segments, core_types,
                                  allow_coalescing=allow_coalescing, allow_splitting=allow_splitting)

    def keys(copies: Optional[Mapping[int, int]]) -> List[Dict[str, Any]]:
        return [{"layer_copies": copies, "wavefront_group_ends": e, "stationary": s} for e, s in zip(ends, held)]

    copies = resolve_layer_copies(layer_copies, lambda c: plan_all(keys(c)), core_types,
                                  allow_coalescing=allow_coalescing, allow_splitting=allow_splitting, label=label)
    return copies, keys(copies)


def refuse_ends_outside_a_wavefront(ends: Optional[Sequence[int]], specs: Sequence[LayoutSoftCoreSpec]) -> None:
    """A segment that shares no bank (or holds operand cores) runs no wavefront group, so a declared end inside it
    states nothing the planner can do; refused by name. An end at its last level is the segment's own."""
    inside = [e for e in ends or () if e < len(segment_levels(specs)) - 1]
    if inside:
        raise PositionMultiplexingError(
            f"wavefront_group_ends ends a group after level(s) {inside} of a segment of {len(specs)} cores that runs "
            "no wavefront group (it shares no bank, or holds operand cores): name no level inside it")
