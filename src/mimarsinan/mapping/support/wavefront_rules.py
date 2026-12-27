"""The producers that order a wavefront, the refusals both planes share and the slot turns of a pass."""

from __future__ import annotations

from typing import Collection, List, Optional, Sequence, Tuple
from mimarsinan.mapping.platform.mapping_structure import PositionMultiplexingError


def segment_producers(producers: Optional[Sequence[Collection[int]]], members: Sequence[int]
                      ) -> Optional[List[frozenset]]:
    """The producers of a segment's specs (``members``: their program indices) as segment positions, the reads of
    specs outside the segment dropped (an earlier segment's values arrive as segment input); None without any."""
    if producers is None:
        return None
    position = {int(i): k for k, i in enumerate(members)}
    return [frozenset(position[int(p)] for p in producers[int(i)] if int(p) in position) for i in members]


def census_producers(census, count: int) -> Optional[List[frozenset]]:
    """Per spec (program index), the specs it reads on the layout walk's wire census (``pair_wires``); None without
    one."""
    if census is None:
        return None
    reads: List[set] = [set() for _ in range(int(count))]
    for producer, consumer in census.pair_wires:
        reads[int(consumer)].add(int(producer))
    return [frozenset(r) for r in reads]


def refuse_without_wire_census(caller: str, pipelined: Optional[bool]) -> None:
    """A caller that holds no wire census cannot order a wavefront: a declared ``pipelined_multiplexing`` refuses
    there by name."""
    if pipelined:
        raise PositionMultiplexingError(
            f"pipelined_multiplexing orders each pass by the instances it reads, and {caller} holds no wire census "
            "of the layout walk to read them from")


def refuse_layer_copies(layer_replication: Optional[bool], wavefront_group_cores: Optional[int],
                        pipelined_multiplexing: Optional[bool] = None, layer_copies: Optional[object] = None,
                        wavefront_group_ends: Optional[Sequence[int]] = None) -> None:
    """[thru:k, thru:w1] The layer copies' keys reach the one planner on both planes, which plans the copies of a
    declared ``layer_replication`` in every wavefront group; a declaration the planner cannot serve refuses by name: a
    group limit without ``layer_replication``, and ``layer_replication`` without the wavefront it copies. [resident]
    An allocation or allotment (``layer_copies``) without ``layer_replication`` likewise. [partition] Declared group
    ends (``wavefront_group_ends``) need the wavefront whose groups they end, and state what ``wavefront_group_cores``
    bounds, so the two together refuse."""
    if wavefront_group_ends is not None and not pipelined_multiplexing:
        raise PositionMultiplexingError("wavefront_group_ends states where the wavefront groups of "
                                        "pipelined_multiplexing end: it needs pipelined_multiplexing")
    if wavefront_group_ends is not None and wavefront_group_cores is not None:
        raise PositionMultiplexingError("wavefront_group_ends states where every wavefront group ends, and "
                                        "wavefront_group_cores bounds the rule that would end them: declare one of them")
    if layer_copies is not None and not layer_replication:
        raise PositionMultiplexingError("layer_copies allots the copies of layer_replication's wavefront groups: it "
                                        "needs layer_replication")
    if wavefront_group_cores is not None and not layer_replication:
        raise PositionMultiplexingError("wavefront_group_cores bounds the cores one copy of a wavefront group takes so "
                                        "that the rest hold copies: it needs layer_replication")
    if layer_replication and not pipelined_multiplexing:
        raise PositionMultiplexingError("layer_replication copies the banks of a wavefront group of "
                                        "pipelined_multiplexing; without pipelined_multiplexing there is no group")


Entry = Tuple[int, int]   # [thru:w2] (input slot, member): one instance of one input


def slot_turns(heads: Sequence[bool], slots: int) -> List[Tuple[int, int, bool]]:
    """[thru:w5] The group rule for the passes outside every wavefront group, each as a group of one pass: under a
    declared ``batch_pipeline_slots`` B every planned pass (``heads``: per pass, whether it loads its weights) serves the
    run's B inputs in B consecutive passes, input slot 0 to B-1 (its one copy computes one instance per pass), slot 0's
    with the pass's own load and every other slot's resident on the layout it loads. Every producer of such a pass ran,
    for every slot, in an earlier pass (an earlier group's, or an earlier planned pass's turns), so each slot's reads are
    of its own earlier values. Per run pass, ``(planned pass, input slot, whether it loads)``."""
    return [(q, b, bool(head) and b == 0) for q, head in enumerate(heads) for b in range(int(slots))]
