"""Distinct-wire census of the layout walk — the NoC estimator's traffic basis."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import AbstractSet, Any, Dict, Iterable, Mapping, Optional, Tuple

import numpy as np

from mimarsinan.mapping.ir import IRSource
from mimarsinan.mapping.ir.source import cell_code_indices, cell_code_nodes
from mimarsinan.mapping.layout.layout_source_view import LayoutSourceView
from mimarsinan.mapping.layout.layout_source_view_ops import total_size
from mimarsinan.mapping.support.residency_rules import spec_runs

#: Per-node walk record: ({real producer node id -> distinct cells},
#: network-input cells, always-on cells incl. the bias axon).
NodeCellCensus = Tuple[Dict[int, int], int, int]


@dataclass(frozen=True)
class LayoutWireCensus:
    """Distinct wires between softcores, counted at the layout walk.

    ``pair_wires[(p, c)]`` is the number of DISTINCT neurons of softcore ``p``
    feeding softcore ``c`` — the message-generation basis (one message per
    firing source neuron per destination core). ``input_wires[c]`` counts
    network-input and host-boundary cells (they re-enter as segment input,
    never as mesh traffic); ``on_wires[c]`` counts always-on cells plus the
    bias axon (they fire every active cycle). [fix_b] ``spec_runs[c]`` is the
    builder segment of softcore ``c`` (``residency_rules.spec_runs``: the host
    ops before its node in the walk's program order), so a plane holding the
    census plans the builder's segments; None where the walk did not state it.
    ``untimed_pairs`` holds the pairs whose consumer reads the producer on a
    fused add's operand rows only: the wire crosses a pass boundary as every
    other, and it sets no delivery delay (an operand row holds no weight).
    """

    pair_wires: Mapping[Tuple[int, int], int]
    input_wires: Tuple[int, ...]
    on_wires: Tuple[int, ...]
    spec_runs: Optional[Tuple[int, ...]] = None
    untimed_pairs: AbstractSet[Tuple[int, int]] = frozenset()


def timed_wires(census: Any) -> Mapping[Tuple[int, int], int]:
    """The wires that set a delivery delay: ``pair_wires`` less ``untimed_pairs`` (a census that states none has none)."""
    untimed = getattr(census, "untimed_pairs", None)
    return {pair: n for pair, n in census.pair_wires.items() if pair not in untimed} if untimed else census.pair_wires


def source_cell_census(input_sources) -> NodeCellCensus:
    """Distinct-cell census of one consumer's inputs.

    Duplicate ``(node, index)`` cells count once (a source neuron wired to two
    axons of one consumer core still sends one message per spike); ``off``
    cells carry no traffic and count nowhere.
    """
    if input_sources is None:
        return {}, 0, 0
    return census_of_cells(source_cells(input_sources))


def source_cells(input_sources) -> Iterable[Tuple[int, int]]:
    """A consumer's cells as ``(node, index)`` pairs, in flat order: a deferred
    view's decoded from its cell codes (made by the view's own program, never
    as ``IRSource`` objects, so a read pays for the cells it reads and not for
    its producers' whole outputs); any other array's ``IRSource`` entries (an
    entry of another type is no cell)."""
    if isinstance(input_sources, LayoutSourceView):
        codes = input_sources.cell_codes().ravel()
        return zip(cell_code_nodes(codes).tolist(), cell_code_indices(codes).tolist())
    return ((src.node_id, src.index) for src in np.asarray(input_sources, dtype=object).ravel()
            if isinstance(src, IRSource))


def census_of_cells(cells: Iterable[Tuple[int, int]]) -> NodeCellCensus:
    """The census of ``(node, index)`` cells: per real producer (node >= 0)
    its distinct cells, keyed in the order of its first cell; the distinct
    network-input cells; the distinct always-on cells (``IRSource``'s own
    tests name the sentinels). A cell of any other node counts nowhere."""
    seen: set = set()
    pairs: Dict[int, int] = {}
    input_cells = 0
    on_cells = 0
    for key in cells:
        if key in seen:
            continue
        seen.add(key)
        node = key[0]
        if node >= 0:
            pairs[node] = pairs.get(node, 0) + 1
            continue
        kind = _sentinel_kind(node)
        if kind == "input":
            input_cells += 1
        elif kind == "always-on":
            on_cells += 1
    return pairs, input_cells, on_cells


@lru_cache(maxsize=None)
def _sentinel_kind(node: int) -> Optional[str]:
    sentinel = IRSource(node, 0)
    if sentinel.is_input():
        return "input"
    if sentinel.is_always_on():
        return "always-on"
    return None


def census_of_walk(mapping) -> "LayoutWireCensus":
    """The walked layout mapping's census; refuses when collection was off."""
    if not getattr(mapping, "collect_wire_census", False):
        raise ValueError(
            "wire census was not collected; construct the layout mapping with "
            "collect_wire_census=True before the walk")
    census = build_wire_census(
        mapping._node_wire_census, mapping._node_is_neural,
        mapping._node_id_to_softcore_idx, len(mapping.layout_softcores))
    at, lanes = mapping._node_id_to_softcore_idx, getattr(mapping, "lane_walk", None)
    untimed = {} if lanes is None else lanes.untimed
    return replace(census, spec_runs=spec_runs(mapping), untimed_pairs=frozenset(
        (at[producer], at[node]) for node, producers in untimed.items() for producer in producers if producer in at))


def record_emission_census(
    store: Dict[int, NodeCellCensus], node_id: int, input_sources, input_count,
) -> None:
    """Record one softcore emission's census; the axon count beyond the view
    is the bias axon, which fires every cycle like an always-on cell."""
    pairs, input_cells, on_cells = source_cell_census(input_sources)
    bias_axons = max(0, int(input_count) - total_size(input_sources))
    store[int(node_id)] = (pairs, input_cells, on_cells + bias_axons)


def build_wire_census(
    node_census: Mapping[int, NodeCellCensus],
    node_is_neural: Mapping[int, bool],
    node_to_softcore: Mapping[int, int],
    softcore_count: int,
) -> LayoutWireCensus:
    """Assemble the walk records into softcore-indexed wires.

    A non-neural producer (a host compute op) breaks the on-chip pair: its
    cells arrive at the consumer as SEGMENT INPUT, so they fold into
    ``input_wires`` rather than into a mesh pair.
    """
    pair_wires: Dict[Tuple[int, int], int] = {}
    input_wires = [0] * int(softcore_count)
    on_wires = [0] * int(softcore_count)
    for node_id, (pairs, input_cells, on_cells) in node_census.items():
        consumer = node_to_softcore.get(node_id)
        if consumer is None:
            continue
        input_total = int(input_cells)
        for producer_node, count in pairs.items():
            if node_is_neural.get(producer_node, False):
                producer = node_to_softcore[producer_node]
                key = (producer, consumer)
                pair_wires[key] = pair_wires.get(key, 0) + int(count)
            else:
                input_total += int(count)
        input_wires[consumer] = input_total
        on_wires[consumer] = int(on_cells)
    return LayoutWireCensus(
        pair_wires=pair_wires,
        input_wires=tuple(input_wires),
        on_wires=tuple(on_wires),
    )
