"""The neurons that only one of the two IRs of ``ir-tiling`` holds.

Soft Core Mapping compacts a neuron away that reaches nothing, except in a coalescing group, whose cores keep their
columns; the groups differ between the geometries, so one IR can hold a chain of such neurons that the other lacks. A
neuron may stand in one IR only exactly where no path of reads leads from it to an observed value, in neither IR, and
the report names every such neuron (``unobserved``). Observed are the network's outputs, every input of a host op (its
own reader or not), an operand payload and every source of a node no key names; from there the reads are followed
upstream, neuron by neuron (``observers``). Every other neuron is then held by both IRs with one fan-in (``fan_in``),
so the observed values are the same functions of the network's input.

A kept neuron reads the kept rows of its node where its weight is not zero, a row on a column the producer drops
included. Where the weights do not show the reader, every neuron of the node counts as one: a row without any weight, a
fused operand's row, and each row of an operand bank or of a lane core."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List

import numpy as np

from mimarsinan.certification.program_check.unbounded.keys import KeyedIR, KeySpace, source_pairs
from mimarsinan.certification.program_check.unbounded.payload_cells import binding_of
from mimarsinan.certification.program_check.unbounded.unit_keys import LANE
from mimarsinan.certification.program_check.view import Canonical

THE_OUTPUT, A_PAYLOAD = "the network's output", "an operand payload"


def rows_read(k: KeyedIR, nid: int, columns: np.ndarray) -> np.ndarray:
    """The kept rows of node ``nid`` that its neurons at ``columns`` read."""
    node, rows = k.by_id[nid], k.rows[nid]
    if binding_of(node, k.graph) is not None or k.unit_keyed.get(nid) == LANE:
        return rows
    weighted = np.asarray(node.get_core_matrix(k.graph))[rows] != 0
    operands = np.asarray(getattr(getattr(node, "readout_law", None), "operand_row", ()), dtype=np.int64)
    return rows[weighted[:, columns].any(axis=1) | ~weighted.any(axis=1) | np.isin(rows, operands)]


class _Reads:
    """The neurons of ``k`` found observed so far: per neural node and column the first reader (0: none yet), and the
    columns whose own reads are still to be followed."""

    def __init__(self, k: KeyedIR) -> None:
        self.k = k
        self.readers: List[str] = [""]
        self.reader = {nid: np.zeros(len(k.named[nid]), dtype=np.int64) for nid in k.rows}
        self.fresh: Dict[int, List[np.ndarray]] = {}

    def add(self, reader: str, nodes: np.ndarray, index: np.ndarray) -> None:
        self.readers.append(reader)
        for producer in np.unique(nodes[nodes >= 0]).tolist():
            held = self.reader.get(producer)
            if held is None:   # a host op or a node no key names: its own sources are observed
                continue
            at = np.unique(index[nodes == producer])
            at = at[at < len(held)]
            new = at[held[at] == 0]
            held[new] = len(self.readers) - 1
            new = new[np.isin(new, self.k.cols[producer])]   # a dropped column's weights are never read
            if len(new):
                self.fresh.setdefault(producer, []).append(new)


def observers(k: KeyedIR, wanted: Iterable[int]) -> Dict[int, str]:
    """Each of the neurons ``wanted`` (codes) from which a path of reads of ``k`` leads to an observed value, with its
    first reader on such a path."""
    reads, title = _Reads(k), (lambda nid: f"node {nid} ({getattr(k.by_id[nid], 'name', '')})")
    reads.add(THE_OUTPUT, *source_pairs(np.asarray(k.graph.output_sources, dtype=object).flatten().tolist()))
    for binding in (getattr(k.graph, "dynamic_bank_bindings", None) or {}).values():
        payload = int(binding.source_node_id)
        width = len(reads.reader.get(payload, ()))
        reads.add(A_PAYLOAD, np.full(width, payload, dtype=np.int64), np.arange(width))
    for nid, node in k.by_id.items():
        if nid not in k.rows:
            reads.add(title(nid), *source_pairs(k.node_sources(node)))
    upstream = [nid for nid in reversed(list(k.by_id)) if nid in k.rows]
    while reads.fresh:
        for nid in upstream:
            columns = reads.fresh.pop(nid, None)
            if columns is None:
                continue
            nodes, index = source_pairs(k.node_sources(k.by_id[nid]))
            rows = rows_read(k, nid, np.concatenate(columns))
            reads.add(title(nid), nodes[rows], index[rows])
    codes, found = np.asarray(sorted(wanted), dtype=np.int64), {}
    for nid, held in reads.reader.items():
        for column in np.flatnonzero((held > 0) & np.isin(k.named[nid], codes)).tolist():
            found.setdefault(int(k.named[nid][column]), reads.readers[int(held[column])])
    return found


def compare_held(t: KeyedIR, u: KeyedIR, fail: Callable[[str, str, str], None]) -> Dict[str, List[int]]:
    """Fail every neuron one IR holds, the other does not and either observes (``missing_neuron``: the tiled IR ``t``
    lacks it, ``extra_neuron``: it alone holds it). Returns the others (codes) per IR that holds them, by its label."""
    alone = {rule: sorted(set(holder.neurons) - set(other.neurons))
             for rule, holder, other in (("missing_neuron", u, t), ("extra_neuron", t, u))}
    wanted = [code for codes in alone.values() for code in codes]
    found = [(k.label, observers(k, wanted)) for k in (t, u)] if wanted else []
    unobserved: Dict[str, List[int]] = {}
    for rule, holder in (("missing_neuron", u), ("extra_neuron", t)):
        live = [code for code in alone[rule] if any(code in by for _label, by in found)]
        if live:
            label, by = next((label, by[live[0]]) for label, by in found if live[0] in by)
            fail(rule, "IR", f"{len(live)} neuron(s) one IR holds and the other does not (or compacts away), first "
                 f"{t.space.text(live[0])}, read by {by} of the {label} IR on a path to an observed value")
        free = sorted(set(alone[rule]) - set(live))
        if free:
            unobserved[holder.label] = free
    return unobserved


def fan_in(block: Canonical, columns: np.ndarray, without: List[int]) -> Canonical:
    """The fan-in of the neurons at ``columns`` of a node's block, less its rows on the neurons ``without``, which stand
    in one IR only: a neuron that reaches an observed value reads none of them, so its fan-in stays whole."""
    weights = block.weights[:, columns]
    read = np.any(weights != 0, axis=1) & ~np.isin(block.codes, np.asarray(without, dtype=np.int64))
    return Canonical(block.codes[read], weights[read])


def named(space: KeySpace, unobserved: Dict[str, List[int]]) -> Dict[str, Dict[str, Any]]:
    """What the report states of them, per IR: their number, the first and all of them by name."""
    return {label: {"neurons": len(codes), "first": space.text(codes[0]), "held": space.texts(codes)}
            for label, codes in unobserved.items()}


def unobserved_text(held_by: Dict[str, Dict[str, Any]]) -> str:
    return "".join(f"; {held['neurons']} neuron(s) without a path to an observed value stand in the {label} IR only, "
                   f"first {held['first']}" for label, held in held_by.items())
