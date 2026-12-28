"""The neurons that only one of the two IRs of ``ir-tiling`` holds.

Soft Core Mapping compacts a neuron without a reader away, except in a coalescing or psum group, whose cores keep their
columns; the groups differ between the geometries, so one IR can hold such a neuron and the other not. Both IRs are read
by one rule: the neuron passes only where neither IR reads it, and the report names it (``unread``). A reader is the
network's output, a host op, a node no key names, or a neural node with the neuron on a row its compaction keeps, a row
of zero weights, of a fused operand or of an operand bank included; a row on a column the producer drops counts too."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Tuple

import numpy as np

from mimarsinan.certification.program_check.unbounded.keys import KeyedIR


def readers(k: KeyedIR, wanted: List[int]) -> Dict[int, str]:
    """Each of the neurons ``wanted`` (codes) that ``k`` reads, with its first reader."""
    codes, found = np.asarray(wanted, dtype=np.int64), {}
    outputs = np.asarray(k.graph.output_sources, dtype=object).flatten()
    reads: List[Tuple[str, Any]] = [("the network's output", outputs)]
    for nid, node in k.by_id.items():
        sources = np.asarray(k.node_sources(node), dtype=object)
        reads.append((f"node {nid} ({getattr(node, 'name', '')})", sources[k.rows[nid]] if nid in k.rows else sources))
    for reader, sources in reads:
        for code in np.intersect1d(k.source_codes(sources.tolist(), dropped=True), codes).tolist():
            found.setdefault(int(code), reader)
    return found


def compare_held(t: KeyedIR, u: KeyedIR, fail: Callable[[str, str, str], None]) -> Dict[str, Dict[str, Any]]:
    """Fail every neuron one IR holds, the other does not and either reads (``missing_neuron``: the tiled IR ``t`` lacks
    it, ``extra_neuron``: it alone holds it). Returns the others, per IR that holds them: their number and the first."""
    unread: Dict[str, Dict[str, Any]] = {}
    for rule, holder, other in (("missing_neuron", u, t), ("extra_neuron", t, u)):
        alone = sorted(set(holder.neurons) - set(other.neurons))
        if not alone:
            continue
        found = [(k.label, readers(k, alone)) for k in (holder, other)]
        read = [code for code in alone if any(code in by for _label, by in found)]
        if read:
            label, by = next((label, by[read[0]]) for label, by in found if read[0] in by)
            fail(rule, "IR", f"{len(read)} neuron(s) one IR holds and the other does not (or compacts away), first "
                 f"{t.space.text(read[0])}, read by {by} of the {label} IR")
        free = [code for code in alone if code not in set(read)]
        if free:
            unread[holder.label] = {"neurons": len(free), "first": t.space.text(free[0])}
    return unread


def unread_text(unread: Dict[str, Dict[str, Any]]) -> str:
    parts: Iterable[str] = (f"; {held['neurons']} neuron(s) without a reader stand in the {label} IR only, first "
                            f"{held['first']}" for label, held in unread.items())
    return "".join(parts)
