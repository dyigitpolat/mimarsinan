"""[W15] H7 on a declared per-event core, read off the program record and never off a label.

A per-event core folds each neuron's own synaptic events one at a time in ascending slot order
(``mapping.platform.events.event_order``), the bias event at the tail, with a fire check after each. A placement
holds its identity neuron's fold exactly when it holds the same events in the same order: per column, the rows with a
nonzero executed weight (the neuron's own events), each by its source code and weight, then the hardware bias. That is
what the supplement's Lemma 2 needs of a part of a neuron split (it reads the same inputs, its axon sources
replicated) on a core whose rank order is the slot order (H7: one fixed rank order). So an output tile of a split layer
passes by its record whatever its ``split_group_id``, and a placement that holds a share of a neuron's fan-in fails.
A fan-in fragment is also named by its role (H7: a split fan-in of a per-event neuron is rejected). Read-only."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from mimarsinan.certification.program_check.declaration import PER_EVENT, CheckDeclaration
from mimarsinan.certification.program_check.report import ConditionResult, Violation
from mimarsinan.certification.program_check.view import OFF, CoreView, Placed, ProgramView, decode
from mimarsinan.mapping.support.value_layouts import placement_value

Events = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def column_events(cv: CoreView, lo: int, hi: int) -> Events:
    """The columns ``[lo, hi)`` of a core as the per-event fold reads them: per used row its source code, the executed
    weights, which rows are each column's own events (a named source and a nonzero weight), and the hardware bias."""
    block = np.asarray(cv.weights()[:cv.used_axons, lo:hi], dtype=np.float64)
    own = (cv.codes != OFF)[:, None] & (block != 0)
    bias = placement_value(cv.core, "hardware_bias", lo, hi)
    held = np.zeros(1) if bias is None else np.asarray(bias, dtype=np.float64).reshape(-1)
    tail = np.broadcast_to(held, (hi - lo,))   # a core-wide value reads the same in every column
    return cv.codes, block, own, tail


def _source(value: int) -> str:
    node, index = decode(value)
    return "the always-on axon" if node == -3 else f"node {node}[{index}]"


def _event(codes: np.ndarray, weights: np.ndarray, k: int) -> str:
    return "none" if k >= len(codes) else f"{_source(int(codes[k]))} weight {weights[k]:g}"


def first_event_difference(mine: Events, theirs: Events, col0: int) -> Optional[str]:
    """Where two blocks of one width fold differently, or None: the first column whose event sequence (source and
    weight, in slot order) or bias differs, and the first event that differs there."""
    codes_a, wa, own_a, bias_a = mine
    codes_b, wb, own_b, bias_b = theirs
    rows_a, rows_b = np.flatnonzero(own_a.any(axis=1)), np.flatnonzero(own_b.any(axis=1))
    if (len(rows_a) == len(rows_b) and np.array_equal(codes_a[rows_a], codes_b[rows_b])
            and np.array_equal(np.where(own_a[rows_a], wa[rows_a], 0.0), np.where(own_b[rows_b], wb[rows_b], 0.0))
            and np.array_equal(bias_a, bias_b)):
        return None   # the rows any column reads, in order: every column's sequence is equal
    for j in range(wa.shape[1]):
        ca, cb = codes_a[own_a[:, j]], codes_b[own_b[:, j]]
        xa, xb = wa[own_a[:, j], j], wb[own_b[:, j], j]
        if len(ca) != len(cb) or not (np.array_equal(ca, cb) and np.array_equal(xa, xb)):
            n = min(len(ca), len(cb))
            k = next((i for i in range(n) if ca[i] != cb[i] or xa[i] != xb[i]), n)
            return (f"column {col0 + j} folds {len(ca)} event(s), the identity neuron {len(cb)}: event {k} is "
                    f"{_event(ca, xa, k)} deployed, {_event(cb, xb, k)} in the identity program")
        if bias_a[j] != bias_b[j]:
            return f"column {col0 + j} folds a tail bias of {bias_a[j]:g}, the identity neuron {bias_b[j]:g}"
    return None


def event_order_difference(cv: CoreView, p: Placed, iota: ProgramView, ident: Dict[int, Placed]) -> Optional[str]:
    """How placement ``p`` folds otherwise than its identity neuron, or None (also where the tiles condition already
    names the placement: a node the identity lacks, columns past the used extent or the node's width)."""
    ip = ident.get(p.node)
    lo, hi = p.neuron_offset, p.neuron_offset + p.cols
    if ip is None or lo < 0 or hi > cv.used_neurons or p.col0 < 0 or p.col0 + p.cols > ip.cols:
        return None
    icv = iota.units[ip.unit].cores[ip.core]
    start = ip.neuron_offset + p.col0
    return first_event_difference(column_events(cv, lo, hi), column_events(icv, start, start + p.cols), p.col0)


def check_per_event(delta: ProgramView, iota: ProgramView, decl: CheckDeclaration, h7: ConditionResult) -> None:
    """H7 on a declared per-event core: no level unit, no co-residency, no fused fan-in, no fan-in fragment, and every
    placed neuron folds its identity neuron's own events in the identity's slot order (``event_order``)."""
    if decl.firing_granularity != PER_EVENT:
        return
    ident = {node: placed[0] for node, placed in iota.placements.items() if placed}
    for unit in delta.units:
        if unit.level:
            h7.add(Violation("H7", "level_unit", f"unit {unit.index}", "a level unit re-encodes per-event counts"))
        for h, cv in enumerate(unit.cores):
            h7.checked += 1
            where = f"unit {unit.index} ({unit.stage.name}) core {h}"
            if len(cv.placements) > 1:
                h7.add(Violation("H7", "co_residency", where,
                                 f"{len(cv.placements)} soft cores share a per-event core"))
            if getattr(cv.core, "fused_component_axons", None) is not None:
                h7.add(Violation("H7", "fused_fan_in", where, "a per-event neuron's fan-in is fused across cores"))
            for p in cv.placements:
                # A fan-in fragment: a share of one wide fan-in neuron's inputs (a partial-sum part, a member of a
                # coalescing group), whose fires re-threshold a partial sum on a per-event core.
                held = (("psum_role", p.record.get("psum_role")),
                        ("coalescing_group_id", p.record.get("coalescing_group_id")))
                roles = [f"{key} {value!r}" for key, value in held if value is not None]
                if roles:
                    h7.add(Violation("H7", "fan_in_fragment", f"{where} node {p.node}", f"a fan-in fragment "
                                     f"({', '.join(roles)}) re-thresholds a partial sum"))
                difference = event_order_difference(cv, p, iota, ident)
                if difference is not None:
                    h7.add(Violation("H7", "event_order", f"{where} node {p.node}", difference))
