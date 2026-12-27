"""The single-pass plan against the IR it is built from, core by core (condition ``identity-ir``): the reference of
Theorem 1 is then the IR's network by comparison and not by the identity builder's code, which both builders share.

Each IR neural node stands on one core of its own, its kept columns in order, with the node's own fan-in summed per
source, its bias, threshold, boundary grid and readout law; the plan runs it in the stage and at the start step the
IR's core graph gives it; every host op is the IR's function of the IR's sources; the program reads the IR's outputs
and carries the IR's boundary maps. A row that reads a column its producer drops reads nothing, as the compaction rule
states."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Tuple

import numpy as np

from mimarsinan.certification.program_check.report import ConditionResult, Violation
from mimarsinan.certification.program_check.tiles import _same_value, _values_equal
from mimarsinan.certification.program_check.timing import IdentityTiming
from mimarsinan.certification.program_check.unbounded.keys import kept, source_pairs
from mimarsinan.certification.program_check.unbounded.latency import identity_timing
from mimarsinan.certification.program_check.unbounded.payload_cells import binding_of
from mimarsinan.certification.program_check.unbounded.predicate import NODE_MAPS
from mimarsinan.certification.program_check.unit_forms.lanes import laws_equal
from mimarsinan.certification.program_check.unit_forms.payloads import _cells
from mimarsinan.certification.program_check.view import (
    OFF, ON, CoreView, ProgramView, canonical, code, first_difference, restrict, same,
)
from mimarsinan.mapping.ir import ComputeOp, NeuralCore
from mimarsinan.mapping.support.value_layouts import neuron_entries, placement_value

CONDITION = "identity-ir"


class _Reference:
    """The IR's neurons in the program's source codes: a producer's kept columns renumbered in order."""

    def __init__(self, graph: Any) -> None:
        self.graph = graph
        self.nodes = {int(n.id): n for n in graph.nodes}
        self.keep: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
            nid: kept(n) for nid, n in self.nodes.items() if isinstance(n, NeuralCore)}
        self.columns: Dict[int, np.ndarray] = {}
        for nid, (_rows, cols) in self.keep.items():
            renumbered = np.full(int(self.nodes[nid].get_output_count()), -1, dtype=np.int64)
            renumbered[cols] = np.arange(len(cols))
            self.columns[nid] = renumbered

    def ir_source_codes(self, sources: Any) -> np.ndarray:
        """One program source code per IR source, ``OFF`` for an off axon and for a dropped column."""
        nodes, index = source_pairs(np.asarray(sources, dtype=object).flatten().tolist())
        out = np.full(len(nodes), OFF, dtype=np.int64)
        out[nodes == -3] = ON
        for node in np.unique(nodes[(nodes >= 0) | (nodes == -2)]).tolist():
            at = nodes == node
            table = self.columns.get(int(node))
            held = index[at] if table is None else table[index[at]]
            out[at] = np.where(held >= 0, code(int(node), np.maximum(held, 0)), OFF)
        return out


def _operand_sources(law: Any, codes: np.ndarray) -> Any:
    """``law`` with each operand row as the source it reads, so two row numberings of one core compare."""
    if law is None or not hasattr(law, "operand_row"):
        return law
    rows = np.asarray(law.operand_row, dtype=np.int64)
    named = np.where(rows >= 0, codes[np.clip(rows, 0, max(len(codes) - 1, 0))], -2)
    return dataclasses.replace(law, operand_row=named)


def _check_core(ref: _Reference, node: NeuralCore, cv: CoreView, lo: int, hi: int, fail: Any) -> None:
    rows, cols = ref.keep[int(node.id)]
    codes = ref.ir_source_codes(node.input_sources)
    width = len(ref.columns[int(node.id)])
    bias, held = (neuron_entries(node, "hardware_bias", cols, width=width),
                  placement_value(cv.core, "hardware_bias", lo, hi))
    if held is not None:
        held = np.broadcast_to(np.asarray(held, dtype=np.float64), (hi - lo,))
    if (bias is None) != (held is None):
        fail("bias", "one of the core and the IR node holds a hardware bias and the other does not")
        return
    if binding_of(node, ref.graph) is None:
        matrix = np.asarray(node.get_core_matrix(ref.graph), dtype=np.float64)[np.ix_(rows, cols)]
        want = restrict(canonical(codes[rows], matrix, bias), 0, len(cols))
        got = restrict(canonical(cv.codes, cv.weights()[:cv.used_axons, lo:hi], held), 0, hi - lo)
        if not same(got, want):
            diff = first_difference(got, want)
            fail("fan_in", "equal sums, different order" if diff is None else
                 f"column {diff[1]} source code {diff[0]}: {diff[2]!r} in the plan, {diff[3]!r} in the IR")
    elif cv.weights()[:cv.used_axons, lo:hi].any():
        fail("fan_in", "a core of an operand bank holds static weights beside the bank's cells")
    if not _values_equal(np.broadcast_to(np.asarray(placement_value(cv.core, "threshold", lo, hi), dtype=np.float64),
                                         (hi - lo,)), neuron_entries(node, "threshold", cols, width=width)):
        fail("threshold", f"threshold {cv.core.threshold!r}, the IR node's {node.threshold!r}")
    grids = [grid if grid is not None and getattr(grid, "armed", True) else None for grid in
             (getattr(cv.core, "boundary_grid", None), getattr(node, "boundary_grid", None))]
    if not _same_value(*grids):
        fail("boundary_grid", "the boundary grid is not the IR node's")
    law = getattr(node, "readout_law", None)
    mine = _operand_sources(placement_value(cv.core, "readout_law", lo, hi), cv.codes)
    theirs = _operand_sources(None if law is None else neuron_entries(node, "readout_law", cols, width=width, value=law),
                              codes)
    if not laws_equal(mine, theirs):
        fail("law", "the readout law is not the IR node's")


def _check_payload(ref: _Reference, node: NeuralCore, iota: ProgramView, placed: Any, fail: Any) -> None:
    """A bound bank's core reads the bank's cells at the IR node's rows and columns, each row's source beside it."""
    if binding_of(node, ref.graph) is None:
        return
    rows, cols = ref.keep[int(node.id)]
    codes = ref.ir_source_codes(node.input_sources)
    first = int((getattr(node, "weight_row_slice", None) or (0, 0))[0])
    reads = tuple(sorted((int(codes[r]), int(r)) for r in rows.tolist() if codes[r] != OFF))
    want = {k: (int(node.weight_bank_id or 0), first + int(c), reads) for k, c in enumerate(cols.tolist())}
    if _cells(iota, placed) != want:
        fail("payload_cells", "the core reads other operand cells than the IR node's bank slice")


def check_identity_ir(ir_graph: Any, identity: Any, iota: ProgramView, ident: IdentityTiming, *, timed: bool,
                      result: ConditionResult) -> None:
    """Every rule above over the whole IR; ``timed`` adds the start steps."""
    ref = _Reference(ir_graph)
    latency, stage = identity_timing(ir_graph)
    order = {segment: k for k, segment in enumerate(sorted(set(ident.segment.values())))}
    ranked = {segment: k for k, segment in enumerate(sorted(set(stage.values())))}

    def fail_at(where: str) -> Any:
        return lambda rule, detail: result.add(Violation(CONDITION, rule, where, detail))

    for nid, node in ref.nodes.items():
        if not isinstance(node, NeuralCore):
            continue
        result.checked += 1
        fail = fail_at(f"IR node {nid}")
        placed, cols = iota.placements.get(nid, []), ref.keep[nid][1]
        if not len(cols) and not placed:
            continue
        cores = [iota.units[p.unit].cores[p.core] for p in placed]
        if len(placed) != 1 or len(cores[0].placements) != 1 or (placed[0].col0, placed[0].cols) != (0, len(cols)):
            fail("one_core", f"held by {len(placed)} placement(s); the single-pass plan gives each IR node one core of "
                 f"its own holding its {len(cols)} kept columns")
            continue
        p = placed[0]
        _check_core(ref, node, cores[0], p.neuron_offset, p.neuron_offset + p.cols, fail)
        _check_payload(ref, node, iota, p, fail)
        if order[ident.segment[nid]] != ranked[stage[nid]]:
            fail("stage", f"runs in neural stage {order[ident.segment[nid]]}, the IR's partition puts it in "
                 f"{ranked[stage[nid]]}")
        if timed and ident.latency[nid] != latency[nid]:
            fail("start_step", f"starts at step {ident.latency[nid]}, the IR's core graph gives {latency[nid]}")
    extra = sorted(set(iota.placements) - set(ref.keep))
    if extra:
        fail_at("the plan")("one_core", f"holds nodes {extra[:6]} the IR does not")
    ops = {int(s.compute_op.id): s.compute_op for _, _, s in iota.hosts if s.compute_op is not None}
    wanted = {nid: n for nid, n in ref.nodes.items() if isinstance(n, ComputeOp)}
    for nid in sorted(set(ops) | set(wanted)):
        result.checked += 1
        fail = fail_at(f"host op {nid}")
        mine, theirs = ops.get(nid), wanted.get(nid)
        if mine is None or theirs is None:
            fail("host_op", "held by one of the plan and the IR only")
            continue
        nodes, index = source_pairs(np.asarray(mine.input_sources, dtype=object).flatten().tolist())
        got = np.where(nodes == -1, OFF, np.where(nodes == -3, ON, (nodes + 16) << 32 | np.maximum(index, 0)))
        params = set(mine.params) == set(theirs.params) and all(_same_value(mine.params[k], theirs.params[k])
                                                                for k in mine.params)
        if not (np.array_equal(got, ref.ir_source_codes(theirs.input_sources)) and params and type(mine) is type(theirs)):
            fail("host_op", "its sources, module or parameters are not the IR's")
    result.checked += 1
    nodes, index = source_pairs(np.asarray(identity.output_sources, dtype=object).flatten().tolist())
    got = np.where(nodes == -1, OFF, np.where(nodes == -3, ON, (nodes + 16) << 32 | np.maximum(index, 0)))
    if not np.array_equal(got, ref.ir_source_codes(ir_graph.output_sources)):
        fail_at("the plan")("program_outputs", "the program reads other neurons than the IR's outputs")
    tables = {name: compute(ir_graph) for name, compute in NODE_MAPS}
    shifts = {nid: getattr(op, "_negative_shift", None) for nid, op in wanted.items()}
    tables["node_output_shifts"] = {nid: np.asarray(s, dtype=np.float64) for nid, s in shifts.items() if s is not None}
    for name, theirs in tables.items():
        mine = getattr(identity, name, None) or {}
        result.checked += 1
        differ = sorted(int(k) for k in set(mine) | set(theirs) if k not in mine or k not in theirs
                        or not _values_equal(mine[k], theirs[k]))
        if differ:
            fail_at("the plan")("node_maps", f"{name} of node(s) {differ[:6]} is not the IR's")
    if not result.violation_count:
        result.note = (f"{len(ref.keep)} IR neural nodes, each on one core of the single-pass plan with its fan-in, bias, "
                       f"threshold, grid and law, and {len(wanted)} host op(s) equal")
