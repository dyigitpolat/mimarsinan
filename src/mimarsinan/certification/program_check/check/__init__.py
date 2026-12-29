"""[W15] The static per-deployment check: the condition map, its named rules, and ``check_deployment``, which reads a
built program against its identity program (built from the same IR, at the declared geometry), and that IR against
the IR at unbounded geometry where it is given (E1 F1), and reports every condition of Theorem 1 and Proposition
2.  Input-independent and read-only: it compares what the executors read (executed weights, biases, thresholds,
laws, wiring, latencies, pass structure, slice deliveries, memos, residency marks), never runs an input."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional
import numpy as np
from mimarsinan.certification.program_check import executor as E
from mimarsinan.certification.program_check import network as N
from mimarsinan.certification.program_check import reads as RD
from mimarsinan.certification.program_check import timing as TM
from mimarsinan.certification.program_check.declaration import CheckDeclaration
from mimarsinan.certification.program_check.forms import run_form_predicates, scan_forms
from mimarsinan.certification.program_check.unit_forms.host_ops import check_host_evaluation, check_payload_width
from mimarsinan.certification.program_check.unbounded.identity_ir import check_identity_ir
from mimarsinan.certification.program_check.report import (
    ESTABLISHED, VACUOUS, ConditionResult, StaticCheckReport,
)
from mimarsinan.certification.program_check.check.batch_turns import check_batch_turns
from mimarsinan.certification.program_check.check.overlap import check_overlap
from mimarsinan.certification.program_check.check.placed_pass import check_placed_passes
from mimarsinan.certification.program_check.residency import check_residency
from mimarsinan.certification.program_check.slots import check_slotted
from mimarsinan.certification.program_check.source_run import DeployedExecutor
from mimarsinan.certification.program_check.tiles import sweep, wiring
from mimarsinan.certification.program_check.timing import neuron_channels
from mimarsinan.certification.program_check.unbounded import check_ir_tiling
from mimarsinan.certification.program_check.unit_forms.conversions import check_conversions
from mimarsinan.certification.program_check.unit_forms.leaks import check_leak_lattice
from mimarsinan.certification.program_check.unit_forms.payloads import check_bindings, check_payloads
from mimarsinan.certification.program_check.unit_forms.per_event import check_per_event
from mimarsinan.certification.program_check.unit_forms.pruned_rows import check_dropped_offset_rows
from mimarsinan.certification.program_check.unit_forms.widths import check_cell_widths
from mimarsinan.certification.program_check.unbounded.latency import IdentityFacts
from mimarsinan.certification.program_check.view import K_ON, ProgramView, build_view
from mimarsinan.mapping.packing.hybrid_build_pool import build_identity_hybrid_mapping
from mimarsinan.mapping.export.law_rules import LawInputs
from mimarsinan.mapping.support.wavefront_stages import program_slots
from mimarsinan.mapping.support.bias_compensation import propagate_negative_shifts_to_hybrid
from mimarsinan.mapping.support.value_layouts import placement_value
from mimarsinan.certification.program_check.check.evidence import check_executor
from mimarsinan.certification.program_check.check.conditions import (
    T1 as T1,
    P2 as P2,
    CONDITION_MAP as CONDITION_MAP,
    RULES as RULES,
    UNMUTATED as UNMUTATED,
    _SPIKING as _SPIKING,
    REQUIRED as REQUIRED,
    _VACUOUS_WHEN_EMPTY as _VACUOUS_WHEN_EMPTY,
    _finalize as _finalize,
)


def _value_levels(iota: ProgramView) -> Callable[[Any, Any], np.ndarray]:
    """Per row, the input code magnitude the value domain reads: a producer core's law range, or the reading core's
    armed boundary grid; NaN where neither declares it; 0 on the always-on row (the bias is the law's)."""
    levels: Dict[int, float] = {}
    for unit in iota.units:
        for cv in unit.cores:
            law = getattr(cv.core, "readout_law", None)
            if law is None:
                continue
            for p in cv.placements:  # [U-PCH3] the law at the placement's columns, by the core's declared layout
                held = placement_value(cv.core, "readout_law", p.neuron_offset, p.neuron_offset + p.cols, value=law)
                levels[p.node] = float(max(np.abs(held.lo).max(initial=0), np.abs(held.hi).max(initial=0)))

    def rows(unit, cv) -> np.ndarray:
        grid = getattr(cv.core, "boundary_grid", None)
        fallback = float(grid.levels) if grid is not None and getattr(grid, "armed", False) else float("nan")
        nodes, inverse = np.unique((cv.codes >> 32) - 16, return_inverse=True)
        out = np.array([levels.get(int(n), fallback) for n in nodes], dtype=np.float64)[inverse]
        out[cv.kinds == K_ON] = 0.0
        return out

    return rows


def check_deployment(program: Any, *, ir_graph: Any, declaration: CheckDeclaration, identity: Any = None,
                     law_inputs: Optional[LawInputs] = None, compile_wall_s: Optional[float] = None,
                     compile_source: str = "built", unbounded_ir: Any = None,
                     executor: Optional[DeployedExecutor] = None) -> StaticCheckReport:
    """Every condition of the condition map on ``program`` against the identity program of ``ir_graph``, and, given
    ``unbounded_ir`` (the same network's IR at unbounded geometry), ``ir_graph`` against it per neuron (``ir-tiling``,
    which also reads what that identity program executes: ``report.identity_facts``, so a caller can run it later
    with ``check_ir_tiling``); a mapping loaded from a cache (``compile_source``) has no compile wall to price the
    check against. ``executor``: the reference executor the deployment reads, run on source names and recorded so that
    the clauses on its code hold for every input (``source_run``); without it they stay assumed and the strict result
    is not given. ``law_inputs``: what the law solver was given, for Proposition 2. [thru:w4] A program of input slots is read slot by slot (``slots.check_slotted``)."""
    if program_slots(program.stages) is not None:
        return check_slotted(program, ir_graph=ir_graph, declaration=declaration, identity=identity,
                             law_inputs=law_inputs, compile_wall_s=compile_wall_s, compile_source=compile_source,
                             unbounded_ir=unbounded_ir, executor=executor, check=check_program)
    return check_program(program, ir_graph=ir_graph, declaration=declaration, identity=identity,
                         law_inputs=law_inputs, compile_wall_s=compile_wall_s, compile_source=compile_source,
                         unbounded_ir=unbounded_ir, executor=executor)


def check_program(program: Any, *, ir_graph: Any, declaration: CheckDeclaration, identity: Any = None,
                  law_inputs: Optional[LawInputs] = None, compile_wall_s: Optional[float] = None,
                  compile_source: str = "built", unbounded_ir: Any = None, residency: bool = True,
                  executor: Optional[DeployedExecutor] = None, reference: bool = True) -> StaticCheckReport:
    """``check_deployment`` on one program as its stages stand; [thru:w4] ``residency`` False leaves H10 to the caller
    (an input slot's projection, whose resident stages run on another slot's loads), ``reference`` False the
    comparison of the identity program with the IR (another projection's)."""
    start = time.perf_counter()
    decl = declaration
    results = {s.condition: ConditionResult(s.condition, ESTABLISHED) for s in CONDITION_MAP}
    forms = scan_forms(program, ir_graph)
    t_ident = time.perf_counter()
    if identity is None:
        identity = build_identity_hybrid_mapping(ir_graph=ir_graph, retimed_level_stages=decl.windowed)
        propagate_negative_shifts_to_hybrid(ir_graph, identity)
    t_ident = time.perf_counter() - t_ident
    delta, iota = build_view(program, foreign=-6), build_view(identity, foreign=-7)
    counts: Dict[str, Any] = {"compile_source": compile_source}
    levels = _value_levels(iota) if decl.value else (lambda unit, cv: np.ones(cv.used_axons, dtype=np.float64))
    check_bindings(program, ir_graph, results["tiles"])   # first: a lost table's NaN cells fail every fan-in after it
    facts = sweep(delta, iota, results, row_levels=levels, include_bias=not decl.value)
    wiring(delta, iota, program, identity, facts.width, results["tiles"])
    RD.check_banks(delta, results["tiles"], counts)
    check_placed_passes(program, iota, identity, results, row_levels=levels, include_bias=not decl.value,
                        residency=residency)
    check_payloads(delta, iota, results["tiles"], counts)
    RD.check_memos(program, results)
    deliveries, iota_deliveries = RD.unit_deliveries(program, delta, decl), RD.unit_deliveries(identity, iota, decl)
    ident = TM.identity_timing(iota, facts, latencies=decl.timed)
    TM.check_timing(delta, facts, ident, results, deliveries, timed=decl.timed)
    TM.check_slices(program, delta, iota, ident, deliveries, iota_deliveries, decl, results["R4"], ir_graph)
    E.check_order(program, delta, facts, results["H9"], results["R6"])
    E.check_semantics(program, ir_graph, delta, iota, ident, decl, results, facts)
    E.check_transfer(delta, facts, deliveries, decl, results["H5-collapse"])
    if decl.firing_granularity == "per_event":
        check_per_event(delta, iota, decl, results["H7"])
    else:
        results["H7"].status, results["H7"].note = VACUOUS, "no core type declares per-event firing"
    E.check_accumulation(delta, facts, decl, results["H8"], results["laws"], counts)
    check_cell_widths({"deployment": delta, "identity": iota}, results["H8"], counts)
    check_conversions(delta, levels, results["H6"])
    check_leak_lattice({"deployment": delta, "identity": iota}, decl, results["H8"])
    if residency:
        check_batch_turns(program, results["H9"], results["H10"])
        check_overlap(program, results["H9"], results["H10"])
        check_residency(program, delta, decl, results["H10"])
    N.check_staircase(facts, results["H8-staircase"])
    N.check_coverage(ident, results["H2"])
    N.check_overshoot(facts, results["H3"])
    N.chase_completion(results["H4"])
    N.check_identity_network(ir_graph, results["N-identity"])
    check_dropped_offset_rows(ir_graph, results["N-identity"], counts)
    if reference:
        N.check_solved_laws(ir_graph, law_inputs, results["solved-laws"])
    N.check_seams(ir_graph, identity, results["seam-currency"])
    N.check_half_step(decl, results["half-step"])
    run_form_predicates(program, delta, iota, decl, results)
    check_host_evaluation(delta, results["host-per-sample"])
    check_payload_width(delta, results["payload-width"])
    if reference:
        check_identity_ir(ir_graph, identity, iota, ident, timed=decl.timed, result=results["identity-ir"])
    t_executor = time.perf_counter()
    check_executor({"deployment": (program, delta, deliveries), "single pass": (identity, iota, iota_deliveries)}, decl,
                   executor, results, counts, neuron_channels(ir_graph) if decl.dithered_encode else None)
    counts["executor_s"] = round(time.perf_counter() - t_executor, 6)
    facts = IdentityFacts(latency=dict(ident.latency) if decl.timed else None, stage=dict(ident.segment),
                          channels=dict(getattr(identity, "node_phase_channels", None) or {}))
    t_tiling = time.perf_counter()
    unobserved = check_ir_tiling(ir_graph, unbounded_ir, declaration=decl, result=results["ir-tiling"],
                                 identity_facts=facts)
    if unobserved:
        counts["unobserved_neurons_of_one_ir"] = unobserved
    counts["ir_tiling_s"] = round(time.perf_counter() - t_tiling, 6)
    _finalize(decl, results)
    counts.update(units=len(delta.units), host_stages=len(delta.hosts),
                  cores=sum(len(u.cores) for u in delta.units), placements=sum(len(p) for p in delta.placements.values()),
                  identity_units=len(iota.units), identity_build_ms=int(1000 * t_ident))
    report = StaticCheckReport(semantics=decl.semantics, in_scope=decl.in_scope,
                               scope_note=decl.scope_note, results=results, specs=CONDITION_MAP,
                               unknown_forms=[v for v in forms if v.condition == "forms"],
                               unread_forms=[v for v in forms if v.condition == "forms_unread"],
                               compile_wall_s=compile_wall_s if compile_source == "built" else None, counts=counts,
                               dithered_encode=decl.dithered_encode, identity_facts=facts,
                               operand_banks=bool(delta.bindings), membrane_leak=decl.leak is not None)
    report.wall_s = time.perf_counter() - start
    report.proposition2_note = N.proposition2_outside(decl)
    return report
