"""The single-pass plan against the IR, core by core (condition ``identity-ir``): the two builders share code, so a
defect of it stands in the deployment and in the single-pass plan alike, and no comparison of the two sees it. Each
fault below is written into the IR both are built from, and the plan is compared with the IR as it was."""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest
import torch.nn as nn

from mimarsinan.certification.program_check.report import ESTABLISHED, FAILED
from mimarsinan.certification.randomized.instance import STREAMED_LIF
from mimarsinan.mapping.ir import ComputeOp
from mimarsinan.mapping.latency.chip import PINNED_LATENCIES

from unit.certification.program_check import programs as P
from unit.certification.program_check import source_run_vehicles as S
from unit.certification.program_check import unit_vehicles as U
from unit.mapping.residency.executed import vehicles as V


def _cores(ir) -> list:
    return ir.get_neural_cores()


def _built_from(fault):
    """The report of a deployment and a single-pass plan both built from an IR with ``fault`` in it."""
    ir = P.integer_ir(V.random_rep(0))
    bad = copy.deepcopy(ir)
    fault(bad)
    return P.run(V.build(bad, 3, None), ir, P.decl("streamed_lif"), identity=P.identity_of(bad))


def _named(report, rule: str) -> None:
    result = report.results["identity-ir"]
    assert result.status == FAILED and rule in {v.rule for v in result.violations}, [v.text() for v in result.violations]
    assert report.theorem1.startswith("failed") and "identity-ir" in report.theorem1, report.theorem1


def _weight(ir) -> None:
    node = next(n for n in _cores(ir) if n.core_matrix is not None)
    node.core_matrix = np.array(node.core_matrix, dtype=np.float64)
    row, column = (int(v) for v in np.argwhere(node.core_matrix)[0])
    node.core_matrix[row, column] = 0.0


def _wire(ir) -> None:
    node = _cores(ir)[-1]
    sources = node.input_sources.copy()
    first, last = np.flatnonzero([s.node_id >= 0 for s in sources.flatten()])[[0, -1]]
    flat = sources.reshape(-1)
    flat[first], flat[last] = flat[last], flat[first]
    node.input_sources = sources


def _threshold(ir) -> None:
    _cores(ir)[0].threshold = float(_cores(ir)[0].threshold) + 1.0


def _bias(ir) -> None:
    for node in _cores(ir):
        node.hardware_bias = np.ones(node.get_output_count())


def _module(ir) -> None:
    next(n for n in ir.nodes if isinstance(n, ComputeOp)).params["module"] = nn.ReLU6()


def _outputs(ir) -> None:
    ir.output_sources = ir.output_sources[::-1].copy()


@pytest.mark.parametrize("fault, rule", [(_weight, "fan_in"), (_wire, "fan_in"), (_threshold, "threshold"),
                                         (_bias, "bias"), (_module, "host_op"), (_outputs, "program_outputs")])
def test_a_defect_of_the_shared_builder_code_is_seen_against_the_ir_alone(fault, rule):
    report = _built_from(fault)
    assert all(result.status != FAILED for name, result in report.results.items() if name not in (
        "identity-ir", "N-identity", "seam-currency")), report.failures_by_condition()
    _named(report, rule)


def test_the_plan_of_every_vehicle_equals_its_ir():
    for build in (P.streamed_multipass, P.coalesced, P.residency_planned, P.resident_chain, P.value_program):
        program, ir = build()
        report = P.run(program, ir, P.decl("value_integer" if build is P.value_program else "streamed_lif"))
        result = report.results["identity-ir"]
        assert result.status == ESTABLISHED and result.checked, (build.__name__, [v.text() for v in result.violations])
    for form in (U.operand, U.lanes, U.pruned, U.neuron_split, U.multiplexed):
        program, ir, declaration = form()
        result = P.run(program, ir, declaration).results["identity-ir"]
        assert result.status == ESTABLISHED, (form.__name__, [v.text() for v in result.violations])


def _identity_fault(fault, build=P.streamed_multipass, semantics: str = "streamed_lif"):
    program, ir = build()
    identity = copy.deepcopy(P.identity_of(ir))
    fault(identity)
    return P.run(program, ir, P.decl(semantics), identity=identity)


def test_a_node_the_plan_holds_twice():
    def twice(identity):
        rows = P.neural(identity)[0].hard_core_mapping.soft_core_placements_per_hard_core
        rows[1] = [dict(rows[0][0])]

    _named(_identity_fault(twice), "one_core")


def test_stages_in_another_order():
    def exchanged(identity):
        at = [i for i, s in enumerate(identity.stages) if s.kind == "neural"]
        identity.stages[at[0]], identity.stages[at[1]] = identity.stages[at[1]], identity.stages[at[0]]

    held = S.deployments(STREAMED_LIF)[0]
    identity = copy.deepcopy(held.identity)
    exchanged(identity)
    _named(P.run(held.program, held.ir, held.declaration, identity=identity), "stage")


def test_a_core_started_a_step_late():
    def late(identity):
        for stage in P.neural(identity):
            setattr(stage.hard_core_mapping, PINNED_LATENCIES, [1] * len(stage.hard_core_mapping.cores))

    _named(_identity_fault(late), "start_step")


def test_a_boundary_map_of_another_ir():
    def scaled(identity):
        identity.node_activation_scales = {k: 2.0 for k in identity.node_activation_scales}

    _named(_identity_fault(scaled), "node_maps")


def _value_core(identity, attribute: str):
    return next(c for s in P.neural(identity) for c in s.hard_core_mapping.cores
                if getattr(c, attribute, None) is not None)


def test_a_boundary_grid_of_another_ir():
    def coarser(identity):
        core = _value_core(identity, "boundary_grid")
        core.boundary_grid = type(core.boundary_grid)(scale=core.boundary_grid.scale * 2, bits=core.boundary_grid.bits)

    _named(_identity_fault(coarser, P.value_program, "value_integer"), "boundary_grid")


def test_a_law_of_another_ir():
    def biased(identity):
        core = _value_core(identity, "readout_law")
        core.readout_law = dataclasses.replace(core.readout_law, bias=np.asarray(core.readout_law.bias) + 1)

    _named(_identity_fault(biased, P.value_program, "value_integer"), "law")


def test_operand_cells_of_another_bank_slice():
    program, ir, declaration = U.operand()
    identity = copy.deepcopy(P.identity_of(ir))
    for stage in P.neural(identity):
        for records in stage.hard_core_mapping.soft_core_placements_per_hard_core:
            for record in records:
                if record.get("weight_bank_id") in ir.dynamic_bank_bindings:
                    low, high = record["bank_axon_range"]
                    record["bank_axon_range"] = (low + 1, high + 1)
    report = P.run(program, ir, declaration, identity=identity)
    _named(report, "payload_cells")
