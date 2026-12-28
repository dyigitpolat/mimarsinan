"""Proposition 2 on a trained network's own evidence: the laws solved again from what the solver was given at Soft Core
Mapping (``solved-laws``), and every seam's trained gauge against the gauge its host op emits (``seam-currency``).
Without either the proposition is never strict."""

from __future__ import annotations

import copy
import dataclasses

import pytest
import torch

from mimarsinan.certification.program_check import network as N
from mimarsinan.certification.program_check.report import (
    ASSUMED_CONDITION, ESTABLISHED, FAILED, NOT_STATIC, ConditionResult,
)
from mimarsinan.mapping.export.law_rules import LawInputs
from mimarsinan.mapping.ir import ComputeOp
from mimarsinan.mapping.support.compute_modules import ScaleNormalizingWrapper

from unit.certification.program_check import programs as P
from unit.certification.program_check import source_run_vehicles as S
from unit.mapping.residency.executed import vehicles as V


# -- laws --------------------------------------------------------------------------------------------------------------
def _lane_program():
    """A lane program and what its solver was given, as Soft Core Mapping's hook returns it."""
    from unit.chip_simulation.value_run.integer_programs import residual_block_net
    from unit.mapping.lanes import lane_programs

    given = []
    hook = lane_programs.install_readout_laws

    def kept(*args, **kwargs):
        given.append(hook(*args, **kwargs))
        return given[-1]

    with S.patched((lane_programs, "install_readout_laws", kept)):
        program = lane_programs.build_lane_program(residual_block_net(), (3, 16, 16), num_classes=10,
                                                   platform=lane_programs.lane_platform(), hardware_bias=True)
    return program, given[-1]


def _solved(ir, inputs) -> ConditionResult:
    result = ConditionResult("solved-laws", ESTABLISHED)
    N.check_solved_laws(ir, inputs, result)
    return result


def test_the_laws_of_a_lane_program_are_solved_again_from_the_hooks_inputs():
    import pickle

    program, inputs = _lane_program()
    assert isinstance(inputs, LawInputs)
    kept = pickle.loads(pickle.dumps(inputs))      # the inputs travel in the untiled reference's cache entry
    result = _solved(program.ir, kept)
    assert not result.violation_count and result.checked == len(program.ir.get_neural_cores()), result.note


def test_a_law_of_another_range_is_named():
    program, inputs = _lane_program()
    owners = dict(inputs.arguments["owners"])
    index = min(owners)
    first = dataclasses.fields(owners[index])[0].name      # the calibrated range
    owners[index] = dataclasses.replace(owners[index], **{first: getattr(owners[index], first) * 1.5})
    result = _solved(program.ir, LawInputs(inputs.solver, {**inputs.arguments, "owners": owners}))
    assert result.violation_count and {v.rule for v in result.violations} == {"solved_law"}


def test_without_the_solvers_inputs_proposition_2_is_not_strict():
    program, ir, inputs = P.drive_value_program(law_inputs=True)
    declaration = P.decl("value_integer", accumulation={"value_census": "float64"})
    blind, given = (P.run(program, ir, declaration, law_inputs=held, executor=S.VALUE_EXECUTOR)
                    for held in (None, inputs))
    assert blind.results["solved-laws"].status == ASSUMED_CONDITION
    assert "solved laws assumed" in blind.open_reasons("proposition2")
    assert "solved laws assumed" not in given.open_reasons("proposition2")
    assert "solved-laws assumed" not in blind.open_reasons("theorem1")      # it speaks of the network alone


# -- seams -------------------------------------------------------------------------------------------------------------
def _seam_vehicle(gauge: float, *, wrapped: bool = False):
    """An IR whose cores read host ops at ``gauge``, the gauge the ops emit at: in the program's fold table, or
    (``wrapped``) on a module that owns its scale domain while the table holds another number."""
    ir = P.integer_ir(V.split_level_repr())
    hosts = [n for n in ir.nodes if isinstance(n, ComputeOp)]
    ids = {int(n.id) for n in hosts}
    readers = [n for n in ir.get_neural_cores() if any(int(s.node_id) in ids for s in n.input_sources.flatten())]
    for reader in readers:
        reader.input_activation_scale = torch.tensor(gauge)
    if wrapped:
        for op in hosts:
            reads_host = any(int(s.node_id) in ids for s in op.input_sources.flatten())
            op.params["module"] = ScaleNormalizingWrapper(op.params["module"], [torch.tensor(gauge if reads_host else 1.0)],
                                                          torch.tensor(gauge))
    identity = copy.deepcopy(P.identity_of(ir))
    table = {d: 1.9 if wrapped else gauge for d in ids}
    identity.node_activation_scales = {**{n.id: 1.0 for n in ir.get_neural_cores()}, **table}
    read = {int(s.node_id) for n in readers for s in n.input_sources.flatten()}
    return ir, identity, [op for op in hosts if int(op.id) in read]


def _seams(ir, identity) -> ConditionResult:
    result = ConditionResult("seam-currency", ESTABLISHED)
    N.check_seams(ir, identity, result)
    assert result.checked
    return result


@pytest.mark.parametrize("wrapped", [False, True])
def test_a_seam_at_the_gauge_its_host_op_emits_is_coherent(wrapped):
    ir, identity, _hosts = _seam_vehicle(2.5, wrapped=wrapped)
    result = _seams(ir, identity)
    assert result.status == ESTABLISHED and "coherent on the program's own numbers" in result.note, result.note


@pytest.mark.parametrize("wrapped", [False, True])
def test_a_seam_between_two_gauges_stays_open(wrapped):
    ir, identity, hosts = _seam_vehicle(2.5, wrapped=wrapped)
    if wrapped:
        hosts[0].params["module"].output_scale.fill_(2.0)
    else:
        identity.node_activation_scales[hosts[0].id] = 2.0
    assert _seams(ir, identity).status == NOT_STATIC


def test_a_host_op_that_decodes_a_source_at_another_gauge_stays_open():
    ir, identity, hosts = _seam_vehicle(2.5, wrapped=True)
    hosts[0].params["module"].input_scale_0.fill_(3.0)
    result = _seams(ir, identity)
    assert result.status == NOT_STATIC and "host op" in result.note, result.note


def test_a_law_solved_otherwise_fails_proposition_2_and_not_theorem_1():
    program, ir, inputs = P.drive_value_program(law_inputs=True)
    ranges = {k: v * 2 for k, v in inputs.arguments["perceptron_ranges"].items()}
    report = P.run(program, ir, P.decl("value_integer", accumulation={"value_census": "float64"}),
                   law_inputs=LawInputs(inputs.solver, {**inputs.arguments, "perceptron_ranges": ranges}))
    assert report.results["solved-laws"].status == FAILED
    assert report.proposition2.startswith("failed") and report.established("theorem1")
