"""The static check of a deployment that declares a membrane leak."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from mimarsinan.certification.program_check import RULES, CheckDeclaration, check_deployment, declaration_from_config
from mimarsinan.certification.program_check.declaration import (
    LEAKING, STREAMED_LIF, SYNCHRONIZED_LIF, SYNCHRONIZED_TTFS, WINDOWED_LIF)
from mimarsinan.certification.randomized import executors as ex
from mimarsinan.certification.randomized import runner
from mimarsinan.certification.program_check.report import ESTABLISHED, VERIFIED
from mimarsinan.certification.randomized.arms import ARMS, ON_LEAK_SHIFT, ON_LEAK_STEP
from mimarsinan.certification.randomized.cost_draws import platform_constraints
from mimarsinan.certification.randomized.leaking.declared import drawn_leak, leaking_config
from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK, STEP_LEAK, MembraneLeak, MembraneLeakRefusal
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.support.host_kernel_evaluation import PER_SAMPLE, declare_host_kernel_evaluation
from mimarsinan.mapping.support.schedule.pass_cut import COLLAPSE

from unit.certification.program_check import programs as P
from unit.certification.program_check import source_run_vehicles as S

LEAK = MembraneLeak(SHIFT_LEAK, 2)


def _built(arm_id: str, seed: int):
    """``(program, IR, IR at unbounded geometry, declaration)`` of one instance, or None where it is refused."""
    arm = ARMS[arm_id]
    instance = runner.instance_for(seed, arm)
    leak = drawn_leak(arm.leak, runner.stratum_seed(seed, arm))
    constraints = platform_constraints(runner.targeted_declaration(seed, arm), hardware_bias=instance.hardware_bias)
    try:
        ir, program = runner.deployment(instance, constraints, seed, arm, leak=leak)
    except ToolchainRefusal:
        return None
    config = {**leaking_config(ex.RUNS[instance.semantics].config, leak), "simulation_steps": instance.timesteps}
    return program, ir, runner.reference(instance, arm, leak).ir, declaration_from_config(
        config, cores=constraints["cores"])


@pytest.mark.parametrize("arm_id", [ON_LEAK_SHIFT, ON_LEAK_STEP])
def test_leaking_deployments_establish_theorem_1_and_claim_no_staircase(arm_id):
    seen, seed = [], 0
    while len(seen) < 8:
        built = _built(arm_id, seed)
        seed += 1
        if built is None:
            continue
        program, ir, unbounded, declaration = built
        report = check_deployment(program, ir_graph=ir, declaration=declaration, unbounded_ir=unbounded)
        assert report.established("theorem1"), report.theorem1
        assert "membrane leak" in [a.name for a in report.assumed("theorem1")]
        assert report.proposition2.startswith("not claimed: a membrane leak")
        seen.append(declaration.semantics)
    assert set(seen) == set(LEAKING)


def test_a_threshold_or_a_start_off_the_lattice_fails_h8():
    assert "leak_lattice" in RULES["H8"]
    program, ir, _unbounded, declaration = next(
        b for b in (_built(ON_LEAK_SHIFT, s) for s in range(40)) if b and b[3].semantics == STREAMED_LIF)
    core = next(s for s in program.stages if s.kind == "neural").hard_core_mapping.cores[0]
    held, core.threshold = core.threshold, core.threshold + 0.25
    rules = {v.rule for v in check_deployment(program, ir_graph=ir, declaration=declaration).results["H8"].violations}
    core.threshold = held
    assert rules == {"leak_lattice"}
    started = check_deployment(program, ir_graph=ir, declaration=replace(declaration, membrane_init=1 / 37))
    assert {v.rule for v in started.results["H8"].violations} == {"leak_lattice"}
    without = replace(declaration, leak=None, membrane_init=1 / 37)
    assert not check_deployment(program, ir_graph=ir, declaration=without).results["H8"].violations


@pytest.mark.parametrize("semantics", [SYNCHRONIZED_LIF, SYNCHRONIZED_TTFS])
def test_a_declaration_outside_the_covered_semantics_is_refused(semantics):
    with pytest.raises(MembraneLeakRefusal, match=semantics):
        CheckDeclaration(semantics=semantics, window=4, pass_transfer=COLLAPSE, leak=LEAK)
    assert CheckDeclaration(semantics=WINDOWED_LIF, window=4, pass_transfer=COLLAPSE, leak=LEAK).leak == LEAK


def _strict(d, arm_id: str, **executor):
    """The whole check of ``d`` with its executor on source names, every host op evaluated one sample at a time."""
    held = copy.deepcopy(d)
    unbounded = runner.reference(d.instance, ARMS[arm_id], d.declaration.leak).ir
    declare_host_kernel_evaluation(unbounded, PER_SAMPLE)
    for ops in (held.ir, held.program, held.identity):
        for op in ops.get_compute_ops():
            op.params["host_kernel_evaluation"] = PER_SAMPLE
    return P.run(held.program, held.ir, held.declaration, identity=held.identity, unbounded_ir=unbounded,
                 executor=S.executor(held, **executor))


@pytest.mark.parametrize("semantics", LEAKING)
@pytest.mark.parametrize("arm_id", [ON_LEAK_SHIFT, ON_LEAK_STEP])
def test_a_leaking_deployment_is_verified_for_every_input(arm_id, semantics):
    for d in S.leaking(arm_id, semantics):
        report = _strict(d, arm_id)
        assert report.membrane_leak and report.verified_for_every_input("theorem1"), report.open_reasons("theorem1")
        assert report.theorem1.startswith(VERIFIED) and report.results["kernels"].status == ESTABLISHED
        assert "membrane leak" not in [a.name for a in report.assumed("theorem1")]
        assert not report.verified_for_every_input("proposition2")


@pytest.mark.parametrize("semantics", LEAKING)
@pytest.mark.parametrize("ran", [None, MembraneLeak(SHIFT_LEAK, 9), MembraneLeak(STEP_LEAK, 9)])
def test_an_executor_that_runs_another_leak_than_the_declared_is_caught(semantics, ran):
    report = _strict(S.leaking(ON_LEAK_SHIFT, semantics)[0], ON_LEAK_SHIFT, leak=ran)
    found = [v for v in report.results["source-names"].violations if v.rule == "kernel_settings"]
    assert found and "leak" in found[0].detail and report.theorem1.startswith("failed")


#: Each fault of the leak arms, and the condition that catches it for every input.
CAUGHT = (("leak-order", "kernels", "neuron_update"), ("leak-state", "kernels", "neuron_update"),
          ("leak-split", "source-names", "kernel_settings"))


@pytest.mark.parametrize("semantics", LEAKING)
@pytest.mark.parametrize("arm_id, condition, rule", CAUGHT)
def test_the_executor_conditions_catch_every_fault_of_the_leak_arms(arm_id, condition, rule, semantics):
    """The leak before the comparison, a membrane kept from the window before, a leak per member core."""
    clean, *_ = S.leaking(arm_id, semantics)
    assert all(r.status == ESTABLISHED for r in S.executor_results(clean).values())
    with ARMS[arm_id].switch():
        result = S.executor_results(clean)[condition]
    assert rule in {v.rule for v in result.violations}, result.note
