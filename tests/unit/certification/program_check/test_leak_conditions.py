"""The static check of a deployment that declares a membrane leak."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mimarsinan.certification.program_check import RULES, CheckDeclaration, check_deployment, declaration_from_config
from mimarsinan.certification.program_check.declaration import (
    LEAKING, STREAMED_LIF, SYNCHRONIZED_LIF, SYNCHRONIZED_TTFS, WINDOWED_LIF)
from mimarsinan.certification.randomized import executors as ex
from mimarsinan.certification.randomized import runner
from mimarsinan.certification.randomized.arms import ARMS, ON_LEAK_SHIFT, ON_LEAK_STEP
from mimarsinan.certification.randomized.cost_draws import platform_constraints
from mimarsinan.certification.randomized.leaking.declared import drawn_leak, leaking_config
from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK, MembraneLeak, MembraneLeakRefusal
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.support.schedule.pass_cut import COLLAPSE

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
