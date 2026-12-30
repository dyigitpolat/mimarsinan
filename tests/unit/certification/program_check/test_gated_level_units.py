"""Integrate then emit with the per-hop timing the recipe arms: a pass runs as one level unit per layer, each reading its
wires' whole counts, so the program computes the single-pass plan's outputs and the check accepts it. Faults planted in
such a program, in the pass's own placed cores or in its executor are rejected, and a level unit stays refused where
layers hand on spikes, levels or integers."""

from __future__ import annotations

import copy
import dataclasses
import functools
from typing import Any, List, NamedTuple, Tuple

import numpy as np
import pytest

import mimarsinan.models.spiking.hybrid.executors.gated_window as gated_window
from mimarsinan.certification.program_check import check_deployment, declaration_from_config
from mimarsinan.certification.randomized import executors as ex
from mimarsinan.certification.randomized import runner as R
from mimarsinan.certification.randomized.arms import ARMS
from mimarsinan.certification.randomized.cost_draws import platform_constraints
from mimarsinan.certification.randomized.instance import SYNCHRONIZED_LIF
from mimarsinan.chip_simulation.spiking_point import resolve_spiking_point
from mimarsinan.chip_simulation.spiking_semantics import lif_per_hop_retiming_enabled
from mimarsinan.chip_simulation.activation_semantics import fold_spiking_axes
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.config_schema.recipe_fold import fold_conversion_recipe
from mimarsinan.mapping.packing.pass_timing import REPLAY_DELAYS
from mimarsinan.mapping.support.host_kernel_evaluation import PER_SAMPLE, declare_host_kernel_evaluation

from unit.certification.program_check import programs as P
from unit.certification.program_check import source_run_vehicles as S

ARM = dataclasses.replace(ARMS["on"], semantics=(SYNCHRONIZED_LIF,), motifs=("skip", "uneven_branches"), stream="")


class Levelled(NamedTuple):
    deployment: S.Deployment
    reference: Any


def _armed() -> ex.SemanticsRun:
    run = ex.RUNS[SYNCHRONIZED_LIF]
    return dataclasses.replace(run, config={**run.config, "lif_per_hop_retiming": True})


def _built(seed: int) -> Any:
    instance = R.instance_for(seed, ARM)
    constraints = platform_constraints(R.targeted_declaration(seed, ARM), hardware_bias=instance.hardware_bias)
    reference = R.reference(instance, ARM)   # the single-pass plan of the untiled IR, no level unit in it
    plain = ex.RUNS[SYNCHRONIZED_LIF]
    ex.RUNS[SYNCHRONIZED_LIF] = _armed()
    try:
        ir, program = R.deployment(instance, constraints, seed, ARM)
    except (ToolchainRefusal, ValueError, RuntimeError):
        return None
    finally:
        ex.RUNS[SYNCHRONIZED_LIF] = plain
    if max(len(s.retimed_level_stages or ()) for s in P.neural(program)) < 2:
        return None
    for held in (ir, reference.ir):
        declare_host_kernel_evaluation(held, PER_SAMPLE)
    for op in program.get_compute_ops():
        op.params["host_kernel_evaluation"] = PER_SAMPLE
    declaration = declaration_from_config({**_armed().config, "simulation_steps": instance.timesteps,
                                           "cycle_accurate_lif_forward": True}, cores=constraints["cores"])
    return Levelled(S.Deployment(instance, ir, program, None, declaration), reference)


@functools.lru_cache(maxsize=None)
def levelled(count: int = 6) -> Tuple[Levelled, ...]:
    """The first ``count`` random deployments whose passes run several level units."""
    held = [d for d in map(_built, range(12 * count)) if d is not None][:count]
    assert len(held) == count
    return tuple(held)


def _check(held: Levelled, program: Any = None, **declared: Any):
    d = held.deployment if program is None else held.deployment._replace(program=program)
    return check_deployment(d.program, ir_graph=d.ir, declaration=dataclasses.replace(d.declaration, **declared),
                            unbounded_ir=held.reference.ir, executor=S.executor(d))


def _differs(held: Levelled, program: Any = None) -> bool:
    """Whether a neuron's count differs from the reference on the instance's inputs, or the run stops."""
    d = held.deployment
    try:
        nodes = R._run(program or d.program, d.instance, ARM)
    except (ToolchainRefusal, KeyError, RuntimeError, ValueError):
        return True
    return R.compare(held.reference.ir, held.reference.nodes, d.ir, nodes)[1] > 0


def _levels(program: Any) -> List[Any]:
    return [level for stage in P.neural(program) for level in stage.retimed_level_stages or ()]


def _rules(report, condition: str) -> set:
    assert report.theorem1.startswith("failed"), report.theorem1
    return {v.rule for v in report.results[condition].violations}


def test_the_recipe_arms_per_hop_timing_for_a_synchronized_run_that_integrates_then_emits():
    cfg = {"spiking_family": "lif", "spiking_variant": "synchronized", "weight_bits": 8, "simulation_steps": 4,
           "lif_window_firing": "integrate_then_emit"}
    fold_spiking_axes(cfg)
    fold_conversion_recipe(cfg, resolve_spiking_point(cfg), explicit_keys=set(cfg))
    declaration = declaration_from_config(cfg)
    assert lif_per_hop_retiming_enabled(cfg) and declaration.semantics == "synchronized_lif"
    assert declaration.passes_counts and not declaration.windowed


def test_a_program_of_level_units_is_verified_for_every_input_and_computes_the_single_pass_plan():
    for held in levelled():
        assert not _differs(held)
        report = _check(held)
        assert report.verified_for_every_input("theorem1"), (report.theorem1, report.open_reasons("theorem1"))
        assert report.results["source-names"].checked and report.results["H0"].checked


def test_level_units_under_a_dithered_encode():
    point = resolve_spiking_point({**_armed().config, "spike_phase_dither": True})
    for held in levelled()[:3]:
        d = held.deployment
        declaration = dataclasses.replace(d.declaration, dithered_encode=True)
        report = check_deployment(d.program, ir_graph=d.ir, declaration=declaration, unbounded_ir=held.reference.ir,
                                  executor=S.executor(d, phase_dither=True, spiking_point=point))
        assert report.verified_for_every_input("theorem1"), (report.theorem1, report.open_reasons("theorem1"))


@pytest.mark.parametrize("semantics,transfer", [("streamed_lif", "verbatim"), ("cascaded_ttfs", "collapse"),
                                                ("synchronized_ttfs", "collapse")])
def test_a_level_unit_where_layers_do_not_hand_on_counts(semantics, transfer):
    assert "level_unit" in _rules(_check(levelled()[0], semantics=semantics, pass_transfer=transfer), "H0")


# -- a wrong start step --------------------------------------------------------------------------------------------------
#: Per fault: the executor's gate with another start step, planted for the duration of a block, and the program whose
#: neurons it changes. Every core of a level unit reads stage inputs alone and starts at step 0, so a unit moved by one
#: step still ends inside its 2 T + 1 cycles, and by two it does not.
STARTS = {
    "every window opens two steps late": ("deployment", lambda: S.patched((
        gated_window, "window_start", lambda level, T: 2 + int(level) * (int(T) + 1)))),
    "the emission starts a step early": ("deployment", lambda: S.gated(
        "if cycle >= start + T:", "if cycle >= start + T - 1:")),
    "a consumer opens its window a step early": ("single pass", lambda: S.patched((
        gated_window, "window_start", lambda level, T: max(int(level) * (int(T) + 1) - 1, 0)))),
}


@pytest.mark.parametrize("name", sorted(STARTS))
def test_an_executor_with_a_wrong_start_step(name):
    where, fault = STARTS[name]
    changed = 0
    for held in levelled():
        with fault():
            changed += _differs(held)
            report = _check(held)
        assert _rules(report, "source-names")
        assert any(v.where.startswith(where) for v in report.results["source-names"].violations)
    assert changed or where == "single pass"


def test_a_level_unit_that_starts_before_the_level_it_reads():
    seen = 0
    for held in levelled():
        program = copy.deepcopy(held.deployment.program)
        for stage in P.neural(program):
            levels, produced = stage.retimed_level_stages or [], set()
            for k, level in enumerate(levels):
                if any(int(s.node_id) in produced for s in level.input_map):
                    levels[k - 1], levels[k] = level, levels[k - 1]
                    break
                produced = {int(s.node_id) for s in level.output_map}
            else:
                continue
            assert _differs(held, program) and "reads_unproduced" in _rules(_check(held, program), "H9")
            seen += 1
            break
    assert seen >= 3


def test_a_stored_start_step_is_read_by_no_unit_that_integrates_then_emits():
    """A core opens its window at the step its unit's wiring gives, so a stored latency or a replay delay moves nothing."""
    held = levelled()[0]
    program = copy.deepcopy(held.deployment.program)
    for level in _levels(program):
        setattr(level, REPLAY_DELAYS, {0: -1})
        for core in level.hard_core_mapping.cores:
            core.latency = int(core.latency or 0) + 2
    assert not _differs(held, program) and not _check(held, program).violated("theorem1")


# -- other faults in a program of level units ----------------------------------------------------------------------------
def _each_level(fault):
    """``fault(level)`` planted in one level unit per deployment, where it applies: ``(deployment, faulty program)``."""
    for held in levelled():
        program = copy.deepcopy(held.deployment.program)
        if any(fault(program, level) for level in reversed(_levels(program))):
            yield held, program


def _lost_level(program, level) -> bool:
    stage = next(s for s in P.neural(program) if any(lv is level for lv in s.retimed_level_stages or ()))
    stage.retimed_level_stages = [lv for lv in stage.retimed_level_stages if lv is not level]
    return True


def _other_threshold(_program, level) -> bool:
    core = level.hard_core_mapping.cores[0]
    core.threshold = float(np.max(core.threshold)) + 1.0
    return True


def _exchanged_sources(_program, level) -> bool:
    for core in level.hard_core_mapping.cores:
        grid, sources = np.asarray(core.get_core_matrix()), core.axon_sources
        live = [a for a in range(int(core.axons_per_core - core.available_axons))
                if not sources[a].is_off_ and not sources[a].is_always_on_ and np.any(grid[a])]
        for a, b in zip(live, live[1:]):
            if np.any(grid[a] != grid[b]) and (sources[a].core_, sources[a].neuron_) != (
                    sources[b].core_, sources[b].neuron_):
                sources[a], sources[b] = sources[b], sources[a]
                core._axon_source_spans = None
                return True
    return False


def _cleared_flag(_program, level) -> bool:
    level.is_retimed_level = False
    return True


@pytest.mark.parametrize("fault,condition,rule", [
    (_lost_level, "tiles", "coverage"), (_other_threshold, "H1-theta", "threshold"),
    (_exchanged_sources, "tiles", "fan_in"), (_cleared_flag, "H0", "level_flag")],
    ids=["lost_level", "other_threshold", "exchanged_sources", "cleared_flag"])
def test_a_fault_in_a_level_unit(fault, condition, rule):
    seen = 0
    for held, program in _each_level(fault):
        assert rule in _rules(_check(held, program), condition)
        seen += 1
    assert seen >= 3


# -- the pass as it is placed --------------------------------------------------------------------------------------------
def _own_cores(program):
    """The cores of every pass that runs in level units, as the chip loads them (the executor runs the units')."""
    return [core for stage in P.neural(program) if stage.retimed_level_stages for core in stage.hard_core_mapping.cores]


def _other_weight(program) -> None:
    core = _own_cores(program)[-1]
    core.core_matrix = np.array(core.get_core_matrix(), dtype=np.float64)
    core.core_matrix[0, 0] += 1.0


def _other_register(program) -> None:
    core = _own_cores(program)[-1]
    core.threshold = float(np.max(core.threshold)) + 1.0


def _lost_placement(program) -> None:
    stage = next(s for s in P.neural(program) if s.retimed_level_stages)
    stage.hard_core_mapping.soft_core_placements_per_hard_core[0] = []


def _read_before_produced(program) -> None:
    """The last pass reads a node that no pass produced before it."""
    stage = [s for s in P.neural(program) if s.retimed_level_stages][-1]
    stage.input_map[0] = dataclasses.replace(stage.input_map[0], node_id=int(stage.output_map[0].node_id))


@pytest.mark.parametrize("fault,condition,rules", [
    (_other_weight, "tiles", {"fan_in", "bank_content"}), (_other_register, "H1-theta", {"threshold"}),
    (_lost_placement, "tiles", {"coverage"}), (_read_before_produced, "H9", {"reads_unproduced"})],
    ids=["other_weight", "other_register", "lost_placement", "read_before_produced"])
def test_a_fault_in_the_placed_cores_of_a_pass_that_its_level_units_do_not_hold(fault, condition, rules):
    """The run in level units keeps its outputs, and the chip would load the faulty cores: rejected in both variants of
    synchronized LIF."""
    held = levelled()[0]
    program = copy.deepcopy(held.deployment.program)
    fault(program)
    assert not _differs(held, program) and rules & _rules(_check(held, program), condition)
    windowed, ir = P.windowed_multipass()
    assert not P.run(windowed, ir, P.decl("windowed_lif")).violated("theorem1")
    faulty = P.clone(windowed)
    fault(faulty)
    assert rules & _rules(P.run(faulty, ir, P.decl("windowed_lif")), condition)
