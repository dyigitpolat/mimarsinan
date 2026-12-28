"""The executor of a per-event core holds for every input: random per-event deployments reach the strict verdict, every
fault seeded into the plan, the fold or its operations is named and rejected, and the integer rule that the operations are
compared with is the event-by-event network's."""

from __future__ import annotations

import contextlib
import copy
import dataclasses

import numpy as np
import pytest
import torch

import mimarsinan.certification.program_check.kernels.event_update as event_kernels
import mimarsinan.models.spiking.serial.event_update as event_update
import mimarsinan.models.spiking.serial.fold as fold
import mimarsinan.models.spiking.serial.policy as serial_policy
from mimarsinan.certification import program_check as pc
from mimarsinan.certification.program_check.kernels.event_range import most_events
from mimarsinan.certification.program_check.kernels.operations import mixing, recorded_operations
from mimarsinan.certification.program_check.reads import unit_deliveries
from mimarsinan.certification.program_check.report import ESTABLISHED, ConditionResult
from mimarsinan.certification.program_check.view import build_view
from mimarsinan.certification.randomized import executors as ex
from mimarsinan.certification.randomized import runner as R
from mimarsinan.certification.randomized.arms import (
    ARMS, EVENT_FAULTS, ON_EVENT, ON_EVENT_LEAK_SHIFT, ON_EVENT_LEAK_STEP,
)
from mimarsinan.certification.randomized.cost_draws import platform_constraints
from mimarsinan.certification.randomized.instance import EVENT_SEMANTICS, ODIN_LIF, PER_EVENT_LIF
from mimarsinan.certification.randomized.leaking.declared import drawn_leak
from mimarsinan.certification.randomized.leaking.stepwise import event_step
from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.support.host_kernel_evaluation import PER_SAMPLE, declare_host_kernel_evaluation
from mimarsinan.models.nn.lif_kernels import lif_fire_and_reset
from mimarsinan.models.spiking.membrane_leak import apply_membrane_leak
from mimarsinan.models.spiking.serial.event_update import EventUpdate
from mimarsinan.models.spiking.serial.refusals import EmissionBoundExceededError

from unit.certification.program_check import source_run_vehicles as S

CLEAN = (ON_EVENT, ON_EVENT_LEAK_SHIFT, ON_EVENT_LEAK_STEP)


def _rules(results) -> set:
    return {rule for name in S.CONDITIONS for rule in results[name].found}


# -- the verdict -------------------------------------------------------------------------------------------------------
def _checked(seed: int, arm_id: str, *, control: bool = False):
    """``(report, neurons whose sampled output differs)`` of one random deployment as Hard Core Mapping checks it, its
    fault engaged, or None where the toolchain refuses it."""
    arm = ARMS[arm_id].control() if control else ARMS[arm_id]
    instance, leak = R.instance_for(seed, arm), drawn_leak(arm.leak, R.stratum_seed(seed, arm))
    constraints = platform_constraints(R.targeted_declaration(seed, arm), hardware_bias=instance.hardware_bias)
    try:
        ref = R.reference(instance, arm, leak)
        with arm.engaged():
            ir, program = R.deployment(instance, constraints, seed, arm, leak=leak)
            run = ex.RUNS[instance.semantics]
            config = {**S.leaking_config(run.config, leak), "simulation_steps": instance.timesteps,
                      "cycle_accurate_lif_forward": True}
            declaration = pc.declaration_from_config(config, cores=constraints["cores"], has_laws=False)
            deployed = S.executor(S.Deployment(instance, ir, program, None, declaration))
            deployed.flow(program)
            differs = R.compare(ref.ir, ref.nodes, ir, R._run(program, instance, arm, leak))[1]
            for graph in (ir, ref.ir):
                declare_host_kernel_evaluation(graph, PER_SAMPLE)
            for op in (s.compute_op for s in program.stages if s.kind == "compute"):
                op.params["host_kernel_evaluation"] = PER_SAMPLE
            return pc.check_deployment(program, ir_graph=ir, declaration=declaration, unbounded_ir=ref.ir,
                                       executor=deployed), differs
    except ToolchainRefusal:
        return None


def _first(arm_id: str, count: int, *, differing: bool = False):
    """The first ``count`` accepted deployments, more where none of them has a ``differing`` output."""
    held = []
    for seed in range(60):
        got = _checked(seed, arm_id)
        if got is not None:
            held.append((seed, *got))
        if len(held) >= count and (not differing or any(differs for _, _, differs in held)):
            return held
    raise AssertionError(f"fewer than {count} deployments of {arm_id}")


@pytest.mark.parametrize("arm_id", CLEAN)
def test_a_correct_deployment_is_verified_for_every_input(arm_id):
    for seed, report, differs in _first(arm_id, 4):
        assert report.verified_for_every_input("theorem1") and not differs, (seed, report.theorem1)
        assert not report.violated("theorem1") and report.counts["events_per_step"] >= 1


@pytest.mark.parametrize("fault", EVENT_FAULTS)
def test_a_seeded_fault_rejects_the_deployment(fault):
    rows = _first(fault, 3, differing=True)
    for seed, report, _ in rows:
        assert pc.theorem1_refusal(report) is not None and not report.verified_for_every_input("theorem1"), seed
        control = _checked(seed, fault, control=True)
        assert control is None or (control[0].verified_for_every_input("theorem1") and not control[1]), seed


@pytest.mark.parametrize("semantics", EVENT_SEMANTICS)
@pytest.mark.parametrize("arm_id", CLEAN)
def test_the_executor_conditions_are_established(arm_id, semantics):
    for deployment in S.per_event(arm_id, semantics, 2):
        results = S.executor_results(deployment)
        for name in S.CONDITIONS:
            assert results[name].status == ESTABLISHED and results[name].checked, (name, [
                v.text() for v in results[name].violations + results[name].undecided])


# -- faults in the fold and in its operations --------------------------------------------------------------------------
def _folded(old: str, new: str):
    changed = S.rewritten(fold.lif_serial_fold, old, new)
    return serial_policy, "lif_serial_fold", changed


_END, _VISITS, _EVENT, _AXON = EventUpdate.end, EventUpdate.visits, EventUpdate._event, EventUpdate.axon


def _noting_events(self, events):
    self.seen = events.sum()
    return _VISITS(self, events)


def _whole_batch_silent(self, memb, counts):
    if bool(self.seen):
        _END(self, memb, counts)


def _leak_twice(self, memb, counts):
    _END(self, memb, counts)
    if self.soma_law.leak is not None:
        apply_membrane_leak(memb, self.soma_law.leak)


def _leak_of_each_event(self, memb, counts, delta):
    _EVENT(self, memb, counts, delta)
    if self.soma_law.leak is not None:
        apply_membrane_leak(memb, self.soma_law.leak)


def _late_tie(memb, threshold, **settings):
    return lif_fire_and_reset(memb, threshold + 1, **settings)


def _membrane_of_the_next_image(self, memb, counts):
    _END(self, memb, counts)
    memb.copy_(memb.roll(1, 0))


def _first_image_visits(self, events):
    return _VISITS(self, events[:1])


LOOP = "    for slot in canonical_slot_order(n_slots):\n"
BIAS = "    if hw_bias is not None:\n        update.bias(memb, counts, hw_bias)\n"
#: Per fault: what replaces the toolchain's code, and the rules that must name it.
FAULTS = {
    "rows visited backwards": ((_folded, "in canonical_slot_order(n_slots)", "in reversed(canonical_slot_order(n_slots))"),
                               {"event_sequence"}),
    "last row not visited": ((_folded, "in canonical_slot_order(n_slots)", "in canonical_slot_order(n_slots - 1)"),
                             {"event_sequence"}),
    "events of the next row": ((_folded, "multiplicities[slot], visits", "multiplicities[slot - 1], visits"),
                               {"event_sequence"}),
    "weights of the next neuron": ((_folded, "weight.unbind(-1), events", "weight.roll(1, -2).unbind(-1), events"),
                                   {"event_sequence"}),
    "visits of the next row": ((_folded, "visits[slot])", "visits[slot - 1])"), {"event_sequence"}),
    "bias before the rows": ((_folded, LOOP, BIAS + LOOP), {"event_sequence", "event_visits"}),
    "step ended by its events": ((_folded, "    update.end(memb, counts)\n",
                                  "    if bool((events != 0).any()):\n        update.end(memb, counts)\n"), {"absent_event"}),
    "membrane not kept": ((_folded, "    counts = torch.zeros_like(memb)\n",
                           "    memb = memb.clone()\n    counts = torch.zeros_like(memb)\n"), {"event_sequence"}),
    "spikes of the next neuron": ((_folded, "    return counts\n", "    return counts.roll(1, -1)\n"),
                                  {"delivered_name", "output_name", "host_read"}),
}


@pytest.mark.parametrize("name", sorted(FAULTS))
def test_a_fault_in_the_fold_is_named(name):
    (make, old, new), rules = FAULTS[name]
    with S.patched(make(old, new)):
        found = [_rules(S.executor_results(d)) for d in S.per_event(ON_EVENT_LEAK_STEP, PER_EVENT_LIF)]
    assert all(rules & held for held in found), found


OPERATION_FAULTS = {
    "a leak skipped in a silent step": (((EventUpdate, "visits", _noting_events), (EventUpdate, "end", _whole_batch_silent)),
                                        {"absent_event"}),
    "a second leak": (((EventUpdate, "end", _leak_twice),), {"absent_event", "event_update"}),
    "a leak after every event": (((EventUpdate, "_event", _leak_of_each_event),), {"absent_event", "event_update"}),
    "a tie lost": (((event_update, "lif_fire_and_reset", _late_tie),), {"event_update"}),
    "the membrane of another image": (((EventUpdate, "end", _membrane_of_the_next_image),), {"event_update"}),
    "the visits of the first image": (((EventUpdate, "visits", _first_image_visits),), {"event_visits"}),
}


@pytest.mark.parametrize("name", sorted(OPERATION_FAULTS))
def test_a_fault_in_an_operation_is_named(name):
    patches, rules = OPERATION_FAULTS[name]
    deployment = S.per_event(ON_EVENT_LEAK_STEP, ODIN_LIF)[0]
    with S.patched(*patches):
        result = S.executor_results(deployment)["kernels"]
    assert rules <= {v.rule for v in result.violations}, [v.text() for v in result.violations + result.undecided]


def _capped(self, memb, counts, weight, events, visits):
    for occurrence in range(min(int(visits), 2)):
        self._event(memb, counts, weight * (events > occurrence).to(memb.dtype))


def _of_the_whole_batch(self, memb, counts, weight, events, visits):
    for occurrence in range(int(visits)):
        self._event(memb, counts, weight * (events > occurrence).any(dim=0, keepdim=True).to(memb.dtype))


def _weight_worn_by_its_use(self, memb, counts, weight, events, visits):
    _AXON(self, memb, counts, weight, events, visits)
    weight.mul_(1.0)


def _another_visit_each_time(self, memb, counts, weight, events, visits):
    self.calls = getattr(self, "calls", 0) + 1
    _AXON(self, memb, counts, weight if self.calls < 90 else -weight, events, visits)


def _weight_read_twice(self, memb, counts, weight, events, visits):
    for occurrence in range(int(visits)):
        delta = weight * (events > occurrence).to(memb.dtype)
        self._event(memb, counts, delta)
        memb.masked_fill_(delta > 1e6, 1.0)


def _ended_early(self, memb, counts, weight, events, visits):
    for occurrence in range(int(visits)):
        if occurrence == 3:
            weight = -weight
        self._event(memb, counts, weight * (events > occurrence).to(memb.dtype))


@pytest.mark.parametrize("axon", [_capped, _of_the_whole_batch, _ended_early, _weight_worn_by_its_use,
                                  _another_visit_each_time, _weight_read_twice])
def test_the_visits_of_an_axon_are_equal_blocks(axon):
    """A visit left out, one that reads the whole batch, one that differs from the first, one that writes its weights,
    one that depends on the rows before it and one that reads an event apart from its sum with the membrane."""
    result = ConditionResult("kernels", ESTABLISHED)
    view = build_view(S.per_event(ON_EVENT, PER_EVENT_LIF)[0].identity, foreign=-7)
    declaration = S.per_event(ON_EVENT, PER_EVENT_LIF)[0].declaration
    with S.patched((EventUpdate, "axon", axon)):
        event_kernels.check_event_update(_policy(), "<=", view, declaration, 1 << 12, 6, result)
    assert {v.rule for v in result.violations} & {"event_visits", "event_update"}, result.found


def _policy(**law):
    return serial_policy.SerialLIFCyclePolicy(SomaLaw.resolve({
        "spiking_family": "lif", "spiking_variant": "streamed", "firing_granularity": "per_event",
        "firing_mode": "Novena", "thresholding_mode": "<=", **law}))


# -- what leaves the kernel open, and the preconditions of an absent event ---------------------------------------------
def _kernel(most, change=lambda core: None, **declared) -> ConditionResult:
    deployment = S.per_event(ON_EVENT, PER_EVENT_LIF)[0]
    view, result = build_view(copy.deepcopy(deployment.identity), foreign=-7), ConditionResult("kernels", ESTABLISHED)
    for core in (cv.core for unit in view.units for cv in unit.cores):
        change(core)
    event_kernels.check_event_update(_policy(), "<=", view, dataclasses.replace(deployment.declaration, **declared),
                                     1 << 12, most, result)
    return result


def test_the_clean_kernel_is_enumerated_up_to_the_events_an_axon_can_deliver():
    for most in (1, 2, 17):
        result = _kernel(most)
        assert not result.found and result.checked > 100, [v.text() for v in result.violations + result.undecided]


@pytest.mark.parametrize("most", [None, event_kernels.MOST_VISITS + 1])
def test_more_events_than_the_check_runs_leave_the_kernel_open(most):
    result = _kernel(most)
    assert set(result.found) == {"visit_range"} and not result.violations and not result.checked


def test_an_operation_that_the_check_does_not_know_leaves_the_kernel_open(monkeypatch):
    def through_an_unknown_operation(self, memb, counts, delta):
        _EVENT(self, memb, counts, torch.special.expit(delta) * 0 + delta)

    monkeypatch.setattr(EventUpdate, "_event", through_an_unknown_operation)
    result = _kernel(3)
    assert set(result.found) == {"unread_operation"} and not result.violations


def test_a_threshold_that_an_absent_event_reaches():
    """A window that starts at the threshold, or a threshold of zero: a visit without an event would spike."""
    def silent(core):
        core.threshold = 0.0

    assert set(_kernel(3, silent).found) == {"absent_event"}
    assert set(_kernel(3, membrane_init=1.0).found) == {"absent_event"}


def test_the_recorder_tells_a_mixing_operation_from_an_elementwise_one():
    x, w = torch.ones(3, 2, 5), torch.ones(2, 5)
    other = torch.ones(5)
    found = lambda call: mixing(recorded_operations(call, x=x, w=w), (3, 2, 5))  # noqa: E731
    assert found(lambda: x * w + 1) == (None, None)
    assert found(lambda: x.amax(dim=0, keepdim=True) * w)[1] is not None
    assert found(lambda: x.roll(1, 0))[1] is not None
    assert "number" in found(lambda: x.nonzero())[0]
    assert "no argument" in found(lambda: x * other)[0]


# -- the integer rule and the bound on the events ----------------------------------------------------------------------
@pytest.mark.parametrize("register", [None, (0, 255)])
def test_the_rule_is_the_event_by_event_network_s(register):
    rng = np.random.default_rng(20261228)
    rule = event_kernels.Rule(None if register is None else (0, 510), strict=False)
    for _ in range(60):
        images, neurons, rows = (int(v) for v in rng.integers(1, 5, size=3))
        weight = rng.integers(-9, 10, size=(neurons, rows))
        events, bias = rng.integers(0, 4, size=(images, rows)), rng.integers(-3, 4, size=neurons)
        theta = int(rng.integers(1, 20))
        memb = rng.integers(0, theta, size=(images, neurons))
        want = event_step(memb, weight, events, bias, theta, register)
        got = rule.step(2 * memb[:, None], 2 * weight[None], events[:, None], np.full((1, neurons), 2 * theta), 2 * bias[None])
        assert np.array_equal(got[0][:, 0], want[0]) and np.array_equal(got[1][:, 0], 2 * want[1])


@pytest.mark.parametrize("semantics", EVENT_SEMANTICS)
def test_no_axon_delivers_more_events_than_the_plan_bounds(semantics):
    """The largest number of visits of a run on random inputs stays within the bound."""
    seen = []
    visits = EventUpdate.visits

    def noted(self, events):
        out = visits(self, events)
        seen.append(int(out.max()) if out.numel() else 0)
        return out

    for deployment in S.per_event(ON_EVENT, semantics, 3):
        view = build_view(deployment.program, foreign=-6)
        bound = most_events([(view, unit_deliveries(deployment.program, view, deployment.declaration))],
                            deployment.declaration.spikes_per_step)
        seen.clear()
        torch.manual_seed(3)
        with S.patched((EventUpdate, "visits", noted)), torch.no_grad(), \
                contextlib.suppress(EmissionBoundExceededError):
            S.executor(deployment).flow(deployment.program)(torch.rand(256, deployment.instance.network.input_width))
        assert bound is not None and 1 <= max(seen) <= bound <= deployment.declaration.spikes_per_step


def test_the_bound_on_a_step_s_spikes_is_reached():
    """A membrane one below the threshold and charge ``P``: ``ceil(P / theta)`` spikes and never more, in any order."""
    rng, most = np.random.default_rng(7), 0
    for _ in range(400):
        theta, rows = int(rng.integers(1, 9)), int(rng.integers(1, 5))
        weight, events = rng.integers(-4, 9, size=(1, rows)), rng.integers(0, 4, size=(1, rows))
        charge = int((np.maximum(weight, 0) * events).sum())
        spikes = int(event_step(np.array([[theta - 1]]), weight, events, np.zeros(1, dtype=np.int64), theta)[0][0, 0])
        assert spikes <= -(-charge // theta)
        most += spikes == -(-charge // theta) and spikes > 1
    assert most > 20


def test_a_declared_register_that_the_executor_does_not_hold_is_named():
    deployment = S.per_event(ON_EVENT, ODIN_LIF)[0]
    other = deployment._replace(declaration=dataclasses.replace(deployment.declaration, register=(0.0, 511.0)))
    result = S.executor_results(other, S.executor(deployment))["source-names"]
    assert {v.rule for v in result.violations} == {"kernel_settings"}
