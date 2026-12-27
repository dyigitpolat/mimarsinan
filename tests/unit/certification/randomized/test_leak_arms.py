"""Random deployments under a leak, against the identity program and the step-by-step network, and the leak's faults."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import torch

import mimarsinan.certification.randomized.executors as ex
from mimarsinan.certification.randomized import network, runner
from mimarsinan.certification.randomized.arms import ARMS, LEAK_FAULTS, ON_LEAK_SHIFT, ON_LEAK_STEP
from mimarsinan.certification.randomized.instance import (
    INPUT, NEURAL, STREAMED_LIF, SYNCHRONIZED_LIF, SYNCHRONIZED_TTFS, WINDOWED_LIF, Instance, Layer, Network,
)
from mimarsinan.certification.randomized.leaking import stepwise
from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK, STEP_LEAK, MembraneLeak, MembraneLeakRefusal
from mimarsinan.mapping.latency.depth_balancing import RELAY_MARKER
from mimarsinan.models.spiking.hybrid import lif_step
from mimarsinan.models.spiking.hybrid.flow import SpikingHybridCoreFlow
from mimarsinan.spiking.spike_trains import uniform_spike_train

ACCEPTED = (runner.EQUAL, runner.COUNTEREXAMPLE, "vacuous")


def _accepted(arm_id: str, count: int):
    rows, seed = [], 0
    while len(rows) < count:
        verdict = runner.run_instance(seed, arm_id)
        assert verdict.outcome in ACCEPTED + (runner.REFUSED,), verdict.detail
        if verdict.outcome in ACCEPTED:
            rows.append(verdict)
        seed += 1
    return rows


@pytest.mark.parametrize("arm_id", [ON_LEAK_SHIFT, ON_LEAK_STEP])
def test_no_accepted_deployment_departs(arm_id):
    rows = _accepted(arm_id, 40)
    assert {v.outcome for v in rows} <= {runner.EQUAL, "vacuous"}
    assert {v.semantics for v in rows} == {STREAMED_LIF, WINDOWED_LIF}
    assert all(v.network_claim == network.STEPWISE and v.network_windows and not v.network_mismatches for v in rows)
    assert sum(v.multipass for v in rows) >= 10 and len({v.leak for v in rows}) >= 3


@pytest.mark.parametrize("arm_id", [ON_LEAK_SHIFT, ON_LEAK_STEP])
def test_the_per_core_loop_leaks_as_the_packed_executor_does(arm_id, monkeypatch):
    seeds = [s for s in range(16) if runner.run_instance(s, arm_id).outcome == runner.EQUAL]
    monkeypatch.setattr(SpikingHybridCoreFlow, "use_packed_cycle_executor", False, raising=False)
    monkeypatch.setattr(lif_step, "run_neural_segment_packed", None)
    assert len(seeds) >= 6
    for seed in seeds:
        verdict = runner.run_instance(seed, arm_id)
        assert verdict.outcome == runner.EQUAL and not verdict.network_mismatches, (seed, verdict.detail)


def test_a_pass_that_reads_no_input_runs():
    """Seed 2216: every weight from its one-neuron producers is zero, so its last pass holds bias-driven cores alone."""
    verdict = runner.run_instance(2216, ON_LEAK_STEP)
    assert (verdict.outcome, verdict.semantics) == (runner.EQUAL, WINDOWED_LIF), verdict.detail


@pytest.mark.parametrize("fault", LEAK_FAULTS)
def test_every_fault_is_caught_and_its_paired_control_is_equal(fault):
    outcomes, seed = Counter(), 0
    while outcomes["caught"] < 5:
        assert seed < 60, outcomes
        if runner.run_instance(seed, fault).outcome == runner.COUNTEREXAMPLE:
            assert runner.run_instance(seed, fault, control=True).outcome == runner.EQUAL
            outcomes["caught"] += 1
        seed += 1


@pytest.mark.parametrize("semantics", [SYNCHRONIZED_LIF, SYNCHRONIZED_TTFS])
def test_a_semantics_that_reads_the_window_s_charge_refuses_a_leak(semantics):
    with pytest.raises(MembraneLeakRefusal, match="arrive"):
        runner.reference(_skip(semantics), ARMS[ON_LEAK_SHIFT], MembraneLeak(SHIFT_LEAK, 2))


def _skip(semantics: str = STREAMED_LIF) -> Instance:
    """input -> a -> b -> c with a skip a -> c: one relay core carries a's spikes past b."""
    a = Layer("a", NEURAL, (INPUT,), 3, weights=((3, 1), (2, 2), (1, 4)), bias=(0, 1, 0), theta=4)
    b = Layer("b", NEURAL, ("a",), 2, weights=((3, -1, 2), (2, 2, 1)), bias=(0, 0), theta=3)
    c = Layer("c", NEURAL, ("b", "a"), 2, weights=((2, 1, 3, 1, 2), (1, 3, 1, 2, -1)), bias=(0, 0), theta=5)
    return Instance(seed=0, semantics=semantics, timesteps=6, hardware_bias=True,
                    network=Network(2, (a, b, c), ("a", "b", "c")), inputs=((6, 3), (4, 5), (2, 6), (5, 1)))


@pytest.mark.parametrize("leak", [MembraneLeak(SHIFT_LEAK, 1), MembraneLeak(STEP_LEAK, 1)], ids=MembraneLeak.tag)
def test_a_leak_before_the_comparison_silences_the_relays_in_both_programs(leak):
    """The identity program shares the executor, so only the step-by-step network shows a fault in both."""
    instance, arm = _skip(), ARMS[ON_LEAK_SHIFT]
    ref = runner.reference(instance, arm, leak)
    assert any(getattr(node, RELAY_MARKER, False) for node in ref.ir.nodes)
    assert runner.network_relation(instance, ref, leak)[2] == 0
    with ARMS["leak-order"].engaged():
        faulty = runner.reference(instance, arm, leak)
    assert runner.network_relation(instance, faulty, leak)[2] > 0


def test_the_step_by_step_network_encodes_as_the_toolchain_does():
    for T in range(1, stepwise.EXACT_ENCODER_WINDOW + 1):
        counts = np.arange(T + 1, dtype=np.int64)
        want = uniform_spike_train(torch.from_numpy(counts / T), T).numpy().astype(np.int64)
        assert np.array_equal(stepwise.uniform_train(counts, T), want), T
    with pytest.raises(stepwise.StepwiseWindowError):
        stepwise.uniform_train(counts, stepwise.EXACT_ENCODER_WINDOW + 1)
