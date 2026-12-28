"""The leak's integer update, and where in a neuron's step the executors apply it."""

from __future__ import annotations

import random
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK, STEP_LEAK, MembraneLeak, MembraneLeakRefusal
from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.models.spiking.cycle_policy import cycle_neuron_policy
from mimarsinan.models.spiking.hybrid.executors.gated_window import require_gated_window_admissible
from mimarsinan.models.spiking.membrane_leak import apply_membrane_leak, require_leak_deployment_admissible
from mimarsinan.models.spiking.serial import lif_serial_fold, refuse_cycle_atomic_walk

U = torch.arange(-300, 301, dtype=torch.float64)
LEAKS = [MembraneLeak(SHIFT_LEAK, k) for k in (1, 2, 5, 31)] + [MembraneLeak(STEP_LEAK, k) for k in (1, 3, 500)]
PER_EVENT = SomaLaw.resolve({"spiking_family": "lif", "spiking_variant": "streamed", "firing_mode": "Novena",
                             "firing_granularity": "per_event", "membrane_bits": 8})


def _law(leak: MembraneLeak, base: SomaLaw = SomaLaw.resolve({})) -> SomaLaw:
    return replace(base, membrane_leak=leak.form, membrane_leak_amount=leak.amount)


def _integer(u: int, leak: MembraneLeak) -> int:
    if leak.form == SHIFT_LEAK:
        return u - (u >> leak.amount)
    return max(u - leak.amount, 0) if u > 0 else min(u + leak.amount, 0)


@pytest.mark.parametrize("leak", LEAKS, ids=MembraneLeak.tag)
class TestTheUpdate:
    def test_it_is_the_integer_law_and_never_raises_a_magnitude(self, leak):
        held = U.clone()
        apply_membrane_leak(held, leak)
        assert held.tolist() == [_integer(int(u), leak) for u in U.tolist()]
        assert bool((held.abs() <= U.abs()).all()) and held[300] == 0

    def test_it_keeps_the_half_unit_lattice(self, leak):
        held = U + 0.5
        apply_membrane_leak(held, leak)
        assert torch.equal(2 * held, torch.round(2 * held))


@pytest.mark.parametrize("leak", LEAKS, ids=MembraneLeak.tag)
def test_a_step_adds_its_charge_fires_resets_and_then_leaks(leak):
    policy = cycle_neuron_policy("lif", "", "Default", soma_law=_law(leak))
    rng = random.Random(3)
    for theta in (1, 4, 7):
        state = policy.make_state(1, 1, torch.device("cpu"), torch.float64)
        u = 0
        for _ in range(60):
            charge = rng.randint(-9, 9)
            fired = policy.advance(state, torch.tensor([[float(charge)]], dtype=torch.float64),
                                   torch.tensor(float(theta)), thresholding_mode="<=", output_dtype=torch.float64)
            u += charge
            spike = int(u >= theta)
            u = _integer(u - theta * spike, leak)
            assert (int(fired), float(state["memb"])) == (spike, u)


@pytest.mark.parametrize("leak", LEAKS, ids=MembraneLeak.tag)
def test_a_relay_core_fires_on_every_spike_it_receives(leak):
    """Its weight equals its threshold: a leak before the comparison would silence it."""
    policy = cycle_neuron_policy("lif", "", "Default", soma_law=_law(leak))
    state = policy.make_state(1, 1, torch.device("cpu"), torch.float64)
    train = [1, 0, 1, 1, 0, 0, 1]
    out = [int(policy.step(state, torch.eye(1, dtype=torch.float64), torch.tensor([[float(s)]], dtype=torch.float64),
                           torch.tensor(1.0), hw_bias=None, thresholding_mode="<=")) for s in train]
    assert out == train


@pytest.mark.parametrize("leak", [MembraneLeak(SHIFT_LEAK, 2), MembraneLeak(STEP_LEAK, 3)], ids=MembraneLeak.tag)
def test_a_per_event_core_leaks_once_after_the_step_s_last_event(leak):
    law, rng = _law(leak, PER_EVENT), random.Random(9)
    for _ in range(20):
        slots, theta = rng.randint(1, 5), rng.randint(2, 40)
        weights = [rng.randint(-7, 7) for _ in range(slots)]
        bias = rng.randint(-7, 7)
        memb, u = torch.zeros(1, 1, dtype=torch.float64), 0
        for _step in range(6):
            events = [rng.randint(0, 3) for _ in range(slots)]
            got = lif_serial_fold(memb, torch.tensor([weights], dtype=torch.float64),
                                  torch.tensor([events], dtype=torch.float64), torch.tensor(float(theta)), soma_law=law,
                                  hw_bias=torch.tensor([float(bias)], dtype=torch.float64))
            count = 0
            for delta in [w for w, n in zip(weights, events) for _ in range(n)] + [bias]:
                u = min(max(u + delta, 0), 255)
                if u >= theta:
                    count, u = count + 1, 0
            u = _integer(u, leak)
            assert (int(got), float(memb)) == (count, u)


class TestWhatIsRefusedByName:
    LAW = _law(MembraneLeak(SHIFT_LEAK, 2))

    def test_the_gated_window_and_the_integrating_walk(self):
        with pytest.raises(MembraneLeakRefusal, match="arrive"):
            require_gated_window_admissible(self.LAW, "Default")
        with pytest.raises(MembraneLeakRefusal, match="total charge"):
            refuse_cycle_atomic_walk(self.LAW, retime=False, synchronized=True)
        for retime in (False, True):  # the walks that run every step leak (tests/unit/spiking/test_leaking_training_walk)
            refuse_cycle_atomic_walk(self.LAW, retime=retime, synchronized=False)

    def test_the_cascaded_ttfs_policy(self):
        with pytest.raises(MembraneLeakRefusal, match="TTFS"):
            cycle_neuron_policy("ttfs_cycle_based", "cascaded", "TTFS", soma_law=self.LAW)

    @staticmethod
    def _program(matrix=((1, 2), (3, -4)), threshold=4.0, bias=None, role=None):
        core = SimpleNamespace(threshold=threshold, neurons_per_core=2, hardware_bias=bias,
                               get_core_matrix=lambda: np.asarray(matrix, dtype=np.float64))
        mapping = SimpleNamespace(cores=[core], soft_core_placements_per_hard_core=[[{"psum_role": role}]])
        return SimpleNamespace(stages=[SimpleNamespace(name="s", hard_core_mapping=mapping)])

    def test_an_integer_program_is_admitted(self):
        require_leak_deployment_admissible(self._program(bias=np.array([1.0, -2.0])), self.LAW, membrane_init=0.5)

    @pytest.mark.parametrize("program,init,match", [
        (dict(matrix=((0.5, 1), (1, 1))), 0.0, "not an integer"), (dict(threshold=1.5), 0.0, "not an integer"),
        (dict(bias=np.array([0.25, 1.0])), 0.0, "not an integer"), (dict(threshold=3.0), 0.25, "lif_membrane_init"),
        (dict(role="partial_pos"), 0.0, "partial"),
    ])
    def test_a_program_off_the_lattice_or_in_partial_sums(self, program, init, match):
        built = self._program(**program)
        require_leak_deployment_admissible(built, SomaLaw.resolve({}), membrane_init=init)
        with pytest.raises(MembraneLeakRefusal, match=match):
            require_leak_deployment_admissible(built, self.LAW, membrane_init=init)
