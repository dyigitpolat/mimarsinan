"""The membrane leak's update, the leak of the training network's node, and what a program must hold for the leak to
act as the integer law it names."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Optional

import numpy as np
import torch

from mimarsinan.chip_simulation.membrane_leak import (
    MEMBRANE_LEAK_KEY, SHIFT_LEAK, MembraneLeak, MembraneLeakRefusal)
from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.mapping.support.neuron_thresholds import threshold_report
from mimarsinan.models.nn.lif_kernels import CHIP_LATTICE_SCALE, NeuronLattice
from mimarsinan.models.perceptron_mixer.membrane_lattice import membrane_lattice_theta


def apply_membrane_leak(memb: torch.Tensor, leak: MembraneLeak) -> None:
    """The leak a neuron's step ends with, in place, on the membrane in the chip's integer units.

    ``floor(u / 2**k)`` is the arithmetic shift ``u >> k`` and, on the half-unit lattice of a half-step start, that of
    the membrane's integer part, so both forms map the lattice into itself."""
    if leak.form == SHIFT_LEAK:
        memb.sub_(torch.floor(memb * 2.0 ** -leak.amount))
        return
    memb.copy_(torch.sign(memb) * torch.clamp_min(memb.abs() - float(leak.amount), 0.0))


class NodeLeak:
    """The leak on the training network's membrane, whose unit is the threshold: ``theta`` integer units. Inside the
    measurement plane the membrane lies on the chip's lattice, and the update is the chip's, integer for integer. The
    charge taken is a constant to the gradient."""

    def __init__(self, leak: MembraneLeak, theta: "float | NeuronLattice") -> None:
        self.leak, self.theta = leak, theta

    def __call__(self, memb: torch.Tensor, *, on_lattice: bool) -> torch.Tensor:
        held = memb.detach().to(torch.float64)
        theta = self.theta.on(held) if isinstance(self.theta, NeuronLattice) else float(self.theta)
        units = held * theta
        if on_lattice:
            units = torch.round(units * CHIP_LATTICE_SCALE) / CHIP_LATTICE_SCALE
        left = units.clone()
        apply_membrane_leak(left, self.leak)
        return memb - ((units - left) / theta).to(memb.dtype)


@contextmanager
def leaking_node(lif: Any, perceptron: Any, soma_law: Optional[SomaLaw]) -> Iterator[None]:
    """For one hop of the training walk, its LIF node ends every step with the declared leak. The leak counts integer
    units, so it acts from the first projection of Weight Quantization on, which sets the perceptron's integer
    threshold; a network of float weights is adapted without it."""
    leak = None if soma_law is None else soma_law.leak
    theta = None if leak is None else membrane_lattice_theta(perceptron)
    if leak is None or theta is None:
        yield
        return
    lif.if_node.membrane_leak = NodeLeak(leak, theta)
    try:
        yield
    finally:
        lif.if_node.membrane_leak = None


def _off_lattice(values: Any, scale: float = 1.0) -> bool:
    held = np.asarray(values, dtype=np.float64) * scale
    return not np.array_equal(held, np.round(held))


def require_leak_deployment_admissible(hybrid_mapping: Any, soma_law: Optional[SomaLaw], *,
                                       membrane_init: float) -> None:
    """Refuse by name a leaking program whose membranes leave the integer lattice (a weight, bias or threshold that is
    not an integer, a starting membrane off the half units) or whose fan-in is thresholded in partial sums."""
    leak = None if soma_law is None else soma_law.leak
    if leak is None:
        return
    for stage in getattr(hybrid_mapping, "stages", None) or ():
        mapping = getattr(stage, "hard_core_mapping", None)
        for index, core in enumerate(getattr(mapping, "cores", None) or ()):
            where = f"{MEMBRANE_LEAK_KEY}={leak.form!r} is refused on stage {stage.name!r} core {index}: "
            theta = np.asarray(threshold_report(core.threshold), dtype=np.float64)
            bias = getattr(core, "hardware_bias", None)
            if _off_lattice(core.get_core_matrix()) or _off_lattice(theta) or bias is not None and _off_lattice(bias):
                raise MembraneLeakRefusal(
                    where + "a weight, bias or threshold is not an integer, and the leak is an integer law of the "
                    "chip's units. Quantize the weights (weight_bits), or drop the leak.")
            if membrane_init and _off_lattice(theta * float(membrane_init), CHIP_LATTICE_SCALE):
                raise MembraneLeakRefusal(
                    where + f"lif_membrane_init={membrane_init} starts a membrane off the half units of the lattice.")
        for placements in getattr(mapping, "soft_core_placements_per_hard_core", None) or ():
            role = next((p.get("psum_role") for p in placements if p.get("psum_role") is not None), None)
            if role is not None:
                raise MembraneLeakRefusal(
                    f"{MEMBRANE_LEAK_KEY}={leak.form!r} is refused on stage {stage.name!r}: a core thresholds a "
                    f"partial sum (role {role!r}), and leaking partial membranes do not add up to the neuron's.")
