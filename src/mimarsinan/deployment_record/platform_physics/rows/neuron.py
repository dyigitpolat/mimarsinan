"""Physics rows: a neuron's state and its update."""

from __future__ import annotations

from typing import Tuple

from mimarsinan.deployment_record.platform_physics.rows.groups import NEURON, Row
from mimarsinan.deployment_record.units import AREA, DIMENSIONLESS, ENERGY

ROWS: Tuple[Row, ...] = (
    # --- neuron: soma state and update -----------------------------------------------
    ("area_per_neuron_logic", NEURON, AREA, "um^2", "neurons_physical",
     "Silicon area of one neuron's update logic, excluding its state storage."),
    ("area_per_state_bit", NEURON, AREA, "um^2", "neurons_physical x membrane_bits",
     "Silicon area of one bit of per-neuron state storage."),
    ("membrane_bits", NEURON, DIMENSIONLESS, "bit", "declared, not multiplied",
     "Width of one neuron's membrane/accumulator state register."),
    ("e_neuron_update", NEURON, ENERGY, "pJ", "neurons_used x neuron_cycles_per_window",
     "Energy of one neuron state update at one timestep."),
    ("e_leak_per_neuron_step", NEURON, ENERGY, "pJ", "neurons_used x neuron_cycles_per_window",
     "Energy of one leak application per neuron per timestep, where leak is separable."),
)
