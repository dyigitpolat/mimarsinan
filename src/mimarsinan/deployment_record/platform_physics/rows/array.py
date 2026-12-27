"""Physics rows: the crossbar itself: its cells, their area, their energy and their errors."""

from __future__ import annotations

from typing import Tuple

from mimarsinan.deployment_record.platform_physics.rows.groups import ARRAY, Row
from mimarsinan.deployment_record.units import AREA, DIMENSIONLESS, ENERGY, TIME

ROWS: Tuple[Row, ...] = (
    # --- array: the crossbar itself -------------------------------------------------
    ("area_per_cell", ARRAY, AREA, "um^2", "cells_physical",
     "Silicon area of one weight cell (one crossbar intersection), including its share "
     "of local wiring."),
    ("area_per_cell_per_weight_bit", ARRAY, AREA, "um^2",
     "cells_physical x weight_bits",
     "Incremental cell area per weight bit, for targets whose cell area scales with "
     "precision (digital SRAM arrays) rather than being fixed (analog conductance)."),
    ("e_mac", ARRAY, ENERGY, "pJ", "synaptic_events",
     "Array energy of one multiply-accumulate, excluding conversion and periphery. "
     "On an event-driven chip one synaptic event IS one MAC, so the event census "
     "is the multiplicand."),
    # [U-C2 G-2] The time twin of e_mac: a chip without a fixed timestep prices its compute per synaptic operation.
    ("t_synaptic_op", ARRAY, TIME, "ns", "synaptic_events",
     "Wall time of one synaptic operation on an event-driven core that runs its operations one at a time: the time "
     "twin of e_mac, on the same event census (one operation per input event and neuron the core processes for it; a "
     "core that visits every neuron per input event counts its whole sweep). A chip without a fixed timestep declares "
     "it and leaves t_cycle undeclared; its compute time is t_synaptic_op x synaptic_events where one core runs every "
     "event and, on several concurrent cores, t_synaptic_op x synaptic_events_busiest_core (each pass at its busiest "
     "core, which the candidate plane states); refused by name without an event census or a declared activity_factor, "
     "or on several cores where a view states the census as one total (a sealed record). A declared t_cycle takes "
     "precedence: a timestep's wall holds its events."),
    ("t_array_read", ARRAY, TIME, "ns", "timesteps",
     "Wall time of one array read (column integration) at the declared array size; "
     "one integration happens per timestep."),
    ("conductance_levels", ARRAY, DIMENSIONLESS, "levels", "declared, not multiplied",
     "Distinct programmable conductance states per cell; bounds representable weight "
     "precision."),
    ("write_sigma", ARRAY, DIMENSIONLESS, "fraction", "declared, not multiplied",
     "Relative programming noise (sigma/mu) of a written conductance."),
    ("read_sigma", ARRAY, DIMENSIONLESS, "fraction", "declared, not multiplied",
     "Relative read noise (sigma/mu) of a sensed column current."),
)
