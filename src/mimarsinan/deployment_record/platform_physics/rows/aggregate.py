"""Physics rows: what a chip publishes when it publishes no decomposition."""

from __future__ import annotations

from typing import Tuple

from mimarsinan.deployment_record.platform_physics.rows.groups import AGGREGATE, Row
from mimarsinan.deployment_record.units import AREA, ENERGY

ROWS: Tuple[Row, ...] = (
    # --- aggregate: what a chip publishes when it publishes no decomposition ----------
    ("e_synaptic_event_total", AGGREGATE, ENERGY, "pJ", "synaptic_events",
     "Whole-system energy per synaptic event: measured chip power divided by the "
     "synaptic events that produced it, so it already contains array, neuron, routing "
     "and static contributions. Most published chips report this rather than a "
     "decomposition. It SUPERSEDES the decomposed terms — never sum both."),
    ("area_per_core_total", AGGREGATE, AREA, "um^2", "cores_physical",
     "Measured silicon footprint of one complete core — array, periphery, neuron "
     "logic, router and local memory together, as published core floorplans report "
     "it. SUPERSEDES the decomposed area constants; never sum both."),
)
