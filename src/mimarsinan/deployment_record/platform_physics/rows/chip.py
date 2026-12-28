"""Physics rows: barriers between passes and whole-chip constants."""

from __future__ import annotations

from typing import Tuple

from mimarsinan.deployment_record.platform_physics.rows.groups import GLOBAL, SYNC, Row, over_walls
from mimarsinan.deployment_record.units import AREA, ENERGY, POWER, TIME

ROWS: Tuple[Row, ...] = (
    # --- sync: barriers between passes -------------------------------------------------
    ("e_sync_barrier", SYNC, ENERGY, "pJ", "sync_count",
     "Energy of one chip-wide synchronization barrier."),
    ("t_sync_barrier", SYNC, TIME, "ns", "sync_count",
     "Wall time of one chip-wide synchronization barrier."),
    # --- global: whole-chip constants ---------------------------------------------------
    ("t_cycle", GLOBAL, TIME, "ns", "latency_steps",
     "Wall time of one timestep. The single constant that converts the record's integer "
     "latency_steps into seconds, and therefore gates E2E latency and throughput. A chip "
     "without a fixed timestep (an event-driven core that runs its synaptic operations one "
     "at a time) declares t_synaptic_op instead and leaves t_cycle undeclared."),
    ("t_device_cycle", GLOBAL, TIME, "ns", "device_cycles",
     "One clock cycle of a chip driven pass by pass, with the device cycles of its passes counted by the measured "
     "pass-time law the description or the run declares (pass_time_law): the compute time of such a chip, in place of "
     "t_cycle or t_synaptic_op."),
    ("area_global_fixed", GLOBAL, AREA, "mm^2", "declared, not multiplied",
     "Whole-chip area that scales with neither cores nor tiles (host link and memory PHYs, controller, PLLs, "
     "pads): [U-A] the sum of the chip's declared chip_components at its node (area_components), else a sourced "
     "scalar; refused by name where neither exists (an estimate prices only on a projection)."),
    ("p_static_per_core", GLOBAL, POWER, "mW", over_walls("cores_physical"),
     "Static (leakage) power of one core while powered: [U-ENERGY] over every priced chip time (the inference, "
     "the deployment's first load, the reprogramming per round, the measured model's whole latency)."),
    ("p_static_global", GLOBAL, POWER, "mW", over_walls(),
     "Static (leakage) power of the whole chip outside its cores, over every priced chip time (as p_static_per_core)."),
)
