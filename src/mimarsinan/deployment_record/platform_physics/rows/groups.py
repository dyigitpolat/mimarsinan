"""The groups of the physics rows, the shape of a row, and the chip times a static power is charged over."""

from __future__ import annotations

from typing import Tuple

#: One constant: ``(key, group, dimension, display_unit, multiplicand, doc)``.
Row = Tuple[str, str, str, str, str, str]

ARRAY = "array"
PERIPHERY = "periphery"
NEURON = "neuron"
COMPUTE = "compute"
INTERCONNECT = "interconnect"
PROGRAMMING = "programming"
SYNC = "sync"
GLOBAL = "global"
AGGREGATE = "aggregate"

#: [U-ENERGY class 1] Every chip time a static power is charged over: the inference, the deployment's first load, the
#: reprogramming per round and the measured model's whole latency (one multiplicand alternative per wall).
_WALLS = ("e2e_latency_s", "latency_load_s", "latency_programming_s", "total_s")


def over_walls(per: str = "") -> str:
    """The multiplicand of a static row: ``per`` (a count) x each wall, as alternatives."""
    return " | ".join(f"{per} x {wall}" if per else wall for wall in _WALLS)
