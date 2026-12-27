"""The decision classes and the (class, reason) rows that several keys share."""

from __future__ import annotations

FUNCTION_BEARING = "function_bearing"
ADMISSIBILITY_BEARING = "admissibility_bearing"
COST_ONLY = "cost_only"
NOT_A_DECISION = "not_a_decision"
#: A key that sets other keys; its class for a value is the join over the keys that value sets.
COMPOSITE = "composite"
DECISION_CLASSES = (COST_ONLY, FUNCTION_BEARING, ADMISSIBILITY_BEARING, NOT_A_DECISION, COMPOSITE)
#: Join order of the leaf classes: a set of keys is as decisive as its most decisive member.
LEAF_JOIN_ORDER = (NOT_A_DECISION, COST_ONLY, ADMISSIBILITY_BEARING, FUNCTION_BEARING)

FB, AB, CO, ND = FUNCTION_BEARING, ADMISSIBILITY_BEARING, COST_ONLY, NOT_A_DECISION
GEOMETRY = (CO, "core geometry: changes tiling and packing, never outputs")
PRICING = (CO, "a constant or assumption the cost model prices with; nothing else reads it")
FLOORPLAN = (CO, "NoC floorplan of the priced chip; traffic cost only")
PRUNING = (FB, "removes weights, so the computed function changes")
RESERVED_S = (ND, "reserved: no run threads the per-depth S map, so every depth runs simulation_steps")
GATE = (AB, "a verification threshold: a deployment outside it is refused")
SAMPLES_0 = (AB, "sample count of a refusing certificate gate: fewer samples admit more, 0 disarms it")
METRIC_SAMPLE = (AB, "chooses the test samples of the deployed-metric reads the retention gate "
                      "judges; no tuner runs after them")
