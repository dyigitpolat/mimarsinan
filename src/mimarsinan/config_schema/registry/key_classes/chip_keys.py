"""Decision classes: the chip's geometry, floorplan, physics and target bundle, and how layers pack onto its cores."""

from __future__ import annotations

from typing import Mapping, Tuple

from mimarsinan.config_schema.registry.key_classes.vocabulary import (
    AB, CO, COMPOSITE, FB, FLOORPLAN, GEOMETRY, ND, PRICING,
)

KEY_CLASSES: Mapping[str, Tuple[str, str]] = {
    "hw_config_mode": (FB, "search mode lets the co-search set chip keys, target_tq included"),
    "core_value_granularity": (CO, "which per-core quantities constrain co-residency; packing honours it"),
    "cores_per_tile": FLOORPLAN,
    "tile_grid_rows": FLOORPLAN,
    "tile_grid_cols": FLOORPLAN,
    "cores": (FB, "join of its fields: has_bias and operand are function-bearing, geometry, weight-sign and write "
                  "fields cost-only"),
    "max_axons": GEOMETRY,
    "max_neurons": GEOMETRY,
    "allow_coalescing": (CO, "lets soft cores share hard cores; outputs unchanged"),
    "allow_neuron_splitting": (CO, "splits layers across cores; outputs unchanged"),
    "allow_per_layer_s": (ND, "reserved gate: no mapping decision or validator reads it"),
    "platform_physics_profile": PRICING,
    "platform_physics_overrides": PRICING,
    "activity_factor": PRICING,
    "target": (COMPOSITE, "sets the keys of a target bundle"),
    "target_overrides": (COMPOSITE, "replaces bundle keys one by one"),
    "target_claim_class": (ND, "a bundle label; nothing decides on it"),
    "target_faithfulness_class": (ND, "a bundle label; nothing decides on it"),
    "layer_core_types": (FB, "each layer's core type sets its weight grid and the cores it packs onto"),
    "weight_sign_granularity": (AB, "the ODIN fabric claim in logical slots (the export's row-pair split is exact on "
                                    "the integer grid): a fabric or bundle of another sign placement is refused"),
}
