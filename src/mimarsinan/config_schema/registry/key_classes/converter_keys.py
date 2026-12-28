"""Decision classes: what a cell stores and what a converter reads: the grids, the readout law and its lanes."""

from __future__ import annotations

from typing import Mapping, Tuple

from mimarsinan.config_schema.registry.key_classes.vocabulary import FB

KEY_CLASSES: Mapping[str, Tuple[str, str]] = {
    "activation_bits": (FB, "the value grid at every host-chip boundary"),
    "target_tq": (FB, "the activation quantization levels"),
    "weight_bits": (FB, "the weight grid"),
    "readout_law": (FB, "join of its fields: the ADC and requantization law sets the integer outputs"),
    "readout_ranges": (FB, "per consumer group gives each group of a perceptron's columns its own output grid"),
    "quantizer_state": (FB, "the declared readout ranges and entry grids move every grid they name"),
    "weight_scale_rule": (FB, "a fractional scale moves the weight codes and the law's multiplier"),
    "bias_resolution": (FB, "a bias held at the law's resolution moves the law's B and the float bias"),
    "weight_scale_granularity": (FB, "a scale per output neuron moves every weight code, threshold and lattice"),
    "onchip_arithmetic": (FB, "join of its fields: lanes move rounding (one per lane) and host-op placement"),
}
