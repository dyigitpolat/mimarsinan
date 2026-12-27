"""Decision classes: the neuron model: its window, its membrane register and its bias."""

from __future__ import annotations

from typing import Mapping, Tuple

from mimarsinan.config_schema.registry.key_classes.vocabulary import FB

KEY_CLASSES: Mapping[str, Tuple[str, str]] = {
    "has_bias": (FB, "the bias mode changes the weight-quantization grid; a core type without its own "
                     "takes the platform's (the flat key, then the nested one)"),
    "simulation_steps": (FB, "the spike window S"),
    "membrane_bits": (FB, "a fixed-width membrane register: the soma law saturates at its rails, so counts move"),
    "membrane_signed": (FB, "the saturating register's rails (two's complement, or a floor at zero)"),
    "bias_row_splitting": (FB, "spreads a parameter-encoded bias over k always-on rows: the weight grid then comes "
                               "from max|w| alone, so the weight codes move"),
    "bias_rows_per_perceptron": (FB, "the declared k of a fixed split: the bias grid's ratio and the rows"),
}
