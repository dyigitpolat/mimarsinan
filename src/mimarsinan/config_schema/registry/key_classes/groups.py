"""The decision class of each concern group: a key without a row of its own takes its group's."""

from __future__ import annotations

from typing import Mapping, Tuple

from mimarsinan.config_schema.registry.key_classes.vocabulary import CO, FB, ND

GROUP_CLASSES: Mapping[str, Tuple[str, str]] = {
    "workload": (FB, "selects the inputs the network trains and computes on (data, scale, encoding, "
                     "augmentation order)"),
    "model": (FB, "selects the network architecture"),
    "spiking": (FB, "selects the core semantics and the neuron dynamics"),
    "hardware": (CO, "declares the chip the program is laid onto (every key classified below)"),
    "mapping_strategy": (CO, "chooses how the program is laid onto the chip (every key classified below)"),
    "co_search": (FB, "the search winner sets architecture and chip keys, target_tq included"),
    "conversion": (FB, "sets the quantization the deployed weights and activations take"),
    "tuning": (FB, "steers the adaptation that sets the deployed weights and thresholds"),
    "training": (FB, "sets the trained weights"),
    "deployment_target": (ND, "a simulator transport, a trace, a wall-clock bound or a flag-only "
                              "threshold; outputs, cost and admission unchanged"),
    "run": (ND, "run identity, location, resume point, visualization or a resolved runtime fact; "
                "outputs, cost and admission unchanged"),
}
