"""Decision classes: writes, their batch and rate, and the buffers that hold values between passes."""

from __future__ import annotations

from typing import Mapping, Tuple

from mimarsinan.config_schema.registry.key_classes.vocabulary import AB, CO, ND

KEY_CLASSES: Mapping[str, Tuple[str, str]] = {
    "pass_buffer_capacity_bytes": (AB, "a schedule whose carried rasters exceed the buffer is refused"),
    "write_overlap": (CO, "join of its fields: exposed write time only"),
    "write_ports": (CO, "write time only"),
    "min_lifetime_hours": (AB, "a program below the lifetime floor is inadmissible by name"),
    "min_inference_rate_hz": (AB, "a program that sustains fewer inferences per second at its batch is inadmissible by "
                                  "name"),
    "inference_batch_K": (CO, "amortizes writes over K inferences; priced terms only"),
    "inference_rate_hz": (ND, "converts a lifetime from inferences to hours; under min_lifetime_hours "
                              "it scales the judged lifetime (flagged for the owner)"),
    "carry_buffer_bytes": (AB, "an on-chip carry buffer: a wavefront group whose live carry exceeds it is refused"),
}
