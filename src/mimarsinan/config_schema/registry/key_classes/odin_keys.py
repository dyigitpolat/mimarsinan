"""Decision classes: the FPGA backend's keys (the ODIN port), each the class of what its consumers do."""

from __future__ import annotations

from typing import Mapping, Tuple

from mimarsinan.config_schema.registry.key_classes.vocabulary import AB

KEY_CLASSES: Mapping[str, Tuple[str, str]] = {
    "enable_odin_fpga_simulation": (AB, "arms the ODIN device's count refusal against the HCM reference"),
    "odin_fpga_sample_count": (AB, "sample count of the ODIN device's count refusal: fewer samples admit more"),
    "enable_odin_hacc_export": (AB, "arms the export's twin-versus-HCM count refusal; no bundle is written past it"),
    "odin_fpga_xclbin_path": (AB, "the device image the ODIN count refusal runs on (a bitstream of another fabric "
                                  "is refused against the declared claims)"),
    "odin_hacc_bundle_samples": (AB, "the samples the export's twin-versus-HCM count refusal judges"),
    "odin_hacc_certification_samples": (AB, "the samples whose per-pass counts the bundle freezes for the board's "
                                            "exact-count check: fewer samples admit more"),
    "odin_sample_split": (AB, "the split both ODIN steps draw their samples from: their count refusals judge those "
                              "samples (U-HV)"),
}
