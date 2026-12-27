"""A chip driven pass by pass as on the FPGA card, declared: which ODIN core it builds.

A run (or a profile) states ``pass_time_law``: the published core or a generated one of the declared geometry, with its
source, and the sequencer's clock as the constant ``t_device_cycle``. The compute time is then that clock times the
device cycles of the passes (``quantities.declarations.device_cycles`` counts them by the measured law,
``chip_simulation.odin_hacc.pass_time_law``), in place of a time per step or per synaptic operation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping

from mimarsinan.common.refusal import ToolchainRefusal

PASS_TIME_FIELD = "pass_time_law"
DEVICE_CYCLE = "t_device_cycle"
PUBLISHED, GENERATED = "published", "generated"
CORES = (PUBLISHED, GENERATED)
_FIELDS = frozenset({"core", "citation", "note"})


class PassTimeError(ToolchainRefusal, ValueError):
    """A pass-time declaration that names no known core, an unknown field or no source, or a chip outside its law."""


@dataclass(frozen=True)
class PassTimeDeclaration:
    core: str
    citation: str = ""
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"core": self.core, "citation": self.citation, "note": self.note}

    @classmethod
    def from_dict(cls, data: Any) -> "PassTimeDeclaration":
        if not isinstance(data, Mapping) or set(data) - _FIELDS or data.get("core") not in CORES:
            raise PassTimeError(f"{PASS_TIME_FIELD} states its core ({list(CORES)}) with a citation or a note, got "
                                f"{data!r}")
        text = {key: str(data.get(key) or "") for key in ("citation", "note")}
        if not any(text.values()):
            raise PassTimeError(f"{PASS_TIME_FIELD} states no source (a citation or a note)")
        return cls(core=str(data["core"]), **text)


def pass_time_block(core: str, clock_hz: float, citation: str) -> Dict[str, Dict[str, Any]]:
    """A run's named override block (``resolve.merge_override_blocks``): the core's law and its clock."""
    return {PASS_TIME_FIELD: {"core": core, "citation": citation},
            DEVICE_CYCLE: {"nominal": 1e9 / float(clock_hz), "unit": "ns", "evidence_kind": "derived",
                           "citation": citation, "derivation": f"one cycle of the {float(clock_hz) / 1e6:g} MHz clock",
                           "note": "the clock of the sequencer and the core"}}
