"""The chip's mapping verdict for the deployability mode: the toolchain's estimate path on a declared chip.

Filled in for the deployability mode (Mode A); until then a chip description is refused by name.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch.nn as nn

from mimarsinan.certification.repair.targets import RepairTarget


def chip_verdict(model: nn.Module, target: RepairTarget, chip: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    raise NotImplementedError("the chip gate is not wired yet")


__all__ = ["chip_verdict"]
