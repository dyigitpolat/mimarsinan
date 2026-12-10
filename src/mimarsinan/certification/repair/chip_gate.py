"""The chip's mapping verdict for the deployability mode: not implemented, so a named chip is refused by name."""

from __future__ import annotations

from typing import Any, Dict, NoReturn, Tuple

import torch.nn as nn

NOT_IMPLEMENTED = ("the deployability mode's chip gate is not implemented: no candidate can be checked against a "
                   "chip description yet, so a run that names a chip is refused (the conversion_reach mode needs none)")


class ChipGateNotImplementedError(NotImplementedError):
    """The chip gate has no verdict to give: every caller that names a chip stops here, never with a pass."""


def require_chip_gate() -> NoReturn:
    raise ChipGateNotImplementedError(NOT_IMPLEMENTED)


def chip_verdict(model: nn.Module, target: Any, chip: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    require_chip_gate()


__all__ = ["ChipGateNotImplementedError", "NOT_IMPLEMENTED", "chip_verdict", "require_chip_gate"]
