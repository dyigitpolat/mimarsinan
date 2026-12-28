"""The value grid behind a host operation: training rounds the operation's output, so the host rounds it too."""

from __future__ import annotations

import torch
import torch.nn as nn

from mimarsinan.models.nn.activations.value_quantizer import ValueGridQuantizer


def rounded_output(quantizer: ValueGridQuantizer, value: torch.Tensor) -> torch.Tensor:
    """``value`` on the quantizer's grid: forward exactly the grid's value, backward straight through."""
    snapped = quantizer.grid.snap(value)
    return snapped if not value.requires_grad else snapped.detach() + (value - value.detach())


class GriddedHostOp(nn.Module):
    """A host operation as the deployed program holds it where training rounds its output: its payload, then the grid,
    one host kernel. ``output_index``: the payload's output that carries the value (selected here, before the grid)."""

    def __init__(self, module: nn.Module, quantizer: ValueGridQuantizer, output_index: "int | None" = None) -> None:
        super().__init__()
        self.module, self.quantizer, self.output_index = module, quantizer, output_index
        label = getattr(module, "display_name", None)
        self.display_name = f"{label if isinstance(label, str) else type(module).__name__} + Grid"

    def forward(self, *inputs: torch.Tensor, **kwargs) -> torch.Tensor:
        out = self.module(*inputs, **kwargs)
        return rounded_output(self.quantizer, out if self.output_index is None else out[self.output_index])
