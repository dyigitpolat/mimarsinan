"""Grouped convolutions on cores: a dense kernel whose blocks outside the groups are zero, several groups per core.

A convolution of g groups is the dense convolution of the same shape with zero weights between an output and the input
channels of every other group. The perceptron holds the compact kernel (each output's own group, the module's own
weights), so its forward, its weight grid and its MAC count are the module's. The mapping cuts the dense kernel into
tiles of consecutive groups that fit one core's rows and outputs. Each tile is one weight bank with its zero blocks,
and every output position's core reads the channels of its own groups alone. A group larger than a core keeps a tile of
its own, fused and split as any other kernel is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.mappers.scale_propagation import first_source_scale, perceptron_source_out_scale
from mimarsinan.mapping.platform.mapping_structure import compute_core_input_count
from mimarsinan.transformations.perceptron.position_fold import holds_positions

_PRUNE_MASKS = ("prune_mask", "prune_bias_mask")


class GroupedConvolutionError(ToolchainRefusal, ValueError):
    """A grouped convolution the core lowering cannot hold exactly; the message names the layer and why."""


@dataclass(frozen=True)
class KernelTile:
    """One weight bank of a kernel: the outputs it holds and the patch rows it reads (None: the whole patch)."""

    outputs: Tuple[int, int]
    rows: Optional[Tuple[int, int]] = None

    def sources(self, patch: Any) -> Any:
        return patch if self.rows is None else patch[self.rows[0]:self.rows[1]]


def refuse_unmappable(mapper: Any) -> None:
    """What the compact kernel's cores cannot hold: a fold per position, and pruning, whose masks name dense rows."""
    perceptron = mapper.perceptron
    if holds_positions(perceptron):
        raise GroupedConvolutionError(f"{mapper.name}: a grouped convolution holds one fold for every output position")
    if any(getattr(perceptron.layer, name, None) is not None for name in _PRUNE_MASKS):
        raise GroupedConvolutionError(f"{mapper.name}: pruning masks name the rows of a dense kernel, and a grouped "
                                      "convolution on cores holds each group's own rows: refused together")


def refuse_one_patch(mapper: Any) -> None:
    """A reader that folds one patch for every output (an event-serial core, a gauge or a shift per input) cannot read
    a grouped convolution, whose outputs read a patch per group."""
    if int(mapper.groups) > 1:
        raise GroupedConvolutionError(f"{mapper.name}: a grouped convolution reads a patch per group, and this reader "
                                      "folds one patch for every output")


def group_tiles(mapper: Any, ir_mapping: Any, *, has_bias: bool, bias_rows: int) -> List[Tuple[int, int]]:
    """``[first, end)`` groups per tile: as many consecutive groups as one core's rows and outputs hold, at least one."""
    groups = int(mapper.groups)
    outputs, rows = mapper.out_channels // groups, int(mapper.perceptron.layer.weight.shape[1])
    held = groups
    widths = [int(n) for n in (ir_mapping.max_neurons, mapper.max_neurons) if n is not None]
    if widths:
        held = min(held, min(widths) // outputs)
    if ir_mapping.max_axons is not None:
        always_on = compute_core_input_count(0, has_bias, ir_mapping.hardware_bias, bias_rows)
        held = min(held, (int(ir_mapping.max_axons) - always_on) // rows)
    held = max(held, 1)
    return [(g, min(g + held, groups)) for g in range(0, groups, held)]


def dense_tile(weight: Any, first: int, end: int, groups: int) -> torch.Tensor:
    """The kernel of groups ``[first, end)`` over their own channels, ``(outputs, rows)``: the compact blocks on the
    diagonal, zeros elsewhere."""
    outputs, rows = int(weight.shape[0]) // groups, int(weight.shape[1])
    count = end - first
    tile = weight.new_zeros((count * outputs, count * rows))
    for k in range(count):
        tile[k * outputs:(k + 1) * outputs, k * rows:(k + 1) * rows] = weight[(first + k) * outputs:(first + k + 1) * outputs]
    return tile


def grouped_banks(mapper: Any, ir_mapping: Any, weight: Any, bias: Any, **scales: Any) -> List[Tuple[KernelTile, Any, Any]]:
    """``(tile, weights, biases)`` per bank of a grouped kernel, in output order. A tile one group fills alone may be
    wider than the chip: the declared cut of wide layers (``kernel_parts``) then splits its outputs."""
    refuse_unmappable(mapper)
    groups, rows = int(mapper.groups), int(weight.shape[1])
    outputs = int(weight.shape[0]) // groups
    bias_rows = ir_mapping.param_encoded_bias_rows(scales.get("bias_scale"), scales.get("parameter_scale"), name=mapper.name)
    banks = []
    for first, end in group_tiles(mapper, ir_mapping, has_bias=bias is not None, bias_rows=bias_rows):
        block, at = dense_tile(weight, first, end, groups), first * outputs
        held = None if bias is None else bias[at:end * outputs]
        for start, stop in ir_mapping.kernel_parts(block, held, name=mapper.name, **scales):
            banks.append((KernelTile((at + start, at + stop), (first * rows, end * rows)), block[start:stop],
                          None if held is None else held[start:stop]))
    return banks


def grouped_source_scale(mapper: Any, deps: Any, out_scales: Any) -> torch.Tensor:
    """The source gauge of a grouped convolution: one value over its input (each output reads its own channels, so one
    row of the compact kernel stands for several of them); a gauge per channel is refused by name."""
    perceptron = mapper.perceptron
    source = first_source_scale(deps, out_scales)
    if source is not None:
        flat = torch.as_tensor(source).detach().reshape(-1)
        if not bool(torch.all(flat == flat[0])):
            raise GroupedConvolutionError(f"{mapper.name}: a grouped convolution on cores reads one gauge over its input, "
                                          "and its source emits one per channel")
        perceptron.per_input_scales = torch.full((int(perceptron.input_features),), float(flat[0]), dtype=torch.float32,
                                                 device=perceptron.layer.weight.device)
    return perceptron_source_out_scale(perceptron)
