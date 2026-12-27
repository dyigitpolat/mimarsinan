"""Vehicles of the cut of wide layers: a residual lane network (lanes L and E on chip) whose widest kernels need more
cores than a small chip has, mapped whole on a chip that holds one copy per position in one pass (the reference) and cut
on the small chip, and the two planes' platforms of either."""

from __future__ import annotations

import functools
from typing import Any, Dict, Optional

import torch

from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
from mimarsinan.mapping.support.wide_layers import WideLayerSplit
from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline

from unit.chip_simulation.value_run.integer_programs import residual_block_net
from unit.mapping.lanes.lane_planes import ir_geometry, plane_platform
from unit.mapping.lanes.lane_programs import build_lane_program, lane_platform

SHAPE, CLASSES = (3, 8, 8), 10
PASSES = 1 << 16
#: Kernels of 144 rows x 16 outputs on 48 x 8 cores: 6 cores, and 8 with the operand rows of a fused add.
SMALL = dict(axons=48, neurons=8, count=6)
KEY = "split_wide_layers"


def platform(classes, *, count: int, axons: int, neurons: int, split: Optional[bool] = None, **keys) -> Dict[str, Any]:
    out = plane_platform(classes, axons=axons, neurons=neurons, count=count, passes=PASSES, coalescing=True,
                         hardware_bias=True)
    out.update(keys)
    if split is not None:
        out[KEY] = split
    return out


@functools.lru_cache(maxsize=None)
def _mapped(classes: tuple, max_axons: int, max_neurons: int, wide_layers: Optional[WideLayerSplit]):
    return build_lane_program(residual_block_net(), SHAPE, num_classes=CLASSES,
                              platform=lane_platform(classes, cores=[{"max_axons": max_axons, "max_neurons": max_neurons,
                                                                      "count": 1, "has_bias": True}]),
                              max_axons=max_axons, max_neurons=max_neurons, hardware_bias=True, allow_coalescing=True,
                              wide_layers=wide_layers)


def program(chip: Dict[str, Any]):
    """The network's IR as Soft Core Mapping maps it on ``chip``: the declared cut included."""
    ir = ir_geometry(chip)
    return _mapped(tuple(chip["onchip_arithmetic"]["classes"]), ir["max_axons"], ir["max_neurons"],
                   WideLayerSplit.of(chip))


def build(chip: Dict[str, Any], prog=None):
    return build_hybrid_mapping_for_pipeline((program(chip) if prog is None else prog).ir, chip)


def neural(hybrid) -> list:
    return [s for s in hybrid.stages if s.kind == "neural"]


def value(hybrid, x) -> torch.Tensor:
    with torch.no_grad():
        return ValueHybridCoreFlow(hybrid, dtype=torch.float64, device="cpu")(x.double())


def part_columns(ir) -> Dict[int, set]:
    """Per perceptron, the output ranges its cores hold."""
    out: Dict[int, set] = {}
    for core in ir.get_neural_cores():
        if core.perceptron_index is not None and core.perceptron_output_slice is not None:
            out.setdefault(int(core.perceptron_index), set()).add(tuple(int(v) for v in core.perceptron_output_slice))
    return out
