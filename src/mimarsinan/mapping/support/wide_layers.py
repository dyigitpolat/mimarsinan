"""A layer too wide for the chip, cut along its outputs into parts that may run in different passes.

A declared cost-only decision of the mapping walk (``split_wide_layers``). A shared kernel (a convolution's) maps to one
soft core per position, whole fan-in and every output channel. A core wider than the chip's cores is split over several
of them, but inside one pass, so a kernel that needs more cores than the chip holds was refused. Declared, such a kernel
is cut into parts of at most one core's outputs, each a bank of its own read by every position, the tiling a linear
layer already has. The pass planner then places the parts of one position in as many passes as they need, with a copy
per position or with one copy that serves the positions in turn.

A part reads the whole fan-in, the same layer record (threshold, scales, readout range) and the same start step, so by
the lemma on neuron split and output tiling every output keeps its value, and each conversion sums the same inputs. The
rule reads the declared cores alone, so the shape-only walk and the weight-attaching mapping cut alike. A kernel that
one pass holds is never cut. A layer one of whose outputs alone needs more cores than the chip has stays refused: no cut
along the outputs shortens its fan-in.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping, Optional, Tuple

from mimarsinan.mapping.lanes.declaration import ADD, lanes_executed
from mimarsinan.mapping.layout.layout_packer import pack_layout
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec, core_types_from_declaration
from mimarsinan.mapping.platform.platform_constraints import resolve_platform_mapping_params
from mimarsinan.mapping.support.plan_declarations import (
    CORE_TYPE_RULE_KEY, SPLIT_WIDE_LAYERS_KEY, refuse_wide_layer_split)

#: One declared core type: axons, neurons, count and the soft-core roles it accepts.
CoreType = Tuple[int, int, int, Optional[frozenset]]


@dataclass(frozen=True)
class WideLayerSplit:
    """The cut on one declared chip: ``width`` outputs per part, and what one pass of the chip holds."""

    core_types: Tuple[CoreType, ...]
    width: int
    rows_per_input: int = 1
    allow_coalescing: bool = False
    allow_neuron_splitting: bool = False
    #: The chip fuses residual adds: an accumulator core takes one operand row per output beside its fan-in.
    fused_adds: bool = False

    @classmethod
    def of(cls, platform: Mapping[str, Any]) -> Optional["WideLayerSplit"]:
        """The declared cut of ``platform`` (a resolved platform or a wizard body), None undeclared or false."""
        refuse_wide_layer_split(platform.get(SPLIT_WIDE_LAYERS_KEY), platform.get("allow_scheduling"),
                                platform.get(CORE_TYPE_RULE_KEY))
        cores = platform.get("cores") or platform.get("core_types")
        if not platform.get(SPLIT_WIDE_LAYERS_KEY) or not cores:
            return None
        geometry = resolve_platform_mapping_params(list(cores),
                                                   allow_coalescing=bool(platform.get("allow_coalescing", False)))
        lanes = lanes_executed(platform)
        return cls(
            core_types=tuple((t.max_axons, t.max_neurons, t.count, t.accepted_roles)
                             for t in core_types_from_declaration(cores)),
            width=geometry.effective_max_neurons, rows_per_input=geometry.rows_per_input,
            allow_coalescing=geometry.allow_coalescing,
            allow_neuron_splitting=bool(platform.get("allow_neuron_splitting", False)),
            fused_adds=lanes is not None and lanes.declares(ADD))

    def holds(self, rows: int, outputs: int) -> bool:
        """Whether one pass holds a core of ``rows`` logical rows and ``outputs`` columns, at the most physical rows it
        may take: the packer's own verdict on the core alone."""
        axons = int(rows) * self.rows_per_input + (int(outputs) if self.fused_adds else 0)
        return _packs_alone(self.core_types, axons, int(outputs), self.allow_coalescing, self.allow_neuron_splitting)

    def parts(self, rows: int, outputs: int) -> Tuple[Tuple[int, int], ...]:
        """The output ranges a kernel of ``rows`` x ``outputs`` maps to: the whole kernel where one pass holds it, or
        where no pass holds even one part."""
        if int(outputs) <= self.width or self.holds(rows, outputs) or not self.holds(rows, self.width):
            return ((0, int(outputs)),)
        return tuple((start, min(start + self.width, int(outputs))) for start in range(0, int(outputs), self.width))


@lru_cache(maxsize=4096)
def _packs_alone(core_types: Tuple[CoreType, ...], axons: int, outputs: int, coalescing: bool, splitting: bool) -> bool:
    pool = [LayoutHardCoreType(a, n, count, accepted_roles=roles) for a, n, count, roles in core_types]
    return bool(pack_layout(softcores=[LayoutSoftCoreSpec(input_count=axons, output_count=outputs)], core_types=pool,
                            allow_neuron_splitting=splitting, allow_coalescing=coalescing).feasible)
