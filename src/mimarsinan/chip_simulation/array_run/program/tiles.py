"""What a written tile holds: its place on the loaded core and the kernel cells of its layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np

from mimarsinan.chip_simulation.array_run.refusals import ArrayProgramError

#: The kinds of a layer key: a network layer, a weight bank no layer owns, a single core.
LAYER, BANK, NODE = "layer", "bank", "node"
#: A tile's write event: (loading stage, loaded core, axon offset, neuron offset).
WriteEvent = Tuple[int, int, int, int]


@dataclass
class WrittenTile:
    """One tile as one load writes it; every pass of the load's residency chain reads these cells."""

    event: WriteEvent
    #: The layer whose kernel it holds a part of: the same key in every plan of one network.
    layer: Tuple[str, int]
    #: The kernel row and column of each of its rows and columns.
    rows: np.ndarray
    columns: np.ndarray
    #: Index of its weight block in ``ArrayProgram.blocks``.
    block: int
    #: The physical core of every axon row of its hard core (a fused core has several).
    core_physical: np.ndarray
    #: Whether its cells stay written between batches.
    stationary: bool
    #: Whether the kernel is shared by the positions of a layer (a weight bank).
    banked: bool
    #: The (axon offset, axons) of the other tiles on its core. Their input rows also cross this tile's columns.
    neighbours: Tuple[Tuple[int, int], ...] = ()
    #: The nodes that read it, one per position.
    readers: List[int] = field(default_factory=list)

    @property
    def physical(self) -> np.ndarray:
        """The physical core each of its rows lies on."""
        return self.core_physical[self.event[2]: self.event[2] + len(self.rows)]


def layer_key(placement: Mapping[str, Any]) -> Tuple[str, int]:
    """The layer a placed soft core belongs to: its perceptron, else its weight bank, else itself."""
    if placement.get("perceptron_index") is not None:
        return (LAYER, int(placement["perceptron_index"]))
    if placement.get("weight_bank_id") is not None:
        return (BANK, int(placement["weight_bank_id"]))
    return (NODE, int(placement["ir_node_id"]))


def kernel_rows(placement: Mapping[str, Any], block: Any) -> np.ndarray:
    """The kernel row each placed row holds: its row of the payload where pruning compacted it, else in order."""
    if block.keep_rows is not None:
        return np.asarray(block.keep_rows, dtype=np.int64)
    first = int((placement.get("bank_axon_range") or (0,))[0])
    return np.arange(first, first + int(placement["axons"]), dtype=np.int64)


def kernel_columns(placement: Mapping[str, Any]) -> np.ndarray:
    """The output channel of the layer each placed column computes."""
    first = int((placement.get("perceptron_output_slice") or (0,))[0])
    first += int((placement.get("neuron_range_in_original") or (0,))[0])
    return np.arange(first, first + int(placement["neurons"]), dtype=np.int64)


def physical_cores(hard_core: Any) -> np.ndarray:
    """The physical core of every axon row of a hard core: 0 unless several cores are fused for its fan-in."""
    widths = getattr(hard_core, "fused_component_axons", None) or [int(hard_core.axons_per_core)]
    if sum(widths) != int(hard_core.axons_per_core):
        raise ArrayProgramError(f"a fused core of {hard_core.axons_per_core} axons states members {list(widths)}")
    return np.repeat(np.arange(len(widths)), widths)


def block_at(hard_core: Any, axon_offset: int, neuron_offset: int) -> Optional[Any]:
    """The weight placement of ``hard_core`` at an offset (None: it holds none there)."""
    return next((m for m in hard_core.matrix_placements
                 if (m.axon_offset, m.neuron_offset) == (axon_offset, neuron_offset)), None)
