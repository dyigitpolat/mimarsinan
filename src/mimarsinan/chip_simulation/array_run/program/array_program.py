"""A deployed integer value program flattened for a batched array executor: its data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, List, Optional, Tuple

import numpy as np

from mimarsinan.chip_simulation.array_run.program.columns import CodeColumns, EntryRead
from mimarsinan.chip_simulation.array_run.program.tiles import LAYER, WrittenTile
from mimarsinan.mapping.ir import IRSource

#: The program's input as a node.
RAW_INPUT = -2


@dataclass(frozen=True)
class TileRead:
    """One read of a written tile by one position."""

    level: int
    tile: int
    node: int
    #: The code column of each row of the tile (a fused operand's row and an always-on row read column 0).
    inputs: np.ndarray
    #: The code column of each output column's fused operand (column 0: none).
    operands: np.ndarray
    #: The first of its output columns.
    outputs: int
    law: Any
    #: The code columns of every row of the core, where another tile shares it.
    core_inputs: Optional[np.ndarray] = None


@dataclass(frozen=True)
class HostStep:
    """One host op, with the nodes it reads."""

    level: int
    op: Any
    nodes: Tuple[int, ...]


@dataclass
class ArrayProgram:
    """The flattened program (``flatten.flatten_program``)."""

    columns: CodeColumns = field(default_factory=CodeColumns)
    blocks: List[np.ndarray] = field(default_factory=list)
    tiles: List[WrittenTile] = field(default_factory=list)
    reads: List[TileRead] = field(default_factory=list)
    entries: List[EntryRead] = field(default_factory=list)
    hosts: List[HostStep] = field(default_factory=list)
    #: Code columns of every chip-computed node; a host op's node is absent.
    nodes: Dict[int, np.ndarray] = field(default_factory=dict)
    outputs: Tuple[IRSource, ...] = ()
    #: Per layer, its largest |weight code| and its kernel's (rows, columns).
    layer_max: Dict[Hashable, float] = field(default_factory=dict)
    layer_shape: Dict[Hashable, Tuple[int, int]] = field(default_factory=dict)
    #: Layers with an always-on row, whose cells hold a bias the law carries.
    bias_row_layers: frozenset = frozenset()
    passes: int = 0
    writing_passes: int = 0

    def drawn_tiles(self) -> Tuple[int, int]:
        """(written tiles that a shared kernel holds, written tiles of their own): the draws of one batch."""
        banked = sum(t.banked for t in self.tiles)
        return banked, len(self.tiles) - banked

    def reduction_layers(self) -> frozenset:
        """The layers no network layer owns: the reductions a chip computes on its own cores (a pool's or a partial
        sum's), whose cells hold no trained weight."""
        return frozenset(tile.layer for tile in self.tiles if tile.layer[0] != LAYER)

    def reads_offset_inputs(self) -> bool:
        """Whether a row of any tile reads a grid whose value 0 is not code 0: only then does the input drive matter."""
        zero = self.columns.zero_codes()
        return any(bool(zero[read.inputs].any()) for read in self.reads)
