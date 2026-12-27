"""Which positions of a layer read the same written copy, and when two plans can be compared under write error.

A use is one kernel column computed at one position. Two uses are equivalent when they read the same written cells. The
expected accuracy under write error is a property of this relation. Plans with one written copy of each kernel agree
with each other, and so do plans with one copy per position, but not across the two groups.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Hashable, List, Mapping, Optional, Tuple

import numpy as np

from mimarsinan.chip_simulation.array_run.program.array_program import ArrayProgram
from mimarsinan.chip_simulation.array_run.conversion import conversion_groups
from mimarsinan.chip_simulation.array_run.refusals import PlanComparisonError


@dataclass(frozen=True)
class LayerSharing:
    """The uses of one layer in (column, position) order: per use its column and the lowest position that reads the
    same written copy."""

    column: np.ndarray
    representative: np.ndarray

    def same(self, other: "LayerSharing") -> bool:
        return np.array_equal(self.column, other.column) and np.array_equal(self.representative, other.representative)

    @property
    def copies(self) -> Tuple[int, int]:
        """The fewest and the most written copies of a kernel column."""
        starts = np.flatnonzero(np.r_[True, self.column[1:] != self.column[:-1]])
        counts = [len(np.unique(part)) for part in np.split(self.representative, starts[1:])]
        return min(counts), max(counts)


def sharing_relation(program: ArrayProgram) -> Tuple[Dict[Hashable, LayerSharing], List[np.ndarray]]:
    """The relation per layer, and per tile the representative of each of its columns."""
    by_layer: Dict[Hashable, List[int]] = {}
    for index, tile in enumerate(program.tiles):
        by_layer.setdefault(tile.layer, []).append(index)
    relation: Dict[Hashable, LayerSharing] = {}
    per_tile: List[np.ndarray] = [np.zeros(0, dtype=np.int64)] * len(program.tiles)
    for layer, members in by_layer.items():
        tiles = [program.tiles[i] for i in members]
        column = np.concatenate([np.tile(t.columns, len(t.readers)) for t in tiles])
        node = np.concatenate([np.repeat(np.asarray(t.readers, dtype=np.int64), len(t.columns)) for t in tiles])
        owner = np.concatenate([np.full(len(t.columns) * len(t.readers), k) for k, t in enumerate(tiles)])
        order = np.lexsort((node, column))
        column, owner = column[order], owner[order]
        starts = np.flatnonzero(np.r_[True, column[1:] != column[:-1]])
        position = np.arange(len(column)) - np.repeat(starts, np.diff(np.r_[starts, len(column)]))
        lowest = np.full((len(tiles), int(column.max()) + 1), len(column), dtype=np.int64)
        np.minimum.at(lowest, (owner, column), position)
        relation[layer] = LayerSharing(column, lowest[owner, column])
        for k, index in enumerate(members):
            per_tile[index] = lowest[k, tiles[k].columns]
    return relation, per_tile


def _kernel_groups(program: ArrayProgram, rows_per_conversion: Optional[int]) -> Dict[Hashable, np.ndarray]:
    """Per layer, the first kernel row of the conversion group of every (kernel row, column); -1 where no tile is."""
    out = {layer: np.full(shape, -1, dtype=np.int64) for layer, shape in program.layer_shape.items()}
    for tile in program.tiles:
        groups = conversion_groups(tile, rows_per_conversion)
        first = {int(g): int(tile.rows[groups == g].min()) for g in np.unique(groups)}
        label = np.array([first[int(g)] for g in groups], dtype=np.int64)
        held = out[tile.layer][np.ix_(tile.rows, tile.columns)]
        want = np.broadcast_to(label[:, None], held.shape)
        if ((held >= 0) & (held != want)).any():
            raise PlanComparisonError(f"two tiles of layer {tile.layer} group its inputs into conversions differently")
        out[tile.layer][np.ix_(tile.rows, tile.columns)] = want
    return out


def require_comparable(first: ArrayProgram, second: ArrayProgram, *, rows_per_conversion: Optional[int] = None,
                       exact_layers: frozenset = frozenset()) -> None:
    """Refuse two plans whose outputs under write error follow different laws: another sharing of written copies or
    other conversion groups in a layer, or a layer that only one of them stores (unless its cells are exact)."""
    mine, theirs = sharing_relation(first)[0], sharing_relation(second)[0]
    lone = sorted(map(str, (set(mine) ^ set(theirs)) - exact_layers))
    if lone:
        raise PlanComparisonError(f"only one of the two plans stores layers {lone[:4]}: their cells must be exact")
    both = [layer for layer in mine if layer in theirs and layer not in exact_layers]
    differing = [layer for layer in both if not mine[layer].same(theirs[layer])]
    if differing:
        layer = differing[0]
        raise PlanComparisonError(
            f"the plans share written copies differently in {len(differing)} of {len(both)} layers (layer {layer}: "
            f"{_copies(mine[layer])} against {_copies(theirs[layer])} written copies per kernel column); under write "
            "error their accuracies are not comparable")
    groups = [_kernel_groups(p, rows_per_conversion) for p in (first, second)]
    for layer in both:
        if not np.array_equal(groups[0][layer], groups[1][layer]):
            raise PlanComparisonError(f"the plans group the inputs of layer {layer} into conversions differently")


def _copies(sharing: LayerSharing) -> str:
    low, high = sharing.copies
    return str(low) if low == high else f"{low} to {high}"


def written_copies(relation: Mapping[Hashable, LayerSharing]) -> Dict[Hashable, Tuple[int, int]]:
    """Per layer, the fewest and the most written copies of a kernel column."""
    return {layer: sharing.copies for layer, sharing in relation.items()}


@dataclass(frozen=True)
class SharedReads:
    """The loaded cores on which several tiles are read in one step, and the most tiles read together."""

    cores: int
    most_tiles: int


def tiles_read_together(program: ArrayProgram) -> SharedReads:
    """Where the unused cells of a core can add error: cores that hold several tiles with live inputs in one read."""
    shared, most = set(), 1
    for read in program.reads:
        tile = program.tiles[read.tile]
        if read.core_inputs is None:
            continue
        live = 1 + sum(bool((read.core_inputs[offset: offset + axons] != 0).any()) for offset, axons in tile.neighbours)
        if live > 1:
            shared.add(tile.event[:2])
            most = max(most, live)
    return SharedReads(len(shared), most)
