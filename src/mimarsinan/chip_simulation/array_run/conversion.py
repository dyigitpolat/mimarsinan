"""The converter of each core: which rows one conversion sums, and its step.

A core converts the sum of its own rows before the partial sums of a split fan-in are added. The rows of a tile fall
into conversion groups: the rows on one physical core, or, where ``rows_per_conversion`` is declared, each run of that
many rows. The groups are a computation parameter. Core count, neurons per core, placement and passes keep them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Hashable, Mapping, Optional, Tuple

import numpy as np

from mimarsinan.chip_simulation.array_run.refusals import ArrayProgramError
from mimarsinan.chip_simulation.array_run.program.tiles import WrittenTile
from mimarsinan.mapping.export.law_rules import MAX_SHIFT
from mimarsinan.mapping.platform.cell_error import CODE_DRIVE
from mimarsinan.models.nn.activations.integer_law import FP64_EXACT_BOUND, grid_levels


def conversion_groups(tile: WrittenTile, rows_per_conversion: Optional[int]) -> np.ndarray:
    """The conversion group of each row of a tile, numbered from its first row."""
    physical = tile.physical - (tile.physical[0] if len(tile.physical) else 0)
    if rows_per_conversion is None:
        return physical
    groups = np.arange(len(physical)) // int(rows_per_conversion)
    if any(len(np.unique(physical[groups == g])) > 1 for g in np.unique(groups)):
        raise ArrayProgramError(f"a conversion of {rows_per_conversion} rows would span two physical cores: the core "
                                "rows must be a multiple of the rows per conversion")
    return groups


@dataclass(frozen=True)
class ConverterRanges:
    """Per layer, the largest |partial sum| of each conversion group (rows) and kernel column (columns)."""

    rows_per_conversion: Optional[int]
    largest: Mapping[Hashable, np.ndarray]
    #: How the inputs of the summed rows were driven (``ArrayExecutor``).
    input_drive: str = CODE_DRIVE


@dataclass(frozen=True)
class Converter:
    """A converter of ``bits``: ``2^t clamp(rnd(sum / 2^t), -L, L)``, with the finest step that spans the calibrated
    range of its kernel column and group."""

    bits: int
    ranges: ConverterRanges

    @property
    def rows_per_conversion(self) -> Optional[int]:
        return self.ranges.rows_per_conversion

    def steps(self, tile: WrittenTile, groups: int) -> Tuple[np.ndarray, int]:
        """(groups, columns) the step exponent t of every conversion of a tile, and the converter's levels L."""
        levels, largest = grid_levels(self.bits), self.ranges.largest.get(tile.layer)
        if largest is None or largest.shape[0] < groups or largest.shape[1] <= int(tile.columns.max()):
            raise ArrayProgramError(f"the converter ranges hold no range for layer {tile.layer}: calibrate them on a "
                                    "plan with the same conversion groups")
        need = np.ceil(largest[:groups][:, tile.columns])
        return np.searchsorted(np.ldexp(float(levels), np.arange(MAX_SHIFT)), need).astype(np.int64), levels


#: The levels of an exact converter: beyond every sum the executor admits.
EXACT_LEVELS = FP64_EXACT_BOUND


class RangeRecorder:
    """Collects ``ConverterRanges`` from the partial sums of a calibration run."""

    def __init__(self, rows_per_conversion: Optional[int], input_drive: str) -> None:
        self.rows_per_conversion, self.input_drive = rows_per_conversion, input_drive
        self._largest: Dict[Hashable, np.ndarray] = {}

    def record(self, tile: WrittenTile, kernel_columns: int, largest: np.ndarray) -> None:
        """``largest``: (groups, columns) of the tile."""
        held = self._largest.get(tile.layer, np.zeros((0, kernel_columns)))
        if len(held) < len(largest):
            held = np.concatenate([held, np.zeros((len(largest) - len(held), kernel_columns))])
        held[: len(largest), tile.columns] = np.maximum(held[: len(largest), tile.columns], largest)
        self._largest[tile.layer] = held

    def ranges(self) -> ConverterRanges:
        return ConverterRanges(self.rows_per_conversion, dict(self._largest), self.input_drive)

