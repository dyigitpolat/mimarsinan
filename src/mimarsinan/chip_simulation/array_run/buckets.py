"""Tile reads of one shape and level, laid out as one batched product."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from mimarsinan.chip_simulation.array_run.program.array_program import ArrayProgram, TileRead
from mimarsinan.chip_simulation.array_run.conversion import conversion_groups
from mimarsinan.chip_simulation.array_run.refusals import ArrayProgramError
from mimarsinan.chip_simulation.array_run.program.tiles import WrittenTile

#: How the unused cells of a core with several tiles are read: they add no error, or the error of an unused cell.
IDLE_EXCLUDED, IDLE_COUNTED = "excluded", "counted"
IDLE_CELLS = (IDLE_EXCLUDED, IDLE_COUNTED)
_LAW_FIELDS = ("m0", "bias", "lo", "hi")
_EXPONENTS = ("shift", "adc_shift")


@dataclass
class Bucket:
    """``T`` tiles of one shape, each read by ``P`` positions; the rows laid out as ``G`` conversions of ``W`` rows."""

    level: int
    tiles: Tuple[int, ...]
    #: (T, P, G, W): the code column of every row; column 0 where a conversion has fewer rows.
    inputs: torch.Tensor
    #: (T, P, N): each output column's operand and output code columns.
    operands: torch.Tensor
    outputs: torch.Tensor
    #: Per law field, (T, P, N) in fp64 (the exponents in int64).
    law: Dict[str, torch.Tensor]
    #: The slot (group * W + place) of every row of a tile, the idle rows after its own.
    slots: torch.Tensor
    groups: int
    width: int
    #: Per tile, the idle rows after its own: (axon offset, axons, which of them are laid out).
    idle: Tuple[Tuple[Tuple[int, int, np.ndarray], ...], ...]
    largest_input: float
    has_operands: bool
    #: Whether the stamped law's own converter is narrower than the sums it reads.
    narrow_law: bool


def _idle_rows(tile: WrittenTile) -> Tuple[List[Tuple[int, int, np.ndarray]], np.ndarray]:
    """The rows of other tiles on the physical cores that hold this tile's rows, and the physical core of each."""
    own = np.unique(tile.physical)
    rows, physical = [], []
    for offset, axons in tile.neighbours:
        on = tile.core_physical[offset: offset + axons]
        keep = np.flatnonzero(np.isin(on, own))
        if len(keep):
            rows.append((offset, axons, keep))
            physical.append(on[keep])
    return rows, np.concatenate(physical) if physical else np.zeros(0, dtype=np.int64)


def _narrow(program: ArrayProgram, tile: WrittenTile, law, largest: float) -> bool:
    bound = np.abs(program.blocks[tile.block].astype(np.int64)).sum(axis=0) * largest
    return bool(((law.adc_shift > 0) | (law.adc_levels < bound)).any())


def build_buckets(program: ArrayProgram, *, device: torch.device, rows_per_conversion: Optional[int],
                  idle_cells: str) -> List[Bucket]:
    """Every tile read of the program in level order (module docstring)."""
    if idle_cells not in IDLE_CELLS:
        raise ArrayProgramError(f"idle cells are one of {list(IDLE_CELLS)}, not {idle_cells!r}")
    by_tile: Dict[Tuple[int, int], List[TileRead]] = {}
    for read in program.reads:
        by_tile.setdefault((read.level, read.tile), []).append(read)
    layouts: Dict[int, tuple] = {}
    shapes: Dict[tuple, List[Tuple[int, List[TileRead]]]] = {}
    for (level, index), reads in by_tile.items():
        tile = program.tiles[index]
        if index not in layouts:
            groups, idle = conversion_groups(tile, rows_per_conversion), []
            if idle_cells == IDLE_COUNTED and tile.neighbours:
                if rows_per_conversion is not None:
                    raise ArrayProgramError("idle cells are counted per core: a declared number of rows per conversion "
                                            "reads part of a core at a time")
                idle, physical = _idle_rows(tile)
                groups = np.concatenate([groups, physical - tile.physical[0]])
            layouts[index] = (groups, tuple(idle))
        groups = layouts[index][0]
        shapes.setdefault((level, len(tile.columns), len(reads), groups.tobytes()), []).append((index, reads))
    return [_bucket(program, level, members, layouts, device)
            for (level, *_), members in sorted(shapes.items(), key=lambda item: item[0][0])]


def _bucket(program: ArrayProgram, level: int, members, layouts, device: torch.device) -> Bucket:
    groups = layouts[members[0][0]][0]
    count = int(groups.max(initial=0)) + 1
    place = np.zeros(len(groups), dtype=np.int64)
    for g in range(count):
        at = np.flatnonzero(groups == g)
        place[at] = np.arange(len(at))
    width = int(place.max(initial=0)) + 1
    slots = groups * width + place
    inputs = np.zeros((len(members), len(members[0][1]), count * width), dtype=np.int64)
    for t, (index, reads) in enumerate(members):
        for p, read in enumerate(reads):
            rows = [read.inputs] + [read.core_inputs[offset: offset + axons][keep]
                                    for offset, axons, keep in layouts[index][1] if read.core_inputs is not None]
            inputs[t, p, slots] = np.concatenate(rows)
    reads = [read for _, rs in members for read in rs]
    shape = (len(members), len(members[0][1]), -1)

    def stacked(name: str) -> torch.Tensor:
        dtype = torch.int64 if name in _EXPONENTS else torch.float64
        return torch.as_tensor(np.stack([getattr(r.law, name) for r in reads]), dtype=dtype, device=device).view(shape)

    law = {name: stacked(name) for name in (*_LAW_FIELDS, *_EXPONENTS, "adc_levels")}
    operands = np.stack([r.operands for r in reads])
    has_operands = bool((operands > 0).any())
    if has_operands:
        law["operand_m"] = stacked("operand_m")
    largest = program.columns.largest_code(np.unique(inputs))
    width_n = len(program.tiles[members[0][0]].columns)
    return Bucket(
        level=level, tiles=tuple(index for index, _ in members),
        inputs=torch.as_tensor(inputs, device=device).view(*shape[:2], count, width),
        operands=torch.as_tensor(operands, device=device).view(shape),
        outputs=torch.as_tensor(np.stack([r.outputs + np.arange(width_n) for r in reads]), device=device).view(shape),
        law=law, slots=torch.as_tensor(slots, device=device), groups=count, width=width,
        idle=tuple(layouts[index][1] for index, _ in members), largest_input=largest, has_operands=has_operands,
        narrow_law=any(_narrow(program, program.tiles[r.tile], r.law, largest) for r in reads))
