"""The errors of written cells: one draw per write event, on a dyadic grid.

A draw is keyed by what is written, never by the pass that reads it. ``WRITE`` keys it by the write event: deployment,
load, loading stage, loaded core and tile. The load is the batch number, or 0 for a tile that no batch writes again.
``KERNEL`` keys it by kernel cell: deployment, batch, layer and the lowest position that reads the written copy. Two
plans that share written copies alike then hold equal errors at every use, however their tiles are cut.

Every draw is made on the CPU and moved to the execution device, so one key gives one error on every device (PyTorch's
CPU generator gives equal values from AVX2 on, and others on a CPU without AVX2). An earlier version drew on the
execution device: readings it made on a GPU hold other errors than this one, readings it made on the CPU the same.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Hashable, List, Optional, Tuple

import numpy as np
import torch

from mimarsinan.chip_simulation.array_run.program.array_program import ArrayProgram
from mimarsinan.chip_simulation.array_run.refusals import ArrayProgramError
from mimarsinan.chip_simulation.array_run.sharing import sharing_relation
from mimarsinan.chip_simulation.array_run.program.tiles import WrittenTile
from mimarsinan.mapping.platform.cell_error import CellErrorLaw

WRITE, KERNEL = "write", "kernel"
DRAW_KEYS = (WRITE, KERNEL)


def stream_seed(*key: Any) -> int:
    """A 63-bit seed of a draw's key."""
    return int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), "big") >> 1


class WriteErrors:
    """The errors a program's cells hold, in weight code units, rounded to ``2^-fraction_bits``."""

    def __init__(self, program: ArrayProgram, law: CellErrorLaw, *, device: torch.device, keyed_by: str = WRITE,
                 fraction_bits: int = 6, exact_layers: frozenset = frozenset()) -> None:
        if keyed_by not in DRAW_KEYS:
            raise ArrayProgramError(f"draws are keyed by one of {list(DRAW_KEYS)}, not {keyed_by!r}")
        noisy_bias = sorted(map(str, program.bias_row_layers - exact_layers))
        if noisy_bias:
            raise ArrayProgramError(f"layers {noisy_bias[:4]} store their bias in always-on rows, whose drive the "
                                    "packed program does not carry: their write error is not modelled")
        self.program, self.law, self.device = program, law, device
        self.keyed_by, self.fraction_bits, self.exact_layers = keyed_by, int(fraction_bits), exact_layers
        self._std: Dict[Tuple[Hashable, bool], torch.Tensor] = {}
        self._representative: List[np.ndarray] = sharing_relation(program)[1] if keyed_by == KERNEL else []
        self._held: Dict[tuple, torch.Tensor] = {}
        #: Every tile write whose errors were drawn: (deployment, load, write event).
        self.writes: set = set()

    def forget(self) -> None:
        """Drop the kernel draws held for reuse between the tiles of one layer."""
        self._held.clear()

    def _normal(self, shape: Tuple[int, ...], *key: Any) -> torch.Tensor:
        generator = torch.Generator()
        generator.manual_seed(stream_seed(*key))
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(self.device)

    def _std_table(self, tile: WrittenTile) -> torch.Tensor:
        """The std of every code of the tile's layer, indexed by code + the layer's largest."""
        key = (tile.layer, tile.stationary)
        if key not in self._std:
            top = int(self.program.layer_max[tile.layer])
            std = self.law.std_of_codes(np.arange(-top, top + 1), max(top, 1), rewritten=not tile.stationary)
            self._std[key] = torch.as_tensor(std, dtype=torch.float64, device=self.device)
        return self._std[key]

    def _rounded(self, normal: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        grid = 2.0 ** self.fraction_bits  # a power of two: scaling by it is exact
        return torch.round(normal.double() * std * grid) / grid

    def of_tile(self, index: int, codes: torch.Tensor, *, deployment: int, batch: int) -> Optional[torch.Tensor]:
        """The errors (fp64) of tile ``index`` whose weights are ``codes``; None where its cells are exact."""
        tile = self.program.tiles[index]
        if tile.layer in self.exact_layers:
            return None
        load = 0 if tile.stationary else int(batch)
        self.writes.add((deployment, load, tile.event))
        std = self._std_table(tile)[codes.long() + int(self.program.layer_max[tile.layer])]
        if self.keyed_by == WRITE:
            return self._rounded(self._normal(tuple(codes.shape), WRITE, deployment, load, tile.event), std)
        normal = torch.empty(tuple(codes.shape), device=self.device)
        rows = torch.as_tensor(tile.rows, device=self.device)
        if len(np.unique(tile.rows)) != len(tile.rows):
            raise ArrayProgramError(f"layer {tile.layer} stores a kernel row twice (split by sign): its draws are "
                                    "keyed by write event only")
        representative = self._representative[index]
        for r in np.unique(representative):
            key = (KERNEL, deployment, int(batch), tile.layer, int(r))
            if key not in self._held:
                self._held[key] = self._normal(self.program.layer_shape[tile.layer], *key)
            at = np.flatnonzero(representative == r)
            columns = torch.as_tensor(tile.columns[at], device=self.device)
            normal[:, torch.as_tensor(at, device=self.device)] = self._held[key][rows][:, columns]
        return self._rounded(normal, std)

    def of_idle_cells(self, index: int, axon_offset: int, axons: int, *, deployment: int, batch: int) -> torch.Tensor:
        """The errors of the unused cells where another tile's rows cross tile ``index``'s columns: weight 0."""
        tile = self.program.tiles[index]
        if self.keyed_by == KERNEL:
            raise ArrayProgramError("idle cells belong to no kernel: count them with draws keyed by write event")
        if tile.layer in self.exact_layers:
            return torch.zeros((axons, len(tile.columns)), dtype=torch.float64, device=self.device)
        load = 0 if tile.stationary else int(batch)
        normal = self._normal((axons, len(tile.columns)), WRITE, deployment, load, tile.event, "idle", axon_offset)
        return self._rounded(normal, self._std_table(tile)[int(self.program.layer_max[tile.layer])])
