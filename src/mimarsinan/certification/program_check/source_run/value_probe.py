"""The value executor on source names: every core's rows, weights, law, grids and operand cells against the program."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import torch

from mimarsinan.certification.program_check.source_run.probe import ProgramProbe
from mimarsinan.certification.program_check.source_run.reading import CoreReading
from mimarsinan.certification.program_check.view import K_CORE, K_INPUT, K_OFF, K_ON

#: What a stand-in adds to a name to show that the entry snap, or the payload's code read, was applied to it.
SNAPPED, CODED = 0.5, 0.25
LAW_FIELDS = ("m0", "shift", "bias", "lo", "hi", "output_step", "adc_shift", "adc_levels")
LANE_FIELDS = ("operand_m", "output_offset")


def row_grids(reading: CoreReading) -> Tuple[np.ndarray, np.ndarray]:
    """Per axon row of a law core the step and the offset of the grid it reads, by the placement whose rows they are;
    a lane law's operand row by its column's operand grid; no step on a row that reads no value."""
    core, law = reading.view.core, reading.view.core.readout_law
    steps, offsets = np.full(int(core.axons_per_core), np.inf), np.zeros(int(core.axons_per_core))
    lane = hasattr(law, "operand_row")
    for p in reading.view.placements:
        lo, hi = int(p.record["axon_offset"]), int(p.record["axon_offset"]) + int(p.record["axons"])
        steps[lo:hi] = law.input_step[p.neuron_offset]
        if lane:
            offsets[lo:hi] = law.input_offset[p.neuron_offset]
    if lane:
        held = np.asarray(law.operand_row) >= 0
        rows = np.asarray(law.operand_row)[held]
        steps[rows], offsets[rows] = law.operand_step[held], law.operand_offset[held]
    kinds = np.full(len(steps), K_OFF)
    kinds[:len(reading.kinds)] = reading.kinds
    grid = getattr(core, "boundary_grid", None)
    if not lane and grid is not None and grid.armed:
        offsets[kinds == K_INPUT] = grid.entry_offset()
    dead = (kinds == K_OFF) | (kinds == K_ON)
    steps[dead], offsets[dead] = np.inf, 0.0
    return steps, offsets


def _equal(tensor: Optional[torch.Tensor], values: Any) -> bool:
    want = np.asarray(values, dtype=np.float64).reshape(-1)
    if tensor is None:
        return not want.any()
    return bool(np.array_equal(tensor.to(torch.float64).numpy().reshape(-1), want))


class ValueProbe(ProgramProbe):
    """Stands in for ``run_core_law``, the entry snap, the payload codes and the host kernels."""

    def _snapped(self, reading: CoreReading) -> bool:
        grid = getattr(reading.view.core, "boundary_grid", None)
        return grid is not None and bool(grid.armed) and not bool((reading.kinds == K_CORE).any())

    def entry_transform(self, core: int, transform: Any) -> Any:
        reading = self.readings[int(core)]
        want = reading.view.core.boundary_grid if self._snapped(reading) else None
        if getattr(transform, "__self__", None) != want:
            self.fail("kernel_grid", self.where(core), "the entry snap is not the program's boundary grid of this core")
        return None if transform is None else (lambda x: x + SNAPPED)

    def payload(self, block: torch.Tensor, binding: Any) -> torch.Tensor:
        table = self.view.bindings or {}
        if table.get(int(binding.bank_id)) != binding:
            self.fail("payload_cells", self.where(), f"bank {binding.bank_id} is written by another binding than the "
                      "program's")
        return block + CODED

    def _rows(self, reading: CoreReading) -> torch.Tensor:
        want = self.names.values(reading.rows, self.rows)
        if self._snapped(reading):
            want = want + torch.from_numpy(np.where(reading.kinds == K_INPUT, SNAPPED, 0.0))
        want[:, np.flatnonzero(reading.always_on)] = 1.0
        return want

    def _cells(self, core: int, reading: CoreReading, weight: torch.Tensor) -> None:
        """Every cell of the core's operand blocks: the write's value at the bank's row and column."""
        table = self.view.bindings or {}
        for p in reading.view.placements:
            bank = p.record.get("weight_bank_id")
            if bank is None or int(bank) not in table:
                continue
            binding = table[int(bank)]
            (r0, r1), (c0, c1) = p.record["bank_axon_range"], p.record["bank_neuron_range"]
            at = int(binding.payload_offset) + np.arange(int(r0), int(r1))[:, None] * int(binding.payload_shape[1]) \
                + np.arange(int(c0), int(c1))[None]
            want = self.names.values(self.names.numbers(np.int64(binding.source_node_id), at), self.rows) + CODED
            a = int(p.record["axon_offset"])
            got = weight[:, a:a + (r1 - r0), p.neuron_offset:p.neuron_offset + (c1 - c0)].to(torch.float64)
            self.compare("payload_cells", self.where(core), got.reshape(len(self.rows), -1),
                         want.reshape(len(self.rows), -1), "operand cells")

    def _law_differences(self, reading: CoreReading, law: Any) -> List[str]:
        held = reading.view.core.readout_law
        steps, offsets = row_grids(reading)
        fields = LAW_FIELDS + (LANE_FIELDS if hasattr(held, "operand_row") else ())
        out = [name for name in fields if not _equal(law.columns.get(name), getattr(held, name))]
        out += ["row step"] * (not _equal(law.row_steps, steps)) + ["row offset"] * (not _equal(law.row_offsets, offsets))
        if hasattr(held, "operand_row") and not _equal(law.operand_rows, held.operand_row):
            out.append("operand row")
        return out + ["extra " + name for name in law.columns if name not in fields]

    def value_kernel(self, core: int, signal: torch.Tensor, law: Any, weight: Optional[torch.Tensor]) -> torch.Tensor:
        reading = self.visit(core)
        view, where = reading.view, self.where(core)
        ua, un = view.used_axons, view.used_neurons
        received = signal.to(torch.float64)
        want = self._rows(reading)
        static = np.asarray(view.weights(), dtype=np.float64)[:ua, :un]
        unnamed = (reading.kinds != K_OFF) & (reading.kinds != K_ON) & ~reading.named
        if unnamed.any():
            if static[unnamed].any():
                self.fail("unnamed_source", where, f"row {int(np.flatnonzero(unnamed)[0])} carries weight and reads a "
                          "position the program names no neuron at")
            want[:, np.flatnonzero(unnamed)] = received[:, np.flatnonzero(unnamed)]
        self.compare("delivered_name", where, received[:, :ua], want, "rows")
        if bool(received[:, ua:].any()):
            self.fail("delivered_name", where, "a row beyond the core's used rows receives a value")
        self.counts["reads"] += int(reading.named.sum())
        cells = law.weight if weight is None else weight
        if weight is not None:
            self._cells(core, reading, weight)
        given = cells[..., :ua, :un].to(torch.float64).reshape(-1, ua, un).numpy()
        mask = np.ones((ua, un), dtype=bool)
        for block in view.blocks:
            mask[block.axon_offset:block.axon_offset + block.axons,
                 block.neuron_offset:block.neuron_offset + block.neurons] = False
        if not all(np.array_equal(g[mask], static[mask]) for g in given):
            self.fail("kernel_weight", where, "the kernel's weights are not the program's")
        differ = self._law_differences(reading, law)
        if differ:
            self.fail("kernel_law", where, "the kernel's law differs from the core's in " + ", ".join(differ))
        out = torch.zeros((signal.shape[0], int(cells.shape[-1])), dtype=torch.float64)
        out[:, :un] = self.names.values(reading.columns, self.rows)
        return out
