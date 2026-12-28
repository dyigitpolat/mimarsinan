"""A batched executor of deployed integer programs on arrays whose cells hold their weights with a write error.

Each physical core converts the sum of its own rows before the partial sums are added: to the nearest integer, or by a
declared converter. The stamped integer law then runs unchanged in fp64. The errors lie on a dyadic grid, so every
partial sum is exact in the chosen float type and no output depends on the order of a sum. With no error the outputs
equal those of the value executor bit for bit.

A row whose input grid has an offset drives a signed input (the code minus the grid's zero code) or the code itself, as
the chip's error description declares. The digital side adds the zero code's share of each sum from the stored codes,
which hold no error, so on ideal arrays both drives give the same sums.

Every sum is tested to lie on the grid of the weights. A sum beside it is a fault of the device, and the run stops with
``OffGridSumError`` before it returns an output. A fault of whole grid steps passes this test: a sample computed again
on the CPU, bit for bit, finds it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from mimarsinan.chip_simulation.array_run.buckets import IDLE_EXCLUDED, Bucket, build_buckets
from mimarsinan.chip_simulation.array_run.conversion import (
    EXACT_LEVELS, Converter, ConverterRanges, RangeRecorder,
)
from mimarsinan.chip_simulation.array_run.draws import WRITE, WriteErrors
from mimarsinan.chip_simulation.array_run.program import ArrayProgram, flatten_program
from mimarsinan.chip_simulation.array_run.program.array_program import RAW_INPUT, HostStep
from mimarsinan.chip_simulation.array_run.program.columns import EntryRead
from mimarsinan.chip_simulation.array_run.refusals import ArrayProgramError, OffGridSumError
from mimarsinan.chip_simulation.hybrid_run.hybrid_execution import input_slot_runs, scatter_rows
from mimarsinan.chip_simulation.value_run.host_ops import execute_host_op
from mimarsinan.mapping.ir.deployment_dtype import DEPLOYED_HOST_DEVICE, VALUE_ARITHMETIC
from mimarsinan.mapping.platform.cell_error import CODE_DRIVE, INPUT_DRIVES, CellErrorLaw
from mimarsinan.mapping.support.wavefront_stages import program_slots
from mimarsinan.models.nn.activations.integer_law import FP64_EXACT_BOUND, adc, grid_codes, rnd_shift, round_half_away

#: fp32 holds every integer of magnitude below this bound exactly.
_FP32_EXACT_BOUND = 1 << 24
#: Input codes one product gathers, and weight cells held between the pieces of one load, at most (memory bounds, never
#: a result).
_GATHERED_CODES = 200_000_000
_HELD_CELLS = 1_500_000_000


class _SlotRun:
    """The program of one input slot on the execution device."""

    def __init__(self, program: ArrayProgram, owner: "ArrayExecutor") -> None:
        self.program, self.owner, device = program, owner, owner.device
        converter = owner.converter
        rows = owner.rows_per_conversion if converter is None else converter.rows_per_conversion
        self.buckets = build_buckets(program, device=device, rows_per_conversion=rows, idle_cells=owner.idle_cells,
                                     input_drive=owner.input_drive)
        if any(b.narrow_law and (b.groups > 1 or converter is not None) for b in self.buckets):
            raise ArrayProgramError("the program's law converts a split fan-in once, after the sum, by a converter "
                                    "narrower than the sum: build the plan with an exact converter and declare the "
                                    "converter of each core here")
        if any(b.narrow_law and b.zero is not None for b in self.buckets):
            raise ArrayProgramError("the program's law converts the sum of a layer's unsigned codes by a converter "
                                    "narrower than the sum, and signed inputs would hand it another sum: build the "
                                    "plan with an exact converter, or drive the codes (input_drive='code')")
        if converter is not None and converter.ranges.input_drive != owner.input_drive and program.reads_offset_inputs():
            raise ArrayProgramError(f"the converter was calibrated on inputs driven by {converter.ranges.input_drive!r}, "
                                    f"and this executor drives them by {owner.input_drive!r}: calibrate it on an "
                                    f"executor with input_drive={owner.input_drive!r}")
        self.blocks = [torch.as_tensor(b, device=device) for b in program.blocks]
        self.converters = [None if converter is None else self._converters(b, converter) for b in self.buckets]
        self.errors = None if owner.error is None else WriteErrors(
            program, owner.error, device=device, keyed_by=owner.draws, fraction_bits=owner.fraction_bits,
            exact_layers=owner.exact_layers)
        #: The steps of the weights' grid in one weight code: 1 without a write error.
        self.steps_per_code = 1 if self.errors is None else 1 << owner.fraction_bits
        self.reads: Dict[int, List[int]] = {}
        for i, bucket in enumerate(self.buckets):
            self.reads.setdefault(bucket.level, []).append(i)
        self.hosts: Dict[int, List[HostStep]] = {}
        for op in program.hosts:
            self.hosts.setdefault(op.level, []).append(op)
        self.entries: Dict[int, List[EntryRead]] = {}
        for entry in program.entries:
            self.entries.setdefault(entry.level, []).append(entry)
        self.twins: Dict = {}
        self._held: Dict[tuple, torch.Tensor] = {}
        self._held_load: Optional[Tuple[int, int]] = None
        self._holds_cells = sum(int(np.prod(b.shape)) for b in (
            program.blocks[t.block] for t in program.tiles)) <= _HELD_CELLS

    def _converters(self, bucket: Bucket, converter: Converter) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per tile, group and column of the bucket, the step exponent and the levels of its converter (an exact layer
        converts every sum exactly)."""
        exponents, levels = [], []
        for i in bucket.tiles:
            tile = self.program.tiles[i]
            exact = tile.layer in self.owner.exact_layers
            t, top = ((np.zeros((bucket.groups, len(tile.columns)), dtype=np.int64), EXACT_LEVELS) if exact
                      else converter.steps(tile, bucket.groups))
            exponents.append(t)
            levels.append(np.full(t.shape, float(top)))
        return (torch.as_tensor(np.stack(exponents), device=self.owner.device),
                torch.as_tensor(np.stack(levels), device=self.owner.device))

    def values(self, codes: torch.Tensor, columns) -> torch.Tensor:
        """The values (batch, width) of code columns: ``code * step - offset``, 0 where nothing drives them."""
        step, offset = self.program.columns.grid_of(columns)
        step[columns == 0] = 0.0
        as_tensor = lambda v: torch.as_tensor(v, device=codes.device)  # noqa: E731
        return (codes[as_tensor(columns)] * as_tensor(step)[:, None] - as_tensor(offset)[:, None]).T

    def forward(self, x: torch.Tensor, *, deployment: int, batch: int,
                recorder: Optional[RangeRecorder] = None) -> torch.Tensor:
        """Outputs (fp64) of ``x`` (batch, features)."""
        codes = torch.zeros((self.program.columns.count, len(x)), dtype=VALUE_ARITHMETIC.core_dtype, device=self.owner.device)
        host: Dict[int, torch.Tensor] = {RAW_INPUT: x}
        self.off_grid = torch.zeros((), dtype=torch.int64, device=self.owner.device)
        for level in sorted({*self.reads, *self.hosts, *self.entries}):
            for i in self.reads.get(level, ()):
                self._read(self.buckets[i], self.converters[i], codes, deployment, batch, recorder)
            for op in self.hosts.get(level, ()):
                self._host(op, codes, host, x)
            for entry in self.entries.get(level, ()):  # after the host values of its level
                self._encode(entry, codes, host)
        if faults := int(self.off_grid):  # read once per piece of a batch: a read waits for the device
            raise OffGridSumError(f"{faults} partial sums computed on {self.owner.device} (deployment {deployment}, batch "
                                  f"{batch}) lie beside the grid of the weights (1/{self.steps_per_code} of a weight "
                                  "code): a fault of the device, so no output of this run is valid; run it again on "
                                  "another device")
        return self._outputs(codes, host, x)

    def _encode(self, entry: EntryRead, codes: torch.Tensor, host: Dict[int, torch.Tensor]) -> None:
        """Host values onto their reader's grid, by the value executor's snap and code rule."""
        values = host[entry.node][:, torch.as_tensor(entry.positions, device=codes.device)]
        values = values if entry.grid is None else entry.grid.snap(values)
        at = lambda v: torch.tensor(v, dtype=codes.dtype, device=codes.device)  # noqa: E731
        codes[torch.as_tensor(entry.columns, device=codes.device)] = grid_codes(
            values, at(entry.step), where=f"node {entry.node}", offset=at(entry.offset)).T

    def _host(self, step: HostStep, codes: torch.Tensor, host: Dict[int, torch.Tensor], x: torch.Tensor) -> None:
        """One host op on the deployed host, in the deployed arithmetic."""
        state = {n: (host[n] if n in host else self.values(codes, self.program.nodes[n])).to(DEPLOYED_HOST_DEVICE)
                 for n in step.nodes}
        host[int(step.op.id)] = execute_host_op(step.op, x.to(DEPLOYED_HOST_DEVICE), state,
                                                dtype=VALUE_ARITHMETIC.core_dtype, twins=self.twins).to(codes.device)

    def _outputs(self, codes: torch.Tensor, host: Dict[int, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((len(x), len(self.program.outputs)), dtype=codes.dtype, device=codes.device)
        by_node: Dict[int, List[int]] = {}
        for position, source in enumerate(self.program.outputs):
            if source.is_always_on():
                out[:, position] = 1.0
            elif not source.is_off():
                by_node.setdefault(RAW_INPUT if source.is_input() else int(source.node_id), []).append(position)
        for node, positions in by_node.items():
            index = [int(self.program.outputs[p].index) for p in positions]
            out[:, positions] = (host[node][:, index] if node in host
                                 else self.values(codes, self.program.nodes[node][index]))
        return out

    def _stored(self, bucket: Bucket, tiles: range, deployment: int, batch: int) -> torch.Tensor:
        """(tiles, G, W, N): what the cells of the bucket's tiles hold, idle cells included where they are counted."""
        out = []
        for t in tiles:
            index = bucket.tiles[t]
            weights = self.blocks[self.program.tiles[index].block]
            stored = weights.to(torch.float64)
            rows = [stored]
            if self.errors is not None:
                error = self.errors.of_tile(index, weights, deployment=deployment, batch=batch)
                rows = [stored if error is None else stored + error]
                rows += [self.errors.of_idle_cells(index, offset, axons, deployment=deployment, batch=batch)[
                    torch.as_tensor(keep, device=stored.device)] for offset, axons, keep in bucket.idle[t]]
            else:
                rows += [stored.new_zeros((len(keep), stored.shape[1])) for _, _, keep in bucket.idle[t]]
            laid = stored.new_zeros((bucket.groups * bucket.width, stored.shape[1]))
            laid[bucket.slots] = torch.cat(rows)
            out.append(laid)
        return torch.stack(out).view(len(out), bucket.groups, bucket.width, -1)

    def _weights(self, bucket: Bucket, tiles: range, deployment: int, batch: int) -> torch.Tensor:
        """``_stored`` in the smallest float type that holds every partial sum exactly, kept for the rest of a load."""
        if self._held_load != (deployment, batch):
            self._held, self._held_load = {}, (deployment, batch)
        key = (id(bucket), tiles.start, tiles.stop)
        if key in self._held:
            return self._held[key]
        weights = self._stored(bucket, tiles, deployment, batch)
        reach = float(weights.abs().sum(dim=2).max()) * bucket.largest_input * self.steps_per_code
        if not reach < FP64_EXACT_BOUND:
            raise ArrayProgramError(f"a partial sum reaches {reach:.3g} grid steps, beyond the exact range of fp64")
        weights = weights.to(torch.float32 if reach < _FP32_EXACT_BOUND else torch.float64)
        if self._holds_cells:
            self._held[key] = weights
        return weights

    def _read(self, bucket: Bucket, converters: Optional[Tuple[torch.Tensor, torch.Tensor]], codes: torch.Tensor,
              deployment: int, batch: int, recorder: Optional[RangeRecorder]) -> None:
        """Every read of the bucket, in pieces that gather at most ``_GATHERED_CODES`` codes."""
        tiles, positions = bucket.inputs.shape[:2]
        per_read = bucket.groups * bucket.width * codes.shape[1]
        each = max(1, _GATHERED_CODES // per_read)
        t_step, p_step = max(1, each // positions), min(positions, each)
        for t in range(0, tiles, t_step):
            chosen = range(t, min(tiles, t + t_step))
            weights = self._weights(bucket, chosen, deployment, batch)
            for p in range(0, positions, p_step):
                self._product(bucket, converters, codes, weights, slice(chosen.start, chosen.stop),
                              slice(p, p + p_step), recorder)
        if self.errors is not None:
            self.errors.forget()

    def _product(self, bucket: Bucket, converters, codes, weights, t: slice, p: slice, recorder) -> None:
        inputs = bucket.inputs[t, p]
        tiles, positions, groups, width = inputs.shape
        batch, columns = codes.shape[1], weights.shape[-1]
        driven = codes[inputs.reshape(-1)]
        if bucket.zero is not None:
            driven = driven - bucket.zero[t, p].reshape(-1)[:, None]
        signal = driven.to(weights.dtype).view(tiles, positions, groups, width, batch)
        signal = signal.permute(0, 2, 1, 4, 3).reshape(tiles * groups, positions * batch, width)
        partial = torch.bmm(signal, weights.reshape(tiles * groups, width, columns)).view(
            tiles, groups, positions * batch, columns)
        self.off_grid += torch.count_nonzero(torch.frac(partial * self.steps_per_code))
        if recorder is not None:
            for k, largest in enumerate(partial.abs().amax(dim=2).double().cpu().numpy()):
                tile = self.program.tiles[bucket.tiles[t.start + k]]
                recorder.record(tile, self.program.layer_shape[tile.layer][1], largest)
        law = {name: value[t, p][:, :, None] for name, value in bucket.law.items()}
        if bucket.narrow_law:  # one core holds the whole fan-in: its converter is the law's own
            sums = adc(partial.double().view(tiles, positions, batch, columns), law["adc_shift"], law["adc_levels"])
        elif converters is None:
            sums = round_half_away(partial).double().sum(dim=1).view(tiles, positions, batch, columns)
        else:
            exponents, levels = (v[t][:, :, None] for v in converters)
            sums = adc(partial.double(), exponents, levels).sum(dim=1).view(tiles, positions, batch, columns)
        if bucket.zero is not None:
            sums = sums + law["zero_sum"]
        z = sums * law["m0"] + law["bias"]
        if bucket.has_operands:
            z = z + codes[bucket.operands[t, p].reshape(-1)].view(tiles, positions, columns, batch).transpose(2, 3) \
                * law["operand_m"]
        out = torch.minimum(torch.maximum(rnd_shift(z, law["shift"]), law["lo"]), law["hi"])
        codes[bucket.outputs[t, p].reshape(-1)] = out.transpose(2, 3).reshape(-1, batch)


class ArrayExecutor:
    """Runs a deployed program on arrays with a write error (module docstring).

    ``error``: the cells' write error (None: an ideal array). ``converter``: the converter of each core (None: exact).
    ``draws`` keys the errors by write event or by kernel cell. ``idle_cells``: whether the unused cells of a core that
    holds several tiles add their error to tiles read together. ``exact_layers``: layers whose cells hold no error and
    whose sums are converted exactly. ``input_drive``: how a row whose input grid has an offset is driven (None: as the
    error's description declares, and by its code where there is no error).
    """

    def __init__(self, mapping: Any, *, device: Any, error: Optional[CellErrorLaw] = None,
                 converter: Optional[Converter] = None, rows_per_conversion: Optional[int] = None, draws: str = WRITE,
                 idle_cells: str = IDLE_EXCLUDED, fraction_bits: int = 6, exact_layers: Any = (),
                 input_drive: Optional[str] = None) -> None:
        if converter is not None and rows_per_conversion not in (None, converter.rows_per_conversion):
            raise ArrayProgramError("the converter was calibrated for other conversion groups")
        declared = CODE_DRIVE if error is None else error.description.input_drive
        self.input_drive = declared if input_drive is None else str(input_drive)
        if self.input_drive not in INPUT_DRIVES:
            raise ArrayProgramError(f"inputs are driven by one of {list(INPUT_DRIVES)}, not {input_drive!r}")
        self.device, self.error, self.converter = torch.device(device), error, converter
        self.rows_per_conversion, self.draws, self.idle_cells = rows_per_conversion, draws, idle_cells
        self.fraction_bits, self.exact_layers = int(fraction_bits), frozenset(exact_layers)
        self.stages = mapping.stages
        slots = program_slots(mapping.stages)
        self.programs: List[ArrayProgram] = [flatten_program(mapping, input_slot=slot)
                                             for slot in ([None] if slots is None else range(slots))]
        self._runs = [_SlotRun(program, self) for program in self.programs]

    @property
    def drawn_writes(self) -> int:
        """The distinct tile writes whose errors have been drawn, over every deployment and load."""
        return len(set().union(*(run.errors.writes for run in self._runs if run.errors is not None)))

    @torch.no_grad()
    def run(self, images: Any, *, deployment: int = 0, batch: Optional[int] = None, chunk: int = 250,
            recorder: Optional[RangeRecorder] = None) -> torch.Tensor:
        """Outputs (fp64) of ``images``. ``batch`` images share one load of the rewritten tiles (None: all of them);
        ``chunk`` bounds the images run at once and never changes a result."""
        x = torch.as_tensor(images, device=self.device).reshape(len(images), -1).to(VALUE_ARITHMETIC.core_dtype)
        per_load, out = len(x) if batch is None else int(batch), []
        for load, start in enumerate(range(0, len(x), max(per_load, 1))):
            loaded = x[start: start + per_load]
            parts = []
            for slot, rows in input_slot_runs(self.stages, len(loaded)):
                mine = loaded if rows is None else loaded[rows]
                run = self._runs[slot or 0]
                parts.append((rows, torch.cat([run.forward(piece, deployment=deployment, batch=load, recorder=recorder)
                                               for piece in mine.split(int(chunk))])))
            out.append(parts[0][1] if parts[0][0] is None else scatter_rows(parts, len(loaded)))
        return torch.cat(out)

    def calibrate(self, images: Any, *, chunk: int = 250) -> ConverterRanges:
        """The converter ranges of each kernel column and conversion group on ``images`` (training images), read on
        ideal arrays."""
        if self.error is not None or self.converter is not None:
            raise ArrayProgramError("converter ranges are calibrated on ideal arrays with exact converters")
        recorder = RangeRecorder(self.rows_per_conversion, self.input_drive)
        self.run(images, chunk=chunk, recorder=recorder)
        return recorder.ranges()
