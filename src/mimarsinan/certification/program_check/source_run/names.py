"""Source names: one value per (input row, neuron) and one per (input row, neuron, step), exact in every number format
an executor casts them to.

Every neuron the program's stage loop can name, ``(node, index)`` as ``view.code`` codes it, gets a dense number. A run
carries it in digits, one digit per digit plane, and each input row of the batch carries one plane beside its own row
number, so a name read at row ``r`` states the row, thus the input slot, the image and the digit, and two rows never
hold one value. Steps are a fraction below one half that sums to zero over the window, so the mean of a neuron's train
is its name again. ``bits`` is the exact integer reach of the narrowest format the names cross."""

from __future__ import annotations

from typing import Dict, List, Mapping, Tuple

import numpy as np
import torch

from mimarsinan.certification.program_check.view import K_CORE, K_INPUT, ProgramView
from mimarsinan.common.refusal import ToolchainRefusal

#: Images per input slot and digit plane: two, so a mover that mixes the images of a batch shows.
IMAGES = 2
RAW_INPUT, ALWAYS_ON = -2, -3


class SourceNameRefusal(ToolchainRefusal, ValueError):
    """A program whose neurons no exact set of names covers in the executor's number formats, refused by name."""


def _flat(sources) -> list:
    return np.asarray(sources, dtype=object).flatten().tolist()


def source_arrays(sources) -> Tuple[np.ndarray, np.ndarray]:
    """``(node ids, indices)`` of IR sources."""
    flat = _flat(sources)
    return (np.fromiter((int(s.node_id) for s in flat), np.int64, len(flat)),
            np.fromiter((int(s.index) for s in flat), np.int64, len(flat)))


def node_widths(program, view: ProgramView) -> Dict[int, int]:
    """The width of every node a program stores or reads: its placed columns, its stage slices, and the largest index a
    host op or the program output reads."""
    out: Dict[int, int] = {RAW_INPUT: 1}

    def grow(node: int, width: int) -> None:
        out[int(node)] = max(out.get(int(node), 0), int(width))

    for node, placed in view.placements.items():
        grow(node, max(p.col0 + p.cols for p in placed))
    for unit in view.units:
        for slices in (unit.stage.input_map, unit.stage.output_map):
            for s in slices:
                grow(int(s.node_id), int(s.size))
    reads = [np.asarray(program.output_sources)]
    for _, _, stage in view.hosts:
        if stage.compute_op is not None:
            reads.append(np.asarray(stage.compute_op.input_sources))
            shape = getattr(stage.compute_op, "output_shape", None)
            grow(int(stage.compute_op.id), 1 if shape is None else int(np.prod(shape)))
    for sources in reads:
        nodes, index = source_arrays(sources)
        for node in np.unique(nodes[nodes != ALWAYS_ON]).tolist():
            if node >= 0 or node == RAW_INPUT:
                grow(node, int(index[nodes == node].max()) + 1)
    for binding in (view.bindings or {}).values():
        rows, columns = binding.payload_shape
        grow(int(binding.source_node_id), int(binding.payload_offset) + int(rows) * int(columns))
    return out


class SourceNames:
    """The names of one run over ``slots`` input slots, exact below ``2**bits``, with ``step_bits`` fraction bits."""

    def __init__(self, widths: Mapping[int, int], *, slots: int, window: int, bits: int) -> None:
        self.window = int(window)
        self.slots = int(slots)
        self.base: Dict[int, int] = {}
        total = 1  # number 0 names nothing
        for node in sorted(widths):
            self.base[node] = total
            total += int(widths[node])
        self.widths = {int(n): int(w) for n, w in widths.items()}
        self.planes, self.digit_bits = self._plan(total, int(bits))
        self.rows = self.slots * IMAGES * self.planes
        self.step_bits = int(2 * self.window - 1).bit_length()
        row = np.arange(self.rows, dtype=np.int64)
        self._plane = row // (self.slots * IMAGES)
        self._row = (row + 1) << self.digit_bits

    def _plan(self, total: int, bits: int) -> Tuple[int, int]:
        for planes in range(1, 9):
            digit = -(-int(total).bit_length() // planes)
            if int(self.slots * IMAGES * planes + 1).bit_length() + digit <= bits:
                return planes, digit
        raise SourceNameRefusal(f"{total} neurons over {self.slots} input slots need names beyond 2^{bits}")

    @property
    def magnitude(self) -> int:
        """The bit length of the largest name."""
        return int((self.rows + 1) << self.digit_bits).bit_length()

    def numbers(self, nodes, index) -> np.ndarray:
        """The dense number of each source, 0 where the program names none."""
        nodes, index = np.asarray(nodes, dtype=np.int64), np.asarray(index, dtype=np.int64)
        out = np.zeros(np.broadcast_shapes(nodes.shape, index.shape), dtype=np.int64)
        nodes, index = np.broadcast_to(nodes, out.shape), np.broadcast_to(index, out.shape)
        for node in np.unique(nodes).tolist():
            base = self.base.get(int(node))
            if base is not None:
                at = nodes == node
                out[at] = np.where(index[at] < self.widths[int(node)], base + index[at], 0)
        return out

    def of_codes(self, codes: np.ndarray, kinds: np.ndarray) -> np.ndarray:
        """The numbers of a core's rows from the view's source codes; 0 off, for the always-on axon and unnameable."""
        live = (kinds == K_CORE) | (kinds == K_INPUT)
        return np.where(live, self.numbers(np.where(live, (codes >> 32) - 16, 0), codes & 0xFFFFFFFF), 0)

    def values(self, numbers: np.ndarray, rows: np.ndarray) -> torch.Tensor:
        """``(len(rows), *numbers.shape)`` fp64: each number's name at each global row, 0 for number 0."""
        numbers = np.asarray(numbers, dtype=np.int64)
        shape = (len(rows),) + (1,) * numbers.ndim
        digit = (numbers[None] >> (self._plane[rows].reshape(shape) * self.digit_bits)) & ((1 << self.digit_bits) - 1)
        named = np.where(numbers[None] > 0, self._row[rows].reshape(shape) + digit, 0)
        return torch.from_numpy(named.astype(np.float64))

    def step(self, step: int) -> float:
        """The fraction that names step ``step`` of a train."""
        return (2 * int(step) - (self.window - 1)) / float(1 << self.step_bits)

    def train(self, values: torch.Tensor) -> torch.Tensor:
        """``(window, *values.shape)``: every step of the train of each named value, 0 where nothing is named."""
        steps = torch.tensor([self.step(t) for t in range(self.window)], dtype=torch.float64)
        named = (values != 0).to(torch.float64)
        return values.unsqueeze(0) + steps.reshape((-1,) + (1,) * values.dim()) * named

    def rows_of(self, x: torch.Tensor) -> np.ndarray:
        """The global row each row of a run holds, read off the raw input's first name."""
        return (x[:, 0].to(torch.int64).numpy() >> self.digit_bits) - 1

    def raw_input(self, width: int) -> torch.Tensor:
        """The named raw input of the whole run, ``(rows, width)``."""
        return self.values(self.numbers(np.int64(RAW_INPUT), np.arange(int(width))), np.arange(self.rows))

    def text(self, number: int) -> str:
        for node, base in self.base.items():
            if base <= number < base + self.widths[node]:
                return f"{'input' if node == RAW_INPUT else f'node {node}'}[{number - base}]"
        return "nothing the program names"

    def read(self, column: torch.Tensor, rows: np.ndarray) -> str:
        """What a received column of values, one per row of the run, names: its neuron, and its step in a train."""
        digits: List[int] = [0] * self.planes
        marks = {float(f) for f in (column - torch.round(column - 1e-3)).tolist()}
        steps = {self.step(t): t for t in range(self.window)} if self.window > 1 else {}
        step = f" at step {steps[next(iter(marks))]}" if len(marks) == 1 and next(iter(marks)) in steps else ""
        named = torch.round(column - 1e-3).to(torch.int64).numpy()  # a step or a stand-in's mark is at most one half
        for value, row in zip(named.tolist(), rows.tolist()):
            if (value >> self.digit_bits) - 1 != row:
                return "nothing the program names" if value == 0 else (
                    f"a value of input row {(value >> self.digit_bits) - 1} at input row {row}")
            digits[int(self._plane[row])] = value & ((1 << self.digit_bits) - 1)
        return self.text(sum(d << (k * self.digit_bits) for k, d in enumerate(digits))) + step
