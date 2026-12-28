"""The value executor's kernels on every edge of the program's own laws and grids, against their int64 forms."""

from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

from mimarsinan.certification.program_check.report import ConditionResult
from mimarsinan.certification.program_check.kernels.neuron_update import differ
from mimarsinan.certification.program_check.source_run.reading import CoreReading
from mimarsinan.certification.program_check.source_run.value_probe import row_grids
from mimarsinan.certification.program_check.view import K_CORE, K_INPUT, ProgramView
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.models.nn.activations.integer_law import (
    adc, adc_int64, apply_law, apply_law_int64, grid_codes, grid_levels,
)



class WireRangeRefusal(ToolchainRefusal, ValueError):
    """A wire whose codes are no enumerable grid, refused by name."""


#: Codes checked in one evaluation of the law.
CHUNK = 1 << 20
#: A law's scalars per column, in this order.
COLUMN = ("m0", "bias", "shift", "lo", "hi", "adc_shift", "adc_levels")


def distinct_columns(view: ProgramView) -> np.ndarray:
    """Every distinct law column of the program ``(columns, COLUMN)``, int64."""
    seen: Set[bytes] = set()
    parts: List[np.ndarray] = []
    for unit in view.units:
        for cv in unit.cores:
            law = getattr(cv.core, "readout_law", None)
            if law is None or not cv.placements:
                continue
            held = np.stack([np.broadcast_to(np.asarray(getattr(law, n), dtype=np.int64), (law.columns,))
                             for n in COLUMN], axis=1)[:cv.used_neurons]
            key = held.tobytes()
            if key not in seen:
                seen.add(key)
                parts.append(np.unique(held, axis=0))
    return np.unique(np.concatenate(parts), axis=0) if parts else np.zeros((0, len(COLUMN)), dtype=np.int64)


def reached_codes(law: Any, columns: int, bound: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per column the least and the greatest code the law writes on accumulators within ``bound``."""
    ends = [apply_law_int64(np.full(columns, end, dtype=np.int64), **{
        name: np.broadcast_to(np.asarray(getattr(law, name)), (law.columns,))[:columns]
        for name in ("m0", "bias", "shift", "lo", "hi")}) for end in (-bound, bound)]
    return np.minimum(*ends), np.maximum(*ends)


def _law_edges(m0: int, bias: int, shift: int, lo: int, hi: int, bound: int) -> np.ndarray:
    """The accumulators within ``bound`` at which ``clamp(rnd((M0 acc + B) / 2^s), lo, hi)`` steps, the integer before
    each, and the ends. Where the law steps at every accumulator (``|M0| >= 2^s``), these are every one whose code the
    clamps leave free and those beside them: beyond a clamp the code is constant."""
    if abs(m0) >= 1 << shift:
        free = sorted(((code << shift) - bias) // m0 for code in (lo - 1, hi + 1))
        first, last = max(free[0] - 1, -bound), min(free[1] + 1, bound)
        return np.unique(np.concatenate([np.arange(first, last + 1, dtype=np.int64),
                                         np.array([-bound, 0, bound], dtype=np.int64)]))
    ends = np.array([-bound, bound], dtype=np.int64)
    reach = sorted(int(code) for code in apply_law_int64(ends, m0=m0, bias=bias, shift=shift, lo=lo, hi=hi))
    codes = np.arange(reach[0], reach[1] + 1, dtype=np.int64)
    half = 0 if shift == 0 else 1 << (shift - 1)
    z = (codes << shift) - half
    z = np.where((z < 0) & (shift > 0), z + 1, z)  # ``integer_law.shift_threshold`` per code
    ends = np.array([-bound, 0, bound], dtype=np.int64)
    if m0 == 0:
        return ends
    at = -((bias - z) // m0) if m0 > 0 else (z - bias) // m0
    points = np.concatenate([at - 1, at, at + 1])
    return np.concatenate([points[np.abs(points) <= bound], ends])


def check_laws(view: ProgramView, bound: int, result: ConditionResult) -> int:
    """``value_law`` and ``adc``: every distinct law column at its edges, the converter apart at its own."""
    columns = distinct_columns(view)
    rows: List[np.ndarray] = []
    points: List[np.ndarray] = []
    held = 0

    def flush() -> None:
        nonlocal held
        if not points:
            return
        acc, law = np.concatenate(points), np.concatenate(rows)
        m0, bias, shift, lo, hi = law.T
        real = [torch.from_numpy(v.astype(np.float64)) for v in (acc, m0, bias, shift, lo, hi)]
        got = apply_law(real[0], m0=real[1], bias=real[2], shift=real[3], lo=real[4], hi=real[5]).numpy()
        want = apply_law_int64(acc, m0=m0, bias=bias, shift=shift, lo=lo, hi=hi)
        differ(result, "value_law", f"{len(columns)} law columns", got != want, acc, "the output code")
        result.checked += len(acc)
        rows.clear()
        points.clear()
        held = 0

    for m0, bias, shift, lo, hi, _t, _levels in columns.tolist():
        at = _law_edges(m0, bias, shift, lo, hi, bound)
        points.append(at)
        rows.append(np.tile(np.array([[m0, bias, shift, lo, hi]], dtype=np.int64), (len(at), 1)))
        held += len(at)
        if held >= CHUNK:
            flush()
    flush()
    for shift, levels in np.unique(columns[:, 5:7], axis=0).tolist():
        top = min(int(levels), bound >> shift) if shift else 0
        edge = (np.arange(-top, top + 1, dtype=np.int64) << shift) - (0 if shift == 0 else 1 << (shift - 1))
        at = np.unique(np.concatenate([edge - 1, edge, edge + 1, np.array([-bound, 0, bound], dtype=np.int64)]))
        got = adc(torch.from_numpy(at.astype(np.float64)), shift, levels).numpy()
        differ(result, "converter", f"shift {shift}, {levels} levels", got != adc_int64(at, shift, levels), at, "the code")
        result.checked += len(at)
    return len(columns)


def _tensor(value: float) -> torch.Tensor:
    return torch.tensor([value], dtype=torch.float64)


def check_grids(view: ProgramView, readings: Dict[Tuple[int, int], CoreReading], widest: int, bound: int,
                result: ConditionResult) -> int:
    """``grid_read``: on every wire between two cores each code the producer writes is read back as itself, on every
    host wire each code the entry snap writes, a host value inside every cell of the snap's grid."""
    step = np.zeros((widest, 2))
    span = np.zeros((widest, 2), dtype=np.int64)
    for (u, h), reading in readings.items():
        law = getattr(view.units[u].cores[h].core, "readout_law", None)
        if law is None:
            continue
        n = reading.view.used_neurons
        at = reading.columns[:n]
        step[at, 0] = np.asarray(law.output_step)[:n]
        step[at, 1] = np.asarray(getattr(law, "output_offset", np.zeros(law.columns)))[:n]
        span[at, 0], span[at, 1] = reached_codes(law, n, bound)
    wires: Set[Tuple[float, float, float, float, int, int]] = set()
    entries: Dict[Any, Set[Tuple[float, float]]] = {}
    for reading in readings.values():
        if getattr(reading.view.core, "readout_law", None) is None:
            continue
        steps, offsets = row_grids(reading)
        steps, offsets = steps[:len(reading.rows)], offsets[:len(reading.rows)]
        live = reading.named & np.isfinite(steps) & ((reading.kinds == K_CORE) | (reading.kinds == K_INPUT))
        produced = live & (step[reading.rows, 0] > 0)
        rows = reading.rows[produced]
        wires.update(map(tuple, np.unique(np.column_stack([
            step[rows], steps[produced], offsets[produced], span[rows]]), axis=0).tolist()))
        grid = getattr(reading.view.core, "boundary_grid", None)
        if grid is not None and grid.armed and bool((live & ~produced).any()):
            hosted = live & ~produced
            entries.setdefault(grid, set()).update(zip(steps[hosted].tolist(), offsets[hosted].tolist()))
    for out_step, out_offset, in_step, in_offset, lo, hi in sorted(wires):
        if hi - lo > 4 * bound:
            raise WireRangeRefusal(f"a wire between two cores carries codes {int(lo)} to {int(hi)}, more than the "
                                   "accumulators that write them")
        codes = np.arange(int(lo), int(hi) + 1, dtype=np.float64)
        value = torch.from_numpy(codes) * out_step - out_offset
        offset = None if in_offset == 0.0 else _tensor(in_offset)
        got = grid_codes(value, _tensor(in_step), where="a wire between two cores", offset=offset).numpy()
        differ(result, "grid_read", f"steps {out_step} to {in_step}", got != codes, codes, "the code read")
        result.checked += len(codes)
    for grid, reads in entries.items():
        low, high = grid.code_range
        cells = np.arange(low - 1, high + 1, dtype=np.float64)
        inside = np.concatenate([cells + 0.25, cells + 0.75])  # off every rounding rule's ties, on both sides of each
        host = inside * grid.step - grid.entry_offset()
        want = grid.entry_codes(host).astype(np.float64)
        for in_step, in_offset in sorted(reads):
            offset = None if in_offset == 0.0 else _tensor(in_offset)
            got = grid_codes(grid.snap(torch.from_numpy(host)), _tensor(in_step), where="a host wire",
                             offset=offset).numpy()
            differ(result, "grid_read", f"entry grid of step {grid.step}", got != want, inside, "the code read")
            result.checked += len(inside)
    for binding in (view.bindings or {}).values():
        if binding.payload_step is None:
            continue
        top = grid_levels(int(binding.payload_bits))
        codes = np.arange(-top, top + 1, dtype=np.float64)
        got = grid_codes(torch.from_numpy(codes) * float(binding.payload_step), _tensor(float(binding.payload_step)),
                         where="an operand payload").numpy()
        differ(result, "grid_read", f"operand bank {binding.bank_id}", got != codes, codes, "the payload code")
        result.checked += len(codes)
    return len(wires) + len(entries)
