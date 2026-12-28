"""One bucket of cores of the stage-flat LIF executors against the program: its rows at every step, its kernel's
weights, bias, threshold and charge, and under integrate then emit the trains each row receives over its window."""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence

import numpy as np
import torch

from mimarsinan.certification.program_check.source_run.names import SourceNames
from mimarsinan.certification.program_check.source_run.reading import CoreReading

#: Steps one fp64 word of a window's arrival mask holds.
WORD = 48
Fail = Callable[[str, int, str], None]


def _stack(parts: Sequence[np.ndarray], width: int, fill: float = 0.0) -> np.ndarray:
    out = np.full((len(parts), width), fill, dtype=np.float64)
    for g, part in enumerate(parts):
        out[g, :len(part)] = part
    return out


class BucketReading:
    """The program's reading of a bucket's cores, padded to the bucket's layout ``(cores, axons)``."""

    def __init__(self, readings: List[CoreReading], cores: Sequence[int], shape: Any, names: SourceNames,
                 rows: np.ndarray, fail: Fail) -> None:
        axons, neurons = shape
        self.cores, self.names, self.input_rows, self.fail = list(cores), names, rows, fail
        self.numbers = _stack([r.rows for r in readings], axons).astype(np.int64)
        self.late = _stack([r.late for r in readings], axons).astype(np.int64)
        weights = [np.asarray(r.view.weights(), dtype=np.float64) for r in readings]
        self.weights = torch.from_numpy(np.stack([
            _stack(list(w.T) + [np.zeros(0)] * (neurons - w.shape[1]), axons) for w in weights]))
        self.added = torch.from_numpy(_stack([r.added() for r in readings], neurons))
        self.threshold = torch.from_numpy(_stack([r.threshold() for r in readings], neurons))
        self.columns = names.values(_stack([r.columns for r in readings], neurons).astype(np.int64), rows)
        self.values = names.values(self.numbers, rows)
        self.named = torch.from_numpy(self.numbers > 0)
        self.on = torch.from_numpy(_stack([r.always_on for r in readings], axons) > 0)
        unnamed = _stack([~r.named & ~r.always_on & ~r.silent for r in readings], axons) > 0
        carries = self.weights.ne(0).any(dim=1).numpy()
        for g in np.flatnonzero((unnamed & carries).any(axis=1)).tolist():
            fail("unnamed_source", g, "a row carries weight and reads a position the program names no neuron at")
        self.compared = torch.from_numpy(~unnamed)
        self.updates = 0
        #: What the neurons of a per-event bucket left in their membranes at the last step.
        self.left: Optional[torch.Tensor] = None
        self.checked_kernel = False
        words = -(-names.window // WORD)
        self.count = torch.zeros_like(self.values)
        self.mask = [torch.zeros_like(self.values) for _ in range(words)]
        self.own_cycles = torch.zeros(len(self.cores), dtype=torch.int64)
        self.window_open = True

    def _report(self, rule: str, got: torch.Tensor, want: torch.Tensor, what: str) -> None:
        wrong = torch.nonzero((got != want).any(dim=0))
        g, r = (int(v) for v in wrong[0])
        self.fail(rule, g, f"{len(wrong)} {what} of this bucket differ, first row {r}: received "
                  f"{self.names.read(got[:, g, r], self.input_rows)}, the program reads "
                  f"{self.names.read(want[:, g, r], self.input_rows)}")

    # -- the per-cycle executor ----------------------------------------------------------------------------------------
    def expected_step(self, step: int) -> torch.Tensor:
        """Every row at the cores' own step ``step``: its source's step ``step + late``, nothing outside the train."""
        if not self.late.any():
            return self.values + self.names.step(step) * self.named + self.on
        at = step + self.late
        fraction = np.where((at >= 0) & (at < self.names.window),
                            (2 * at - (self.names.window - 1)) / float(1 << self.names.step_bits), np.nan)
        live = self.named & torch.from_numpy(~np.isnan(fraction))
        return torch.where(live, self.values + torch.from_numpy(np.nan_to_num(fraction)),
                           torch.zeros((), dtype=torch.float64)) + self.on

    def check_step(self, reads: torch.Tensor) -> None:
        want = self.expected_step(self.updates)
        got = torch.where(self.compared, reads.to(torch.float64), want)
        if not torch.equal(got, want):
            self._report("delivered_name", got, want, "rows")

    # -- integrate then emit -------------------------------------------------------------------------------------------
    def check_arrivals(self, reads: torch.Tensor) -> None:
        """One integrating cycle: every value a row receives is a step of its own source's train, tallied by step."""
        got = torch.where(self.compared, reads.to(torch.float64), torch.zeros((), dtype=torch.float64))
        arrived = got != 0
        twice = (got - self.values) * float(1 << self.names.step_bits) + (self.names.window - 1)
        step = twice / 2.0
        valid = (step >= 0) & (step < self.names.window) & (step == torch.floor(step)) & self.named
        valid |= self.on & (got == 1.0)
        if bool((arrived & ~valid).any()):
            want = torch.where(arrived & ~valid, self.values, got)
            self._report("delivered_name", got, want, "rows")
        self.count += arrived
        steps = torch.where(arrived & self.named & valid, step, torch.full((), -1.0, dtype=torch.float64))
        for w, mask in enumerate(self.mask):
            mine = (steps >= w * WORD) & (steps < (w + 1) * WORD)
            mask += torch.where(mine, torch.exp2(steps - w * WORD), torch.zeros((), dtype=torch.float64))

    def close_window(self) -> None:
        """At the first emission: each named row received each step of one train of its source once, each always-on row
        and the bias entered on the window's cycles."""
        window = self.names.window
        self.window_open = False
        want = (self.named | self.on).to(torch.float64) * window
        whole = torch.where(self.compared, self.count, want) == want
        for w, mask in enumerate(self.mask):
            full = float(2 ** (min(window, (w + 1) * WORD) - w * WORD) - 1)
            whole &= ~self.named | (mask == full)
        if not bool(whole.all()):
            row, g, r = (int(v) for v in torch.nonzero(~whole)[0])
            self.fail("window_train", g, f"{int((~whole).any(dim=0).sum())} rows of this bucket did not receive each of "
                      f"the {window} steps of one train of their source once, first row {r}: "
                      f"{int(self.count[row, g, r])} arrivals")
        biased = self.added.ne(0).any(dim=1)
        if bool((self.own_cycles[biased] != window).any()):
            g = int(torch.nonzero(biased & (self.own_cycles != window))[0])
            self.fail("kernel_bias", g, f"the bias entered on {int(self.own_cycles[g])} of the window's {window} cycles")

    # -- the kernel ----------------------------------------------------------------------------------------------------
    def check_kernel(self, weights: torch.Tensor, membrane: torch.Tensor, init: float) -> None:
        """Once per run: the weights the kernel reads, and the membrane the window starts from."""
        self.checked_kernel = True
        if not torch.equal(weights.to(torch.float64), self.weights):
            g = int(torch.nonzero((weights.to(torch.float64) != self.weights).flatten(1).any(dim=1))[0])
            self.fail("kernel_weight", g, "the kernel's weights are not the program's")
        if not torch.equal(membrane, (init * self.threshold).reshape(1, -1).expand_as(membrane)):
            self.fail("kernel_reset", 0, f"the window does not start at {init} times the threshold")

    def check_threshold(self, theta: torch.Tensor) -> None:
        if not torch.equal(theta.to(torch.float64).reshape(-1), self.threshold.reshape(-1)):
            self.fail("kernel_threshold", 0, "the kernel's thresholds are not the program's")

    def charge(self, reads: torch.Tensor) -> torch.Tensor:
        """The weighted sum of what the rows received, without the bias ``(rows, cores, neurons)``."""
        return torch.einsum("gna,bga->bgn", self.weights, reads.to(torch.float64))

    def check_charge(self, reads: torch.Tensor, contribution: torch.Tensor, *, every_cycle: bool) -> None:
        """The charge the kernel is given is the weighted sum plus the bias on the cycles the bias enters."""
        rest = contribution.to(torch.float64).reshape(len(self.input_rows), len(self.cores), -1) - self.charge(reads)
        with_bias = (rest == self.added).all(dim=2).all(dim=0)
        without = (rest == 0).all(dim=2).all(dim=0)
        self.own_cycles += (with_bias & self.added.ne(0).any(dim=1)).to(torch.int64)
        allowed = with_bias if every_cycle else with_bias | without
        if not bool(allowed.all()):
            g = int(torch.nonzero(~allowed)[0])
            self.fail("kernel_bias" if bool(without[g]) else "kernel_charge", g, "the charge is "
                      + ("without the bias" if bool(without[g]) else "not the weighted sum of the received rows plus "
                         "the bias"))
