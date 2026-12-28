"""One step of a per-event core on source names: what the deployment's own fold hands to the operations of its update.

The fold is a fixed sequence of operations (``models/spiking/serial/event_update``): how often each axon row is visited,
the events of one row after the other in rank order, the bias, the end of the step. The stand-in takes the place of the
operations and holds the fold to the program's plan (rule ``event_sequence``): the r-th operation is given row r's
events of this step, its weights and its number of visits, the bias comes once after the last row, the step ends once
whether or not an event arrived, and every operation is given the membranes that these neurons left at the last step."""

from __future__ import annotations

from typing import Any, List, Tuple

import torch

from mimarsinan.certification.program_check.source_run.buckets import BucketReading

RULE = "event_sequence"


def _place(tensor: torch.Tensor) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    return tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride())


class NamedEventStep:
    """Stands in for the operations of one step of the bucket ``held``: ``reads`` are the events the executor gathered
    for it ``(rows, cores, axons)``, ``memb`` its neurons' membranes and ``fires`` the names of its outputs."""

    def __init__(self, held: BucketReading, reads: torch.Tensor, memb: torch.Tensor, fires: torch.Tensor) -> None:
        assert held.left is not None
        self.held, self.reads, self.left, self.fires = held, reads, held.left, fires
        self.memb = _place(memb)
        self.order: List[str] = []
        self.rows: List[torch.Tensor] = []
        self.weights: List[torch.Tensor] = []
        self.visited: List[int] = []
        self.counts: Any = None

    def standing_in_for(self, update: Any) -> "NamedEventStep":
        """The fold builds the operations once, at the thresholds it was given."""
        self.order.append("update")
        self.held.check_threshold(update.threshold)
        return self

    def fail(self, detail: str) -> None:
        self.held.fail(RULE, 0, detail)

    def _operation(self, name: str, memb: torch.Tensor, counts: torch.Tensor) -> None:
        self.order.append(name)
        if _place(memb.reshape(self.left.shape)) != self.memb:
            self.fail(f"the operation {name!r} updates other membranes than its neurons'")
        elif not torch.equal(memb.reshape(self.left.shape), self.left):
            self.fail(f"the operation {name!r} does not find the membranes its neurons left at the last step")
        self.counts = _place(counts) if self.counts is None else self.counts
        if _place(counts) != self.counts or bool(counts.any()):
            self.fail(f"the operation {name!r} does not count this step's spikes from zero in one place")

    # -- the operations ------------------------------------------------------------------------------------------------
    def visits(self, events: torch.Tensor) -> torch.Tensor:
        """The row numbers in place of the numbers of visits."""
        self.order.append("visits")
        if not torch.equal(events, self.reads):
            self.fail("the numbers of visits are taken from other events than the step's")
        return torch.arange(events.shape[-1])

    def axon(self, memb: torch.Tensor, counts: torch.Tensor, weight: torch.Tensor, events: torch.Tensor,
             visits: torch.Tensor) -> None:
        self._operation("axon", memb, counts)
        self.weights.append(weight)
        self.rows.append(events)
        self.visited.append(int(visits))

    def bias(self, memb: torch.Tensor, counts: torch.Tensor, bias: torch.Tensor) -> None:
        self._operation("bias", memb, counts)
        if not torch.equal(bias.to(torch.float64).expand_as(self.held.added), self.held.added):
            self.held.fail("kernel_bias", 0, "the bias event is not the program's bias")

    def end(self, memb: torch.Tensor, counts: torch.Tensor) -> None:
        self._operation("end", memb, counts)
        self._compare()
        counts.copy_(self.fires.reshape(counts.shape))

    def close(self) -> None:
        """After the fold: a step that never ended was not compared."""
        if self.order[-1:] != ["end"]:
            self.fail(f"a step runs {self._run_lengths()} and does not end")

    # -- the comparison with the plan ----------------------------------------------------------------------------------
    def _compare(self) -> None:
        axons, biased = int(self.reads.shape[-1]), bool(self.held.added.any())
        want = ["update", "visits", *["axon"] * axons, *(["bias"] if biased or "bias" in self.order else []), "end"]
        if self.order != want:
            self.fail(f"a step runs {self._run_lengths()}, the plan {axons} axon rows, "
                      f"{'the bias' if biased else 'no bias'} and one end")
            return
        for r, (row, weight) in enumerate(zip(self.rows, self.weights)):
            column = self.reads[..., r:r + 1]
            if tuple(row.shape) != tuple(column.shape) or not torch.equal(row, column):
                self.fail(f"the axon operation of rank {r} is not given the events of row {r}: received "
                          f"{self._name(row)}, the program reads {self._name(column)}")
                return
            if not torch.equal(weight.to(torch.float64).expand_as(self.held.weights[..., r]), self.held.weights[..., r]):
                self.fail(f"the axon operation of rank {r} is not given the weights of row {r}")
                return
        if self.visited != list(range(axons)):
            self.fail(f"the axon operations take the numbers of visits of rows {self.visited[:6]}")

    def _run_lengths(self) -> str:
        parts: List[List[Any]] = []
        for name in self.order[1:]:
            if parts and parts[-1][0] == name:
                parts[-1][1] += 1
            else:
                parts.append([name, 1])
        return ", ".join(f"{name} x{count}" for name, count in parts) or "no operation"

    def _name(self, events: torch.Tensor) -> str:
        """What the first differing core receives on a row."""
        flat = events.reshape(events.shape[0], -1).to(torch.float64)
        return self.held.names.read(flat[:, 0], self.held.input_rows)
