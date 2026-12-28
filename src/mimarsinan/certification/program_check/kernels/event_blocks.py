"""The operations of a per-event core's update, recorded through the deployment's own fold: an axon operation is as many
copies of one block as it has visits, and each block computes every neuron of every image apart."""

from __future__ import annotations

from typing import Any, List, Tuple

import torch

from mimarsinan.certification.program_check.kernels.operations import Operation, mixing, recorded_operations, relative
from mimarsinan.certification.program_check.value_flow.recorder import NUMBERS

VISITS, UNREAD = "event_visits", "unread_operation"
Finding = Tuple[str, str]


class RecordedStep:
    """Stands before the operations of one step (``models/spiking/serial/event_update``) and records each."""

    def __init__(self) -> None:
        self.update: Any = None
        self.calls: List[Tuple[str, List[Operation]]] = []
        #: The operations after which the object that holds them was another than before.
        self.changed: List[str] = []

    def event_update(self, update: Any) -> "RecordedStep":
        self.update = update
        return self

    def _record(self, name: str, call: Any, **arguments: torch.Tensor) -> Any:
        out: List[Any] = []
        before = {key: id(value) for key, value in vars(self.update).items()}
        self.calls.append((name, recorded_operations(lambda: out.append(call(*arguments.values())),
                                                     **arguments, threshold=self.update.threshold)))
        if {key: id(value) for key, value in vars(self.update).items()} != before:
            self.changed.append(name)
        return out[0]

    def visits(self, events: torch.Tensor) -> torch.Tensor:
        return self._record("visits", self.update.visits, events=events)

    def axon(self, memb: torch.Tensor, counts: torch.Tensor, weight: torch.Tensor, events: torch.Tensor,
             visits: torch.Tensor) -> None:
        self._record("axon", self.update.axon, memb=memb, counts=counts, weight=weight, events=events, visits=visits)

    def bias(self, memb: torch.Tensor, counts: torch.Tensor, bias: torch.Tensor) -> None:
        self._record("bias", self.update.bias, memb=memb, counts=counts, bias=bias)

    def end(self, memb: torch.Tensor, counts: torch.Tensor) -> None:
        self._record("end", self.update.end, memb=memb, counts=counts)


#: The arguments that an operation writes: the neurons' membranes and the spikes of the step.
WRITTEN = ("memb", "counts")


def _apart(operations: List[Operation], shape: Tuple[int, ...], what: str) -> List[Finding]:
    mixes, unread = mixing(operations, shape, written=WRITTEN)
    return ([(VISITS, f"{what}: {mixes}")] if mixes else []) + ([(UNREAD, f"{what}: {unread}")] if unread else [])


def _one_sum(operations: List[Operation], what: str) -> List[Finding]:
    """An event enters a neuron only through the sum with its membrane: that sum is the first operation on the membrane,
    no later one reads the weight, the events or the bias again, and the spikes are only counted. So what an event does
    is a function of one number, which ``event_update`` runs on both sides of each of its steps."""
    at = next((k for k, o in enumerate(operations) if "memb" in o.operands or "counts" in o.operands), len(operations))
    added = operations[at] if at < len(operations) else None
    if added is None or added.name != "add_" or added.operands[0] != "memb" or added.numbers:
        return [(VISITS, f"{what} does not start by adding the event to the membrane")]
    for o in operations[at + 1:]:
        again = [p for p in o.operands if p in ("weight", "events", "bias") or isinstance(p, int) and p < at]
        if again:
            return [(VISITS, f"{what} reads {again[0]!r} again after the sum, in {o.name}")]
        if "counts" in o.operands and (o.name != "add_" or o.operands[0] != "counts"):
            return [(VISITS, f"{what} reads the count of spikes in {o.name}")]
    return []


def record_findings(record: RecordedStep, shape: Tuple[int, ...], most: int) -> List[Finding]:
    """What the record of a step on neurons of ``shape`` breaks, whose axon ``k`` has ``k`` visits up to ``most``."""
    if [name for name, _ in record.calls] != ["visits", *["axon"] * (most + 1), "bias", "end"]:
        return [(VISITS, f"a step calls {[name for name, _ in record.calls][:8]}")]
    if record.changed:
        return [(VISITS, f"the operation {record.changed[0]!r} leaves something behind for the ones after it")]
    (_, visits), *axons, (_, bias), (_, end) = record.calls
    return (_visits(visits, len(shape), most + 1) + _axons([operations for _, operations in axons], shape)
            + _apart(bias, shape, "the bias") + _one_sum(relative(bias, 0), "the bias") + _apart(end, shape, "the end of a step"))


def _visits(operations: List[Operation], rank: int, axons: int) -> List[Finding]:
    """The number of visits of an axon is the largest entry of its events over every image and core."""
    kept = [o for o in operations if not o.refuses]
    first = kept[0] if kept else None
    if (first is None or first.name != "amax" or first.operands != ("events",) or first.shape != (axons,)
            or [n for n in first.numbers if not isinstance(n, bool)] != list(range(rank - 1))
            or any(o.name != "_to_copy" for o in kept[1:])):
        return [(VISITS, f"the numbers of visits are not the most events of each row: {[o.name for o in kept][:6]}")]
    return []


def _axons(records: List[List[Operation]], shape: Tuple[int, ...]) -> List[Finding]:
    """Axon ``k``: one number read, its visits, then ``k`` times the block of axon 1, the events compared with 0, 1, ..."""
    block: List[Operation] = relative(records[1][1:], 1) if len(records) > 1 else []
    masks = [k for k, o in enumerate(block) if "events" in o.operands]
    if len(masks) != 1 or block[masks[0]].name != "gt" or block[masks[0]].numbers != (0,):
        return [(VISITS, "a visit does not compare the events of its row with the visit's number, once")]
    for k, operations in enumerate(records):
        reads, body = operations[:1], operations[1:]
        if [o.name in NUMBERS and o.operands == ("visits",) for o in reads] != [True]:
            return [(VISITS, f"an axon operation of {k} visits does not start with its number of visits")]
        if len(body) != k * len(block):
            return [(VISITS, f"an axon operation of {k} visits applies {len(body)} operations, {k} times "
                             f"{len(block)} are owed")]
        for visit in range(k):
            at = visit * len(block)
            mine = relative(body[at:at + len(block)], 1 + at)
            want = [o.with_numbers((visit,)) if i == masks[0] else o for i, o in enumerate(block)]
            if mine != want:
                i = next(i for i, (a, b) in enumerate(zip(mine, want)) if a != b)
                return [(VISITS, f"visit {visit} of {k} applies {mine[i].name}{mine[i].numbers} on "
                                 f"{mine[i].operands}, the first visit {want[i].name}{want[i].numbers} on "
                                 f"{want[i].operands}")]
    return _apart(block, shape, "a visit") + _one_sum(block, "a visit")
