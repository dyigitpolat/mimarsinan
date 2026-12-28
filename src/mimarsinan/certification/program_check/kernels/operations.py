"""The tensor operations of a kernel, recorded while it runs, and whether each acts on every neuron and image apart.

``recorded_operations`` returns what a call applied to its arguments and to everything computed from them: the
operation, its operands by name (an argument's own name, else the place of the operation that made it) and its plain
numbers. A program without a branch on a value repeats the same record for every input, so equal records are equal
functions. ``ELEMENTWISE`` operations compute each element of their result from the elements at the same place of their
operands, whose shapes align on their last axes. A refusal (``sites.NUMBER_SITES``) may read more: it writes nothing and
no other operation reads what it computed."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mimarsinan.certification.program_check.value_flow.recorder import NUMBERS, PACKAGE, tensors_of
from mimarsinan.certification.program_check.value_flow.sites import NUMBER_SITES, Site

#: Operations that compute each element from the elements at its place.
ELEMENTWISE = frozenset((
    "_to_copy abs abs_ add add_ alias bitwise_and bitwise_not bitwise_or ceil clamp clamp_ clamp_max clamp_min clamp_min_ "
    "copy_ detach div div_ eq floor floor_ ge gt le logical_and logical_not logical_or lt masked_fill masked_fill_ mul "
    "mul_ ne neg ones_like round round_ rsub sign sub sub_ trunc where zeros_like").split())

#: An operand that is neither an argument nor computed from one.
FOREIGN = "a tensor of its own"


@dataclass(frozen=True)
class Operation:
    """One recorded operation: its operands and plain numbers in the order of its arguments, the shape it returns, and
    whether a refusal applied it."""

    name: str
    operands: Tuple[Any, ...]
    numbers: Tuple[Any, ...]
    shape: Tuple[int, ...]
    refuses: bool

    def with_numbers(self, numbers: Tuple[Any, ...]) -> "Operation":
        return Operation(self.name, self.operands, numbers, self.shape, self.refuses)


def _plain(tree: Any) -> List[Any]:
    """The numbers, types and flags of an operation's arguments, containers opened."""
    kind = type(tree)
    if kind is tuple or kind is list:
        return [item for part in tree if not isinstance(part, torch.Tensor) for item in _plain(part)]
    if kind is int or kind is float or kind is bool or kind is str:
        return [tree]
    if isinstance(tree, dict):
        return [item for key in sorted(tree) for item in [key, *_plain(tree[key])]]
    return [] if isinstance(tree, torch.Tensor) else [str(tree)]


def _site() -> Optional[Site]:
    """The innermost toolchain function outside this module."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_globals.get("__name__", "")
        if name.startswith(PACKAGE) and name != __name__:
            return name[len(PACKAGE):].replace(".", "/") + ".py", frame.f_code.co_name
        frame = frame.f_back
    return None


class _Recording(TorchDispatchMode):
    def __init__(self, arguments: Mapping[str, torch.Tensor]) -> None:
        super().__init__()
        self.operations: List[Operation] = []
        self._names: Dict[int, Any] = {id(t): name for name, t in arguments.items()}
        self._held: List[torch.Tensor] = list(arguments.values())   # an address is not reused while it names a tensor

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        read = tensors_of((args, kwargs))
        out = func(*args, **kwargs)
        operands = tuple(self._names.get(id(t), FOREIGN) for t in read)
        results = tensors_of(out)
        self.operations.append(Operation(
            func.__name__.split(".")[0], operands, tuple(_plain((args, kwargs))),
            tuple(results[0].shape) if results else (), _site() in NUMBER_SITES))
        for tensor in results:
            if id(tensor) not in self._names:
                self._names[id(tensor)] = len(self.operations) - 1
                self._held.append(tensor)
        return out


def recorded_operations(call: Callable[[], Any], **arguments: torch.Tensor) -> List[Operation]:
    """What ``call`` applies to tensors, its ``arguments`` by their names."""
    with _Recording(arguments) as recording:
        call()
    return recording.operations


def relative(operations: List[Operation], first: int) -> List[Operation]:
    """The record with the places of its own results counted from ``first``."""
    return [Operation(o.name, tuple(p - first if isinstance(p, int) else p for p in o.operands), o.numbers, o.shape,
                      o.refuses) for o in operations]


def mixing(operations: List[Operation], shape: Tuple[int, ...], *,
           written: Tuple[str, ...] = ()) -> Tuple[Optional[str], Optional[str]]:
    """``(what mixes, what is not read)``: the first operation by which another neuron, another image or a refusal could
    enter the result on neurons of ``shape``, or that writes an argument other than ``written``; and the first one that
    ``ELEMENTWISE`` does not hold."""
    refusals = {k for k, o in enumerate(operations) if o.refuses}
    for o in operations:
        if o.refuses:
            if o.name.endswith("_") and not isinstance(o.operands[0], int):
                return f"a refusal writes with {o.name}", None
            continue
        if any(p in refusals for p in o.operands if isinstance(p, int)):
            return f"{o.name} reads what a refusal computed", None
        if FOREIGN in o.operands:
            return f"{o.name} reads a tensor that is no argument", None
        if o.name in NUMBERS:
            return f"{o.name} turns a value into a number", None
        if o.name.endswith("_") and isinstance(o.operands[0], str) and o.operands[0] not in written:
            return f"{o.name} writes the argument {o.operands[0]!r}", None
        if o.name not in ELEMENTWISE:
            return None, f"{o.name} is no elementwise operation that the check knows"
        if any(a not in (1, b) for a, b in zip(o.shape[::-1], shape[::-1])) or len(o.shape) > len(shape):
            return f"{o.name} returns shape {o.shape} on neurons of shape {shape}", None
    return None, None
