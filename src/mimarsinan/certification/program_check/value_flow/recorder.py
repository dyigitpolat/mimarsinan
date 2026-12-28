"""Every operation an executor applies to a value that depends on the input, recorded while it runs (condition
``value-flow``).

A value is any tensor whose storage an operation wrote from a value; the raw input is the first. Outside the declared
kernels (``sites``) only a copy may touch one, no value may be the index of a copy, and no value may become a Python
number or a shape but at the listed sites. The Python code of an executor reads a value only through such a conversion,
so a run without one takes the same path for every input: its moves are those of the run on source names."""

from __future__ import annotations

import contextlib
import io
import sys
from collections import Counter
from types import CodeType, FrameType
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from mimarsinan.certification.program_check.value_flow.sites import (
    HOST_KERNEL, NUMBER_SITES, REPEAT_SITES, Site, declared,
)

PACKAGE = "mimarsinan."
#: Copies, views, casts and constant writes: what an executor may do to a value anywhere.
MOVES = frozenset((
    "_reshape_alias _to_copy _unsafe_view alias cat clone contiguous copy_ detach empty_like expand fill_ gather index "
    "index_copy_ index_fill_ index_put_ index_select lift_fresh new_zeros ones_like permute repeat reshape select slice "
    "split split_with_sizes squeeze stack t transpose unbind unsqueeze view zero_ zeros_like").split())
#: Where a copy takes its index, by argument position: a value there steers the copy.
INDEX_ARGUMENT = {"gather": 2, "index": 1, "index_copy_": 2, "index_fill_": 2, "index_put_": 1, "index_select": 2}
#: Operations whose result is a Python number or whose shape depends on the values.
NUMBERS = frozenset(("_local_scalar_dense _unique2 allclose argwhere bincount equal is_nonzero item masked_select nonzero "
                     "unique unique_consecutive unique_dim").split())
#: Argument types that hold no tensor.
_PLAIN = frozenset((bool, int, float, str, torch.dtype, torch.device))
#: The count of held storages from which the freed ones are dropped.
SWEEP_FROM = 4096
#: Python conversions that read a tensor's memory without an operation.
RAW_READS = frozenset(("__array__", "__dlpack__", "numpy", "tolist"))


def tensors_of(tree: Any) -> List[torch.Tensor]:
    """The tensors of an operation's arguments or result, containers opened (``tree_leaves``' tensors in its order; a
    tensor, a number and a plain list, tuple or dict, which are nearly all of them, need no registry walk)."""
    if isinstance(tree, torch.Tensor):
        return [tree]
    kind = type(tree)
    if tree is None or kind in _PLAIN:
        return []
    if kind is tuple or kind is list or kind is dict:
        return [t for leaf in (tree.values() if kind is dict else tree) for t in tensors_of(leaf)]
    return [leaf for leaf in tree_leaves(tree) if isinstance(leaf, torch.Tensor)]


class ValueRecorder(TorchDispatchMode):
    """Counts the operations on values by site and keeps the ones no declaration covers."""

    def __init__(self) -> None:
        super().__init__()
        self._values: Dict[int, StorageWeakRef] = {}
        self._sweep_at = SWEEP_FROM
        self._functions: Dict[Tuple[int, int], Tuple[CodeType, Dict[str, Any], Optional[Site]]] = {}
        self.moves = 0
        self.kernels: Counter = Counter()
        self.numbers: Counter = Counter()
        self.undeclared: Counter = Counter()

    def holds(self, tensor: torch.Tensor) -> bool:
        held = self._values.get(tensor.untyped_storage()._cdata)
        return held is not None and not held.expired()

    def mark(self, tensor: torch.Tensor) -> None:
        storage = tensor.untyped_storage()
        if storage._cdata not in self._values:   # the weak reference keeps the address from being reused
            self._values[storage._cdata] = StorageWeakRef(storage)
            if len(self._values) >= self._sweep_at:
                self._forget_dead_values()

    def _forget_dead_values(self) -> None:
        """Drop the references of freed storages: an address one held is reused by a storage no value reached until it
        is marked. Run when the count has doubled, so its time stays proportional to the marks."""
        self._values = {address: held for address, held in self._values.items() if not held.expired()}
        self._sweep_at = max(SWEEP_FROM, 2 * len(self._values))

    def release(self) -> None:
        """Drop the storages the run held; the counts stay."""
        self._values, self._functions = {}, {}

    def site(self) -> Tuple[Optional[Site], int, bool]:
        """The innermost toolchain function on the stack, its line, and whether a host op's kernel runs above it."""
        frame, found, line = sys._getframe(1), None, 0
        while frame is not None:
            mine = self._function(frame)
            if mine is not None:
                if mine == HOST_KERNEL:
                    return found or mine, line, True
                if found is None:
                    found, line = mine, frame.f_lineno
            frame = frame.f_back
        return found, line, False

    def _function(self, frame: FrameType) -> Optional[Site]:
        """The toolchain function a frame runs, None for any other code and for this module's. Known by the identity of
        its code and module (both held): two modules' equal functions are equal code objects."""
        code, module = frame.f_code, frame.f_globals
        known = self._functions.get((id(code), id(module)))
        if known is None:
            name = module.get("__name__", "")
            site = ((name[len(PACKAGE):].replace(".", "/") + ".py", code.co_name)
                    if name.startswith(PACKAGE) and name != __name__ else None)
            known = self._functions[(id(code), id(module))] = (code, module, site)
        return known[2]

    def _record(self, name: str, *, number: bool) -> None:
        found, line, host = self.site()
        module, function = found or ("outside the toolchain", "")
        if host:
            self.kernels[("host kernel", "", "")] += 1
        elif number:
            allowed = (module, function) in NUMBER_SITES or (module, function) in REPEAT_SITES
            (self.numbers if allowed else self.undeclared)[(module, function, f"{name} at line {line}")] += 1
        elif declared(module, function, name):
            self.kernels[(module, function, name)] += 1
        else:
            self.undeclared[(module, function, f"{name} at line {line}")] += 1

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        read = [t for t in tensors_of((args, kwargs)) if self.holds(t)]
        out = func(*args, **kwargs)
        if not read:
            return out
        name = func.__name__.split(".")[0]
        at = INDEX_ARGUMENT.get(name)
        steered = at is not None and len(args) > at and any(self.holds(t) for t in tensors_of(args[at]))
        if name in NUMBERS:
            self._record(name, number=True)
        elif name in MOVES and not steered:
            self.moves += 1
        else:
            self._record(f"{name} indexed by a value" if steered else name, number=False)
        for tensor in tensors_of(out):
            self.mark(tensor)
        if name.endswith("_") and args and isinstance(args[0], torch.Tensor):
            self.mark(args[0])
        return out


class _RawReads(TorchFunctionMode):
    """Catches the conversions that hand a value's memory to Python without an operation."""

    def __init__(self, recorder: ValueRecorder) -> None:
        super().__init__()
        self.recorder = recorder

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if getattr(func, "__name__", "") in RAW_READS and args and isinstance(args[0], torch.Tensor) \
                and self.recorder.holds(args[0]):
            self.recorder._record(func.__name__, number=True)
        return func(*args, **(kwargs or {}))


@contextlib.contextmanager
def recorded(*values: torch.Tensor) -> Iterator[ValueRecorder]:
    """The operations on ``values`` and on everything computed from them inside the block."""
    recorder = ValueRecorder()
    for value in values:
        recorder.mark(value)
    try:
        with recorder, _RawReads(recorder), contextlib.redirect_stdout(io.StringIO()):
            yield recorder
    finally:
        recorder.release()
