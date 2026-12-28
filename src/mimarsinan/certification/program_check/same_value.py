"""Whether two values that two programs hold in one place are the same: arrays and tensors by their entries, host modules
by type, configuration and state, every other value by its own equality."""

from __future__ import annotations

from types import BuiltinFunctionType, FunctionType, MethodType
from typing import Any, List, Mapping, Tuple

import numpy as np
import torch

#: Kinds that name one object of the code, which every copy of a program shares: their identity is their equality.
NAMED = (type, FunctionType, BuiltinFunctionType)


def _values_equal(a, b) -> bool:
    def flat(v):
        return np.asarray(v.detach().cpu() if hasattr(v, "detach") else v, dtype=np.float64)
    try:
        x, y = flat(a), flat(b)
    except (TypeError, ValueError):
        return a is b
    return x.shape == y.shape and bool(np.array_equal(x, y))


def _same_value(a, b) -> bool:
    """A host op's parameter in the deployment and the identity program: the same object, or a module of the same
    type, configuration and state (a deep copy of the program copies its host modules), the states compared on the
    CPU: a GPU session's program holds its host modules on the accelerator, the identity its copies on the CPU."""
    if a is b:
        return True
    if isinstance(a, torch.nn.Module) or isinstance(b, torch.nn.Module):
        if type(a) is not type(b) or a.extra_repr() != b.extra_repr():
            return False
        sa, sb = a.state_dict(), b.state_dict()
        return sa.keys() == sb.keys() and all(torch.equal(sa[k].detach().cpu(), sb[k].detach().cpu()) for k in sa)
    if isinstance(a, (np.ndarray, torch.Tensor)) or isinstance(b, (np.ndarray, torch.Tensor)):
        return _values_equal(a, b)
    try:
        return bool(a == b)
    except (TypeError, ValueError, RuntimeError):  # an incomparable value is not the same parameter
        return False


def _without_equality(value: Any) -> bool:
    """Whether ``value`` is equal to itself alone, so that a copy of it reads as another value."""
    if isinstance(value, Mapping):
        return any(map(_without_equality, value.values()))
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(map(_without_equality, value))
    if isinstance(value, MethodType):  # bound to an object that a copy of the program copies
        return True
    return type(value).__eq__ is object.__eq__ and not isinstance(value, NAMED)


def _unread(a: Any, b: Any) -> bool:
    """Whether two unequal values may still be the same: their type gives no equality of values, or its raises."""
    if type(a) is not type(b) or isinstance(a, (torch.nn.Module, np.ndarray, torch.Tensor)):
        return False
    try:
        bool(a == b)
    except (TypeError, ValueError, RuntimeError):
        return True
    return _without_equality(a)


def compare_params(mine: Mapping[str, Any], theirs: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """A host op's parameters in two programs: False where one differs, else True and those that cannot be compared."""
    if set(mine) != set(theirs):
        return False, []
    unequal = [k for k in mine if not _same_value(mine[k], theirs[k])]
    unread = [k for k in unequal if _unread(mine[k], theirs[k])]
    return len(unread) == len(unequal), sorted(unread)
