"""The two encodings a ``LayoutSourceView``'s program runs in: ``IRSource`` objects or int64 cell codes."""

from __future__ import annotations

from typing import Any, Callable
import numpy as np
from mimarsinan.mapping.ir import IRSource
from mimarsinan.mapping.ir.source import cell_codes


#: One int object per index value, shared by every materialised ``IRSource`` (coverage W9), as Python shares its own
#: small ints: an IR holds about one source per input-source entry, and a fresh index int cost each one 32 B more. The
#: table grows to the largest view materialised in the process and is never shrunk (8 B + 32 B per index).
_INDEX_INTS: list = []


def shared_indices(size: int) -> list:
    """The shared int objects ``0 .. size - 1`` (at least; the table may be longer)."""
    if len(_INDEX_INTS) < size:
        _INDEX_INTS.extend(range(len(_INDEX_INTS), size))
    return _INDEX_INTS


class CellEncoding:
    """How a view's cells are made: ``leaf`` a producer's outputs (flat), ``of`` a view's whole array."""

    def leaf(self, node_id: int, size: int) -> np.ndarray:
        raise NotImplementedError

    def of(self, view: Any) -> np.ndarray:
        raise NotImplementedError


class _SourceObjects(CellEncoding):
    """``IRSource`` objects, made anew on every read (their index ints shared, ``shared_indices``)."""

    def leaf(self, node_id: int, size: int) -> np.ndarray:
        arr = np.empty(size, dtype=object)
        indices = shared_indices(size)
        for i in range(size):
            arr[i] = IRSource(node_id, indices[i])
        return arr

    def of(self, view: Any) -> np.ndarray:
        return view._materialiser(self)


class _CellCodes(CellEncoding):
    """Cell codes, made once per view (``LayoutSourceView.cell_codes``)."""

    def leaf(self, node_id: int, size: int) -> np.ndarray:
        return cell_codes(node_id, np.arange(size, dtype=np.int64))

    def of(self, view: Any) -> np.ndarray:
        return view.cell_codes()


SOURCE_OBJECTS: CellEncoding = _SourceObjects()


CELL_CODES: CellEncoding = _CellCodes()


#: A view's program: its array in the encoding it is given.
Materialiser = Callable[[CellEncoding], np.ndarray]
