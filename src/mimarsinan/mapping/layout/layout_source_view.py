"""Deferred-allocation shape descriptor duck-typing as a numpy object-array of ``IRSource``.

A view's cells are one program of numpy structural operations (reshape, transpose, basic indexing, stack,
concatenation) over its producers' outputs. The program does not read the cells, so it runs in either of two
encodings (``CellEncoding``): ``IRSource`` objects (``np.asarray(view)``, what numpy code reads) and int64 cell codes
(``cell_codes``, one code per ``IRSource``: ``mapping/ir/source.py``). Cell ``k`` of the codes is the code of cell
``k`` of the objects, for every operation, because both run the same program. A view keeps its codes once made
(read-only; a basic index or a reshape of a parent's codes is a numpy view of them), so a reader of many slices of
one producer pays for the producer's outputs once, where the objects pay for them on every read.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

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

    def of(self, view: "LayoutSourceView") -> np.ndarray:
        raise NotImplementedError


class _SourceObjects(CellEncoding):
    """``IRSource`` objects, made anew on every read (their index ints shared, ``shared_indices``)."""

    def leaf(self, node_id: int, size: int) -> np.ndarray:
        arr = np.empty(size, dtype=object)
        indices = shared_indices(size)
        for i in range(size):
            arr[i] = IRSource(node_id, indices[i])
        return arr

    def of(self, view: "LayoutSourceView") -> np.ndarray:
        return view._materialiser(self)


class _CellCodes(CellEncoding):
    """Cell codes, made once per view (``LayoutSourceView.cell_codes``)."""

    def leaf(self, node_id: int, size: int) -> np.ndarray:
        return cell_codes(node_id, np.arange(size, dtype=np.int64))

    def of(self, view: "LayoutSourceView") -> np.ndarray:
        return view.cell_codes()


SOURCE_OBJECTS: CellEncoding = _SourceObjects()
CELL_CODES: CellEncoding = _CellCodes()
#: A view's program: its array in the encoding it is given.
Materialiser = Callable[[CellEncoding], np.ndarray]


class LayoutSourceView:
    """Duck-typed numpy object-array of ``IRSource`` that defers allocation."""

    __slots__ = ("_shape", "_size", "_node_ids", "_materialiser", "_codes")

    def __init__(
        self,
        shape: tuple[int, ...],
        node_ids: Iterable[int],
        materialiser: Materialiser,
    ) -> None:
        self._shape = tuple(int(d) for d in shape)
        size = 1
        for d in self._shape:
            size *= d
        self._size = size
        self._node_ids = frozenset(int(n) for n in node_ids)
        self._materialiser = materialiser
        self._codes: np.ndarray | None = None

    @classmethod
    def from_producer(
        cls,
        *,
        producer_node_id: int,
        shape: tuple[int, ...] | Sequence[int],
    ) -> "LayoutSourceView":
        """Canonical view for one softcore / compute-op's outputs.

        Materialises to ``IRSource(producer_node_id, i)`` for flat index ``i``
        reshaped to ``shape``.
        """
        shape_t = tuple(int(d) for d in shape)
        size = 1
        for d in shape_t:
            size *= d
        node_id = int(producer_node_id)

        def _materialise(cells: CellEncoding) -> np.ndarray:
            return cells.leaf(node_id, size).reshape(shape_t)

        node_ids = (node_id,) if node_id >= 0 else ()
        return cls(shape_t, node_ids, _materialise)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def size(self) -> int:
        return self._size

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(object)

    @property
    def T(self) -> "LayoutSourceView":
        return self.transpose()

    def __len__(self) -> int:
        if not self._shape:
            raise TypeError("len() of 0-d LayoutSourceView")
        return self._shape[0]

    def reshape(self, *shape) -> "LayoutSourceView":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        new_shape = self._resolve_shape(shape)
        parent = self
        return LayoutSourceView(
            new_shape, self._node_ids,
            lambda cells: cells.of(parent).reshape(new_shape),
        )

    def flatten(self) -> "LayoutSourceView":
        parent = self
        size = self._size
        return LayoutSourceView(
            (size,), self._node_ids,
            lambda cells: cells.of(parent).reshape(size),
        )

    def ravel(self) -> "LayoutSourceView":
        return self.flatten()

    def copy(self) -> "LayoutSourceView":
        return LayoutSourceView(self._shape, self._node_ids, self._materialiser)

    def transpose(self, axes: Sequence[int] | None = None) -> "LayoutSourceView":
        if axes is None:
            axes_t: tuple[int, ...] = tuple(range(self.ndim))[::-1]
        else:
            axes_t = tuple(int(a) for a in axes)
        new_shape = tuple(self._shape[a] for a in axes_t)
        parent = self
        return LayoutSourceView(
            new_shape, self._node_ids,
            lambda cells: cells.of(parent).transpose(axes_t),
        )

    def __getitem__(self, idx) -> "LayoutSourceView | IRSource | np.ndarray":
        if isinstance(idx, int) and self.ndim == 1:
            return self._materialise_cell((idx,))
        if isinstance(idx, tuple) and all(isinstance(i, int) for i in idx) \
                and len(idx) == self.ndim:
            return self._materialise_cell(idx)
        items = idx if isinstance(idx, tuple) else (idx,)
        if not all(i is None or isinstance(i, (int, slice)) for i in items):
            # Integer-array (advanced) indexing, e.g. an unpadded conv's patch
            # gather: materialised under numpy's rule, as ``np.pad`` already
            # materialises the view a padded conv gathers from.
            return self._materialiser(SOURCE_OBJECTS)[idx]

        new_shape = self._resolve_getitem_shape(idx)
        parent = self
        return LayoutSourceView(
            new_shape, self._node_ids,
            lambda cells: cells.of(parent)[idx],
        )

    def cell_codes(self) -> np.ndarray:
        """The view's cells as int64 cell codes (``mapping/ir/source.py``), in the view's shape: cell ``k`` is the
        code of ``np.asarray(self)``'s cell ``k``. Made once and kept (read-only)."""
        codes = self._codes
        if codes is None:
            codes = self._materialiser(CELL_CODES)
            codes.flags.writeable = False
            self._codes = codes
        return codes

    def __array__(self, dtype=None) -> np.ndarray:
        arr = self._materialiser(SOURCE_OBJECTS)
        if dtype is not None and arr.dtype != dtype:
            arr = arr.astype(dtype)
        return arr

    def __iter__(self):
        for cell in self._materialiser(SOURCE_OBJECTS).ravel():
            yield cell

    def _materialise_cell(self, idx: tuple[int, ...]) -> IRSource:
        arr = self._materialiser(SOURCE_OBJECTS)
        return arr[idx]

    def _resolve_shape(self, shape: Iterable[int]) -> tuple[int, ...]:
        shape_t = tuple(int(d) for d in shape)
        unknown = [i for i, d in enumerate(shape_t) if d == -1]
        if len(unknown) > 1:
            raise ValueError(
                "LayoutSourceView.reshape: can only specify one unknown dim"
            )
        if not unknown:
            known = 1
            for d in shape_t:
                known *= d
            if known != self._size:
                raise ValueError(
                    f"LayoutSourceView.reshape: cannot reshape size "
                    f"{self._size} into {shape_t}"
                )
            return shape_t
        idx = unknown[0]
        known = 1
        for d in shape_t:
            if d != -1:
                known *= d
        if known == 0 or self._size % known != 0:
            raise ValueError(
                f"LayoutSourceView.reshape: cannot reshape size "
                f"{self._size} into {shape_t}"
            )
        return shape_t[:idx] + (self._size // known,) + shape_t[idx + 1:]

    def _resolve_getitem_shape(self, idx) -> tuple[int, ...]:
        """Shape of ``self[idx]`` without materialising; supports int / slice / None tuples."""
        if not isinstance(idx, tuple):
            idx = (idx,)
        result: list[int] = []
        dim_iter = iter(self._shape)
        for item in idx:
            if item is None:
                result.append(1)
                continue
            try:
                size = next(dim_iter)
            except StopIteration as exc:
                raise IndexError(
                    f"LayoutSourceView: too many indices for shape "
                    f"{self._shape}"
                ) from exc
            if isinstance(item, int):
                continue
            if isinstance(item, slice):
                start, stop, step = item.indices(size)
                if step > 0:
                    length = max(0, (stop - start + step - 1) // step)
                else:
                    length = max(0, (start - stop - step - 1) // (-step))
                result.append(length)
                continue
            raise TypeError(
                f"LayoutSourceView: unsupported index element {item!r}"
            )
        for remaining in dim_iter:
            result.append(remaining)
        return tuple(result)


from mimarsinan.mapping.layout.layout_source_view_ops import (
    concat_source_views,
    node_ids_of,
    stack_source_views,
    total_size,
)

__all__ = [
    "CELL_CODES",
    "CellEncoding",
    "LayoutSourceView",
    "SOURCE_OBJECTS",
    "concat_source_views",
    "node_ids_of",
    "stack_source_views",
    "total_size",
]

