"""``IRSource`` and its columnar wire format.

An ``IRSource`` is a pair of ints, so an object array of them pickles at
~27.7 B per axon where two int32 columns cost 8 — and the real vehicle carries
~9.4M of them. Encoding is lossless by construction and refuses anything that
is not a pure ``IRSource`` array, so a mixed array degrades to the object form
instead of silently losing entries.

In memory an ``IRSource`` is slotted (coverage W9): 48 B per object instead of
152 B with an instance dict (Python 3.10), the IR holding about one object per
input-source entry. A pickle written before the slots (an instance-dict state)
still loads (``__setstate__``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "CELL_CODE_SHIFT", "IRSource", "cell_code_indices", "cell_code_nodes", "cell_codes", "cell_codes_of",
    "decode_ir_sources",
    "encode_ir_sources", "is_encoded_ir_sources",
]

_TAG = "ir_sources_v1"


@dataclass(slots=True)
class IRSource:
    """Input source: node output, off (-1), network input (-2), or always-on (-3)."""
    node_id: int
    index: int

    def __setstate__(self, state) -> None:
        """A slot state ``(None, {field: value})``, or a legacy instance-dict state ``{field: value}``."""
        slots = state[1] if isinstance(state, tuple) else state
        for key, value in slots.items():
            object.__setattr__(self, key, value)

    def is_off(self) -> bool:
        return self.node_id == -1

    def is_input(self) -> bool:
        return self.node_id == -2

    def is_always_on(self) -> bool:
        return self.node_id == -3


#: The cell code of an ``IRSource``: one int64, ``node_id * 2**32 + index``. Equal codes are equal sources, and a
#: code's node id is ``code >> CELL_CODE_SHIFT`` (an arithmetic shift, so the negative sentinels decode too). Codes
#: cover a node id in the int32 range and an index in [0, 2**32); ``cell_codes`` refuses any other source by name.
CELL_CODE_SHIFT = 32
_INDEX_SPAN = 1 << CELL_CODE_SHIFT
_NODE_SPAN = 1 << 31


def cell_codes(node_ids, indices) -> np.ndarray:
    """The int64 cell codes of the sources ``(node_ids[k], indices[k])`` (broadcast as numpy broadcasts)."""
    nodes = np.asarray(node_ids, dtype=np.int64)
    index = np.asarray(indices, dtype=np.int64)
    if nodes.size and (int(nodes.min()) < -_NODE_SPAN or int(nodes.max()) >= _NODE_SPAN):
        raise ValueError("cell_codes: a node id outside the int32 range has no cell code")
    if index.size and (int(index.min()) < 0 or int(index.max()) >= _INDEX_SPAN):
        raise ValueError("cell_codes: a source index outside [0, 2**32) has no cell code")
    return (nodes << CELL_CODE_SHIFT) + index


def cell_code_nodes(codes) -> np.ndarray:
    """The node id of each cell code."""
    return np.asarray(codes, dtype=np.int64) >> CELL_CODE_SHIFT


def cell_code_indices(codes) -> np.ndarray:
    """The source index of each cell code."""
    return np.asarray(codes, dtype=np.int64) & (_INDEX_SPAN - 1)


def cell_codes_of(cells) -> np.ndarray:
    """The cell codes of an array's ``IRSource`` entries, in flat order; an entry of any other type has no code and
    is left out."""
    sources = [s for s in np.asarray(cells, dtype=object).ravel() if isinstance(s, IRSource)]
    count = len(sources)
    return cell_codes(np.fromiter((s.node_id for s in sources), dtype=np.int64, count=count),
                      np.fromiter((s.index for s in sources), dtype=np.int64, count=count))


def encode_ir_sources(array) -> object:
    """``(tag, shape, node_ids, indices)`` — or ``array`` when it is not pure."""
    if array is None:
        return array
    flat = np.asarray(array).flatten()
    if flat.size and not all(isinstance(s, IRSource) for s in flat):
        return array
    node_ids = np.fromiter((int(s.node_id) for s in flat),
                           dtype=np.int32, count=flat.size)
    indices = np.fromiter((int(s.index) for s in flat),
                          dtype=np.int32, count=flat.size)
    return (_TAG, np.asarray(array).shape, node_ids, indices)


def is_encoded_ir_sources(value) -> bool:
    return (
        isinstance(value, tuple) and len(value) == 4 and value[0] == _TAG
    )


def decode_ir_sources(value):
    """Inverse of :func:`encode_ir_sources`; passes through unencoded input."""
    if not is_encoded_ir_sources(value):
        return value
    _tag, shape, node_ids, indices = value
    sources = [
        IRSource(node_id=int(n), index=int(i))
        for n, i in zip(node_ids.tolist(), indices.tolist())
    ]
    return np.array(sources, dtype=object).reshape(shape)
