"""Grids behind host operations: the sites (``host`` in the declared quantizer state), their installation on the model and
the names a shape-only walk prices. The rounding is part of the host operation (``ComputeOpMapper.round_output``), so the
model's forward, the IR and every executor carry it."""

from __future__ import annotations

from typing import Any, Collection, Dict, FrozenSet, Mapping

from mimarsinan.mapping.mappers.compute_op_mapper import ComputeOpMapper
from mimarsinan.mapping.support.quantizer_state_schema import (
    EntryGridDeclaration,
    QuantizerState,
    QuantizerStateError,
    load_quantizer_state,
)
from mimarsinan.models.nn.activations.value_quantizer import DeclaredBoundaryGrid, ValueGridQuantizer


def host_operations(model_repr: Any) -> Dict[str, ComputeOpMapper]:
    """{FX node name: mapper} of every operation outside the crossbars (on the host unless a lane absorbs it), refused
    by name where two carry one name."""
    order, _, _ = model_repr._ensure_exec_graph()
    found: Dict[str, ComputeOpMapper] = {}
    for node in order:
        if isinstance(node, ComputeOpMapper) and node.name is not None:
            if found.setdefault(str(node.name), node) is not node:
                raise QuantizerStateError(f"two operations carry the FX node name {node.name!r}")
    return found


def host_grid_names(config: Mapping[str, Any]) -> FrozenSet[str]:
    """The host operations whose output the declared quantizer state rounds."""
    state = load_quantizer_state(config.get("quantizer_state"))
    return frozenset() if state is None else frozenset(state.host_grids)


def _quantizer(entry: EntryGridDeclaration, bits: int, sha256: str) -> ValueGridQuantizer:
    """The declared grid as the host rounds on it: a code range from 0 is the unsigned lane grid of ``bits``."""
    low, high = entry.codes if entry.codes is not None else (None, None)
    quantizer = ValueGridQuantizer(bits)
    quantizer.declare(DeclaredBoundaryGrid(scale=entry.scale, bits=bits, offset=entry.offset, rounding=entry.rounding,
                                           code_min=low, code_max=high, state_sha256=sha256, unsigned_dac=True))
    return quantizer


def declare_host_grids(model: Any, state: QuantizerState, activation_bits: int, on_chip: Collection[int]) -> int:
    """Install each declared grid behind its host operation; the number installed. ``on_chip``: ``id`` of every
    operation a lane absorbs, whose grid is the lane's. A name that is no host operation is refused."""
    if not state.host_grids:
        return 0
    operations = host_operations(model.get_mapper_repr())
    for name, entry in state.host_grids.items():
        node = operations.get(name)
        if node is None or id(node) in on_chip:
            raise QuantizerStateError(f"quantizer_state declares a host grid at {name!r}, which "
                                      + ("is no host operation's FX node name" if node is None else
                                         "runs on the cores: its grid is its lane's readout range"))
        node.round_output(_quantizer(entry, int(activation_bits), state.sha256))
    return len(state.host_grids)
