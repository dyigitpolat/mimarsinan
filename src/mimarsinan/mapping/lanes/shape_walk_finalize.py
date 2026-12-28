"""What the lane walk rewrites once it has walked: the split banks it refuses and the reduced cores it drops."""

from __future__ import annotations

from typing import Any, Mapping, Set

from mimarsinan.mapping.ir import IRSource
from mimarsinan.mapping.lanes.ir.refusal import LaneFusionError


def refuse_split_banks(mapping: Any, operands: Mapping[int, Mapping[int, IRSource]]) -> None:
    """A bank takes its operand rows once, for every core reading it: each such core is an accumulator of the
    lane with every column given an operand."""
    node_of = {sc: n for n, sc in mapping._node_id_to_softcore_idx.items()}
    banks = {mapping._sc_idx_to_bank_id[mapping._node_id_to_softcore_idx[n]] for n in operands
             if mapping._node_id_to_softcore_idx[n] in mapping._sc_idx_to_bank_id}
    for sc, bank in sorted(mapping._sc_idx_to_bank_id.items()):
        spec = mapping.layout_softcores[sc]
        if bank in banks and len(operands.get(node_of[sc], {})) != int(spec.output_count):
            raise LaneFusionError(f"weight bank {bank} is shared by core {spec.name!r} outside its add lane: "
                                  "one operand row set per bank")


def drop_reduced(mapping: Any, removed: Set[int]) -> None:
    if not removed:
        return
    node_of = {sc: n for n, sc in mapping._node_id_to_softcore_idx.items()}
    kept = [sc for sc in range(len(mapping.layout_softcores)) if node_of[sc] not in removed]
    moved = {sc: i for i, sc in enumerate(kept)}
    mapping.layout_softcores = [mapping.layout_softcores[sc] for sc in kept]
    mapping._node_id_to_softcore_idx = {n: moved[sc] for n, sc in mapping._node_id_to_softcore_idx.items()
                                        if sc in moved}
    for table in ("_sc_idx_to_perceptron_index", "_sc_idx_to_bank_id"):
        setattr(mapping, table, {moved[sc]: v for sc, v in getattr(mapping, table).items() if sc in moved})
    for node in removed:
        for table in ("_node_is_neural", "_node_input_node_ids", "_node_wire_census"):
            getattr(mapping, table).pop(node, None)
    for deps in mapping._node_input_node_ids.values():
        deps.difference_update(removed)
