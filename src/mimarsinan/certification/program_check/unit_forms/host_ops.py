"""Two properties of a deployment's host ops that hold by declaration: each runs one sample at a time
(``host-per-sample``), and each operand payload is written on its bank's own grid (``payload-width``)."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from mimarsinan.certification.program_check.report import ASSUMED_CONDITION, ConditionResult
from mimarsinan.certification.program_check.unbounded.keys import source_pairs
from mimarsinan.certification.program_check.view import ProgramView
from mimarsinan.mapping.support.host_kernel_evaluation import PER_SAMPLE, declared_evaluation
from mimarsinan.mapping.support.operand_write import OperandWrite
from mimarsinan.mapping.support.value_layouts import placement_value
from mimarsinan.models.nn.activations.integer_law import grid_levels


def check_host_evaluation(delta: ProgramView, result: ConditionResult) -> None:
    """Established where every host op carries ``host_kernel_evaluation = per_sample``: an image's host values are then
    a function of that image alone. Any other op leaves it to the sampled host-kernel replay, by name."""
    ops = [s.compute_op for _, _, s in delta.hosts if s.compute_op is not None]
    batched = [str(getattr(op, "name", op.id)) for op in ops if declared_evaluation(op) != PER_SAMPLE]
    result.checked = len(ops)
    if batched:
        result.status = ASSUMED_CONDITION
        result.note = (f"{len(batched)} of {len(ops)} host op(s) are evaluated on the batch (first {batched[0]}): "
                       "whether an image's values depend on the images beside it is sampled")
    elif ops:
        result.note = f"all {len(ops)} host op(s) are evaluated one sample at a time"


def _reach(delta: ProgramView, node: int) -> Optional[np.ndarray]:
    """Per column of ``node`` the largest magnitude its core's law writes, None where a core without a law holds it."""
    placed = delta.placements.get(int(node), [])
    out = np.full(max((p.col0 + p.cols for p in placed), default=0), np.inf)
    for p in placed:
        law = placement_value(delta.units[p.unit].cores[p.core].core, "readout_law", p.neuron_offset,
                              p.neuron_offset + p.cols)
        if law is None or np.any(getattr(law, "output_offset", 0.0)):
            return None
        out[p.col0:p.col0 + p.cols] = np.maximum(np.abs(law.lo), np.abs(law.hi)) * np.asarray(law.output_step)
    return out if len(out) else None


def _within_grid(delta: ProgramView, op: Any, binding: Any) -> bool:
    """Whether every value ``op`` writes into the bank lies within its payload grid: the write re-snaps onto a grid of
    at most its bits, or hands on the codes of law cores whose range the grid holds."""
    module = (getattr(op, "params", None) or {}).get("module")
    if not isinstance(module, OperandWrite):
        return False
    if module.resnap_bits:
        return max(module.resnap_bits) <= int(binding.payload_bits)
    if binding.payload_step is None:
        return False
    limit = grid_levels(int(binding.payload_bits)) * float(binding.payload_step) * (1.0 + 1e-9)
    first = int(binding.payload_offset)
    sources = np.asarray(op.input_sources, dtype=object).flatten()[first:first + int(np.prod(binding.payload_shape))]
    nodes, index = source_pairs(sources.tolist())
    for node in np.unique(nodes[nodes != -1]).tolist():
        reach = _reach(delta, node)
        if reach is None or bool((reach[index[nodes == node]] > limit).any()):
            return False
    return True


def check_payload_width(delta: ProgramView, result: ConditionResult) -> None:
    """Established where every bound bank's write keeps within its own payload grid by construction; any other write
    leaves the width of its codes to the operand certificate, by name."""
    bindings: Mapping[int, Any] = delta.bindings or {}
    ops = {int(s.compute_op.id): s.compute_op for _, _, s in delta.hosts if s.compute_op is not None}
    result.checked = len(bindings)
    open_ = sorted(int(b) for b, held in bindings.items()
                   if not _within_grid(delta, ops.get(int(held.source_node_id)), held))
    if open_:
        result.status = ASSUMED_CONDITION
        result.note = f"the codes of operand bank(s) {open_[:6]} are bounded by the sampled operand certificate only"
    elif bindings:
        result.note = f"every write of {len(bindings)} operand bank(s) keeps within its payload grid"
