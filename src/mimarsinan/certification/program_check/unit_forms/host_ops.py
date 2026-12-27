"""Two properties of a deployment's host ops that hold by declaration: each runs one sample at a time
(``host-per-sample``), and each operand payload is written on its bank's own grid (``payload-width``)."""

from __future__ import annotations

from typing import Any, Mapping

from mimarsinan.certification.program_check.report import ASSUMED_CONDITION, ConditionResult
from mimarsinan.certification.program_check.view import ProgramView
from mimarsinan.mapping.support.host_kernel_evaluation import PER_SAMPLE, declared_evaluation
from mimarsinan.models.nn.activations.value_quantizer import ValueGridQuantizer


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


def _writes_on_grid(op: Any, bits: int) -> bool:
    """Whether the op's kernel ends in the clamp of a grid of at most ``bits`` bits."""
    module = (getattr(op, "params", None) or {}).get("module")
    return isinstance(module, ValueGridQuantizer) and module.activation_bits <= int(bits)


def check_payload_width(delta: ProgramView, result: ConditionResult) -> None:
    """Established where every bound bank's write ends in its own payload grid's clamp; any other write leaves the width
    of its codes to the operand certificate, by name."""
    bindings: Mapping[int, Any] = delta.bindings or {}
    ops = {int(s.compute_op.id): s.compute_op for _, _, s in delta.hosts if s.compute_op is not None}
    result.checked = len(bindings)
    open_ = sorted(int(b) for b, held in bindings.items()
                   if not _writes_on_grid(ops.get(int(held.source_node_id)), int(held.payload_bits)))
    if open_:
        result.status = ASSUMED_CONDITION
        result.note = f"the codes of operand bank(s) {open_[:6]} are bounded by the sampled operand certificate only"
