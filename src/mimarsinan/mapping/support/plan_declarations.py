"""The declaration rules of the pass plan's keys (``residency_plan``, ``multiplexed_layers``, [thru:w2] the batch
pipeline's) and the refusals of the plans they declare: read where a key enters (``ChipCapabilities``) and where a plan is selected; re-exported by
``mapping.platform.mapping_structure``."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.support.period_census import RESIDENCY_STEP_RULES, STEP_INDEX


class ResidencyPlanError(ToolchainRefusal, ValueError):
    """A declared ``residency_plan`` the toolchain cannot plan or execute exactly; the message names why."""


class PoolAdmissionError(ResidencyPlanError):
    """[W03] The declared core pool does not admit a composition: a phase does not pack on the declared counts, or a
    pass cannot hold the other passes' pinned cores beside its own (the floor then tries the next r)."""


class PositionMultiplexingError(ToolchainRefusal, ValueError):
    """A declared ``position_multiplexing`` the toolchain cannot plan or execute exactly; the message names why."""


class BatchPipelineError(PositionMultiplexingError):
    """[thru:w2] A declared ``batch_pipeline_slots`` the chip or the toolchain cannot serve; the message names why."""


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def refuse_batch_slots(batch_pipeline_slots: Any, carry_input_slots: Any, pipelined_multiplexing: Any) -> None:
    """[thru:w2] The one rule of the batch pipeline's keys, read by the capability and by the one pass planner: B
    inputs share the passes of pipelined multiplexing's wavefront groups, so B needs ``pipelined_multiplexing``, and
    the chip states how many inputs' carried values it holds at once (``carry_input_slots``): a chip that states none
    refuses B by name, and a B above it is refused by name. The chip's statement alone changes nothing."""
    if carry_input_slots is not None and not (_whole(carry_input_slots) and carry_input_slots >= 1):
        raise BatchPipelineError(f"carry_input_slots must be an integer >= 1, got {carry_input_slots!r}")
    if batch_pipeline_slots is None:
        return
    if not (_whole(batch_pipeline_slots) and batch_pipeline_slots >= 2):
        raise BatchPipelineError(f"batch_pipeline_slots must be an integer >= 2, got {batch_pipeline_slots!r}")
    if not pipelined_multiplexing:
        raise BatchPipelineError("batch_pipeline_slots streams B inputs through the wavefront groups of "
                                 "pipelined_multiplexing: it needs pipelined_multiplexing")
    if carry_input_slots is None:
        raise BatchPipelineError(f"batch_pipeline_slots {batch_pipeline_slots}: the chip states no carry_input_slots "
                                 "(how many inputs' carried values it holds at once), so the batch pipeline is refused")
    if batch_pipeline_slots > carry_input_slots:
        raise BatchPipelineError(f"batch_pipeline_slots {batch_pipeline_slots} is above the chip's carry_input_slots "
                                 f"{carry_input_slots} (the inputs whose carried values it holds at once): refused")


def refuse_layers_with_copies(multiplexed_layers: Any, layer_replication: Any, batch_pipeline_slots: Any = None
                              ) -> None:
    """[merge] The per-layer mask ``multiplexed_layers`` (deploy-opt) and the throughput branch's layer copies
    (``layer_replication``) and batch pipeline (``batch_pipeline_slots``) were each planned, built and certified
    without the other. Their joint program (a wavefront group's copies beside levels of one copy per position, a slot
    turn of an unshared level) has no exactness test on either branch, so a declaration of both is refused by name
    until one is written; either alone plans as on its own branch."""
    if multiplexed_layers is None:
        return
    if layer_replication:
        raise PositionMultiplexingError("multiplexed_layers and layer_replication are declared together: their joint "
                                        "program is not tested on this tree, so the combination is refused; declare "
                                        "one of them")
    if batch_pipeline_slots is not None:
        raise BatchPipelineError("multiplexed_layers and batch_pipeline_slots are declared together: their joint "
                                 "program is not tested on this tree, so the combination is refused; declare one "
                                 "of them")


def residency_declaration(value: Any) -> Tuple[str, Optional[int]]:
    """The one rule judging a declared ``residency_plan`` (``{step, index}``): its (rule, index), or a refusal by
    name. Read where the key enters (``ChipCapabilities``) and where a step is selected (``ResidencySelection``)."""
    if not isinstance(value, Mapping) or set(value) - {"step", "index"}:
        raise ResidencyPlanError(f"residency_plan must be a mapping {{step, index}}, got {value!r}")
    rule, index = value.get("step"), value.get("index")
    if rule not in RESIDENCY_STEP_RULES:
        raise ResidencyPlanError(f"residency_plan step {rule!r} is not one of {list(RESIDENCY_STEP_RULES)}")
    if (rule == STEP_INDEX) != (index is not None):
        raise ResidencyPlanError(f"residency_plan index is required iff step is 'index', got {dict(value)!r}")
    if index is not None and (isinstance(index, bool) or not isinstance(index, int) or index < 0):
        raise ResidencyPlanError(f"residency_plan index must be an integer >= 0, got {index!r}")
    return str(rule), index


def multiplexed_layers_declaration(value: Any) -> Tuple[int, ...]:
    """The one rule judging a declared ``multiplexed_layers``: the sorted, distinct perceptron indices whose banks
    share one copy under position multiplexing, or a refusal by name."""
    if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__iter__"):
        raise PositionMultiplexingError(f"multiplexed_layers must be a list of perceptron indices, got {value!r}")
    layers = list(value)
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in layers):
        raise PositionMultiplexingError(f"multiplexed_layers must hold perceptron indices (integers >= 0), "
                                        f"got {layers!r}")
    if len(set(layers)) != len(layers):
        raise PositionMultiplexingError(f"multiplexed_layers names a layer twice: {layers!r}")
    return tuple(sorted(layers))
