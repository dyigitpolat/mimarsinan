"""The declaration rules of the pass plan's keys (``residency_plan``, ``multiplexed_layers``) and the refusals of the
plans they declare: read where a key enters (``ChipCapabilities``) and where a plan is selected; re-exported by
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
