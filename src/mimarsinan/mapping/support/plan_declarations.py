"""The declaration rules of the pass plan's keys (``residency_plan``, ``multiplexed_layers``, [thru:w2] the batch
pipeline's, [resident] ``layer_copies``, [partition] ``wavefront_group_ends``, ``products_per_barrier``,
``unshared_layers_share_passes``), of the batch's order (``group_serves_batch``), of the walk's ``split_wide_layers``, and the refusals of the plans they declare: read where a key enters (``ChipCapabilities``) and
where a plan is selected; re-exported by ``mapping.platform.mapping_structure``."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.platform.platform_constraints import (
    PER_AXON, PER_SYNAPSE, SIGN_GRANULARITY_FIELD, pool_sign_granularity)
from mimarsinan.mapping.support.period_census import RESIDENCY_STEP_RULES, STEP_INDEX


#: The products a core may compute between two barriers (``support/barrier_intervals.py``).
PRODUCTS_PER_BARRIER = "products_per_barrier"
#: A layer whose weights serve one instance joins the wavefront groups (``support/wavefront_groups.py``).
UNSHARED_LAYERS = "unshared_layers_share_passes"
#: Each load of weights serves the whole batch before the next load (``support/batch_order.py``).
GROUP_SERVES_BATCH = "group_serves_batch"


class ResidencyPlanError(ToolchainRefusal, ValueError):
    """A declared ``residency_plan`` the toolchain cannot plan or execute exactly; the message names why."""


class PoolAdmissionError(ResidencyPlanError):
    """[W03] The declared core pool does not admit a composition: a phase does not pack on the declared counts, or a
    pass cannot hold the other passes' pinned cores beside its own (the floor then tries the next r)."""


class PositionMultiplexingError(ToolchainRefusal, ValueError):
    """A declared ``position_multiplexing`` the toolchain cannot plan or execute exactly; the message names why."""


class BatchPipelineError(PositionMultiplexingError):
    """[thru:w2] A declared ``batch_pipeline_slots`` the chip or the toolchain cannot serve; the message names why."""


class WideLayerSplitError(ToolchainRefusal, ValueError):
    """A declared ``split_wide_layers`` the toolchain cannot map; the message names why."""


#: The cut of a layer too wide for the chip (``support/wide_layers.py``), and the layer-to-core-type rule it refuses:
#: the walk cuts by the whole pool, and the rule binds a layer to some of its core types.
SPLIT_WIDE_LAYERS_KEY, CORE_TYPE_RULE_KEY = "split_wide_layers", "layer_core_types"


def refuse_wide_layer_split(value: Any, allow_scheduling: Any, layer_core_types: Any = None) -> None:
    """The one rule of ``split_wide_layers``: a yes or no, on a chip that runs several passes, without a layer-to-type
    rule."""
    if value is None:
        return
    if not isinstance(value, bool):
        raise WideLayerSplitError(f"{SPLIT_WIDE_LAYERS_KEY} must be a bool, got {value!r}")
    if value and not allow_scheduling:
        raise WideLayerSplitError(f"{SPLIT_WIDE_LAYERS_KEY} runs the parts of one layer in different passes: it needs "
                                  "allow_scheduling")
    if value and layer_core_types is not None:
        raise WideLayerSplitError(f"{SPLIT_WIDE_LAYERS_KEY} cuts a layer by the cores of the whole chip, and "
                                  f"{CORE_TYPE_RULE_KEY} binds layers to some of its core types: refused together")


def refuse_kernel_sharing_on_signed_rows(position_multiplexing: Any, cores: Sequence[Any]) -> None:
    """One stored copy of a kernel serves its output positions in turn, and a chip that packs per axon (one weight sign
    per input row, ``pool_sign_granularity``'s fold) places the signed rows of every position for itself, so no position
    reads a shared copy there: a declared ``position_multiplexing`` is refused by name (both doors, the capability, the
    builder), never planned with one copy per position."""
    typed = [c for c in cores or () if isinstance(c, Mapping)]
    if not position_multiplexing or pool_sign_granularity(typed) != PER_AXON:
        return
    axon = [i for i, c in enumerate(cores) if isinstance(c, Mapping) and c.get(SIGN_GRANULARITY_FIELD) == PER_AXON]
    raise PositionMultiplexingError(
        f"position_multiplexing shares one stored copy of a kernel between its output positions, and cores {axon} declare "
        f"{SIGN_GRANULARITY_FIELD} '{PER_AXON}': there every position places signed rows of its own, so no kernel can be "
        f"shared; refused (declare '{PER_SYNAPSE}' on every core type, or no position_multiplexing)")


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


def products_between_barriers(declared: Any, pipelined_multiplexing: Any) -> Optional[int]:
    """The one rule of a declared ``products_per_barrier``: the products D >= 2 a core may compute between two
    barriers, None where every pass ends with a barrier (undeclared, or 1); a malformed value refuses by name, as
    does one without the wavefront groups whose passes share the barriers."""
    if declared is None:
        return None
    if not _whole(declared) or declared < 1:
        raise PositionMultiplexingError(f"{PRODUCTS_PER_BARRIER} must be an integer >= 1, got {declared!r}")
    if not pipelined_multiplexing:
        raise PositionMultiplexingError(f"{PRODUCTS_PER_BARRIER} lets the passes of pipelined_multiplexing's wavefront "
                                        "groups share a barrier: it needs pipelined_multiplexing")
    return int(declared) if declared > 1 else None


def unshared_layers_join(declared: Any, pipelined_multiplexing: Any) -> bool:
    """The one rule of a declared ``unshared_layers_share_passes``: a yes or no, on the wavefront groups it extends."""
    if declared is not None and not isinstance(declared, bool):
        raise PositionMultiplexingError(f"{UNSHARED_LAYERS} must be a bool, got {declared!r}")
    if declared and not pipelined_multiplexing:
        raise PositionMultiplexingError(f"{UNSHARED_LAYERS} lets a layer whose weights serve one instance join the "
                                        "wavefront groups of pipelined_multiplexing: it needs pipelined_multiplexing")
    return bool(declared)


def one_load_serves_the_batch(declared: Any, pipelined_multiplexing: Any, layer_copies: Any = None) -> bool:
    """The one rule of a declared ``group_serves_batch``: a yes or no, on a plan of wavefront groups whose loads take
    turns on the chip. Under ``layer_copies`` allocation ``resident`` every load stays, so no load ends a turn."""
    if declared is not None and not isinstance(declared, bool):
        raise PositionMultiplexingError(f"{GROUP_SERVES_BATCH} must be a bool, got {declared!r}")
    if declared and not pipelined_multiplexing:
        raise PositionMultiplexingError(f"{GROUP_SERVES_BATCH} runs the whole batch on each wavefront group's load of "
                                        "pipelined_multiplexing: it needs pipelined_multiplexing")
    if declared and layer_copies is not None and layer_copies_declaration(layer_copies)["allocation"] == COPIES_RESIDENT:
        raise PositionMultiplexingError(f"{GROUP_SERVES_BATCH} orders the loads of a batch, and under layer_copies "
                                        "allocation 'resident' every layer stays on the chip: refused")
    return bool(declared)


def refuse_slots_beside_operands(batch_pipeline_slots: Any) -> None:
    """A batch pipeline runs every input of a run on one load, and a dynamic operand bank's payload is another matrix
    for every input: a program with operand cores refuses ``batch_pipeline_slots`` by name (both doors, the planner)."""
    if batch_pipeline_slots is not None:
        raise BatchPipelineError(f"batch_pipeline_slots {batch_pipeline_slots}: the inputs of a run share one load of "
                                 "each pass, and a dynamic operand bank's payload is written anew for every input: "
                                 "refused beside operand cores")


def refuse_batch_loads_beside_operands(group_serves_batch: Any) -> None:
    """Under ``group_serves_batch`` a load serves every input of a batch, and a dynamic operand bank's payload is
    another matrix for every input: a program with operand cores refuses the declaration by name."""
    if group_serves_batch:
        raise BatchPipelineError(f"{GROUP_SERVES_BATCH}: a load serves the whole batch, and a dynamic operand bank's "
                                 "payload is written anew for every input: refused beside operand cores")


def refuse_resident_copies_on_role_pools(allocation: Any, separate_pools: bool) -> None:
    """The resident allotment spends the chip's cores as one pool, so a chip whose operand cores are apart from its
    static ones refuses ``layer_copies`` allocation ``resident`` by name (both doors, the allotment)."""
    if allocation == COPIES_RESIDENT and separate_pools:
        raise PositionMultiplexingError("layer_copies resident spends one pool of cores, and this chip declares operand "
                                        "cores apart from its static cores: refused (declare allocation 'group')")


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


#: [resident] The two allocations of the layer copies: each wavefront group's copies take the chip's free cores with
#: the group alone on it, a reload per group (the owner's rule, the default); or every group's layout, copies
#: included, stays on the chip together for the whole inference.
COPIES_GROUP = "group"
COPIES_RESIDENT = "resident"
COPIES_ALLOCATIONS = (COPIES_GROUP, COPIES_RESIDENT)


def layer_copies_declaration(value: Any) -> dict:
    """[resident] The one rule judging a declared ``layer_copies`` (``{allocation, copies, stationary}``):
    ``allocation`` is ``group`` or ``resident``, ``copies`` (optional) the declared allotment, per perceptron index
    the copies of each of that layer's banks (an integer >= 1, a layer it names not holding fewer), [partition]
    ``stationary`` (optional) the perceptron indices whose copies stay on the chip over every group and batch: under
    ``group`` with the allotment stated, since they take a fixed share of the chip. Returns ``{"allocation": str,
    "copies": {int: int} or None}`` and, where declared, ``"stationary": (int, ...)``, or a refusal by name."""
    if not isinstance(value, Mapping) or set(value) - {"allocation", "copies", "stationary"} or "allocation" not in value:
        raise PositionMultiplexingError("layer_copies must be a mapping {allocation, copies, stationary}, got "
                                        f"{value!r}")
    allocation = value["allocation"]
    if allocation not in COPIES_ALLOCATIONS:
        raise PositionMultiplexingError(f"layer_copies allocation {allocation!r} is not one of "
                                        f"{list(COPIES_ALLOCATIONS)}")
    copies = value.get("copies")
    kept: dict = {}
    if value.get("stationary") is not None:
        kept["stationary"] = _layer_indices("layer_copies stationary", value["stationary"])
        if allocation != COPIES_GROUP or copies is None:
            raise PositionMultiplexingError("layer_copies stationary keeps the named layers' copies on the chip beside "
                                            "the other layers' groups: it needs allocation 'group' and the copies "
                                            "stated (under 'resident' every layer stays)")
    if copies is None:
        return {"allocation": str(allocation), "copies": None}
    if not isinstance(copies, Mapping):
        raise PositionMultiplexingError(f"layer_copies copies must map perceptron indices to copies, got {copies!r}")
    out: dict = {}
    for layer, count in copies.items():
        try:
            index = int(layer)
        except (TypeError, ValueError):
            index = -1
        if isinstance(layer, bool) or index < 0 or str(index) != str(layer).strip():
            raise PositionMultiplexingError(f"layer_copies copies names {layer!r}, not a perceptron index")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise PositionMultiplexingError(f"layer_copies copies of layer {index} must be an integer >= 1, "
                                            f"got {count!r}")
        if index in out:
            raise PositionMultiplexingError(f"layer_copies copies names layer {index} twice")
        out[index] = int(count)
    return {"allocation": str(allocation), "copies": dict(sorted(out.items())), **kept}


def stationary_layers(layer_copies: Any) -> Tuple[int, ...]:
    """[partition] The layers a declared ``layer_copies`` keeps on the chip over every group and batch; () without."""
    return () if layer_copies is None else layer_copies_declaration(layer_copies).get("stationary", ())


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
    return _layer_indices("multiplexed_layers", value)


def _layer_indices(name: str, value: Any) -> Tuple[int, ...]:
    """A declared set of layers (``name``) as sorted, distinct perceptron indices, or a refusal by name."""
    if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__iter__"):
        raise PositionMultiplexingError(f"{name} must be a list of perceptron indices, got {value!r}")
    layers = list(value)
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in layers):
        raise PositionMultiplexingError(f"{name} must hold perceptron indices (integers >= 0), "
                                        f"got {layers!r}")
    if len(set(layers)) != len(layers):
        raise PositionMultiplexingError(f"{name} names a layer twice: {layers!r}")
    return tuple(sorted(layers))


def wavefront_group_ends_declaration(value: Any) -> Tuple[int, ...]:
    """[partition] The one rule judging a declared ``wavefront_group_ends``: the program's levels (numbered from 0,
    segment by segment) after which a wavefront group ends, in increasing order, or a refusal by name."""
    if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__iter__"):
        raise PositionMultiplexingError(f"wavefront_group_ends must be a list of program levels, got {value!r}")
    ends = list(value)
    if any(not _whole(i) or i < 0 for i in ends) or any(b <= a for a, b in zip(ends, ends[1:])):
        raise PositionMultiplexingError("wavefront_group_ends must hold program levels (integers >= 0) in increasing "
                                        f"order, each once, got {ends!r}")
    return tuple(ends)
