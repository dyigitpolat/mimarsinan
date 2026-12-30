"""Registry entries: the executed residency plan selection, position multiplexing, its pipelined form with its layer
copies and its batch pipeline, its banked reduction cores, and the cut of layers too wide for the chip."""

from __future__ import annotations

from typing import Any

from mimarsinan.chip_simulation.activation_semantics import resolve_activation_semantics
from mimarsinan.chip_simulation.spiking_point import resolve_spiking_point
from mimarsinan.chip_simulation.core_semantics import is_mvm_core_semantics, resolve_core_semantics
from mimarsinan.config_schema.registry.core_type_doors import platform_sharing_errors
from mimarsinan.config_schema.registry.decision_classes import COST_ONLY
from mimarsinan.config_schema.registry.relevance import Relevance as R
from mimarsinan.config_schema.registry.types import (
    Category,
    ConfigKeySchema as _E,
    FieldType as T,
)
from mimarsinan.config_schema.registry.value_schema import RequiredIff, ValueSchema
from mimarsinan.mapping.lanes.ir.reduction_banks import KEY as REDUCTION_BANKS
from mimarsinan.mapping.support.period_census import RESIDENCY_STEP_RULES, STEP_INDEX
from mimarsinan.mapping.support.plan_declarations import CORE_TYPE_RULE_KEY, SPLIT_WIDE_LAYERS_KEY
from mimarsinan.tuning.orchestration.conversion_policy import ConversionPolicy

RESIDENCY_PLAN_SCHEMA = ValueSchema(
    kind=T.JSON,
    fields={
        "step": ValueSchema(kind=T.ENUM, options=RESIDENCY_STEP_RULES, decision_class=COST_ONLY,
                            doc="which residency step executes: passes and pinned set only"),
        "index": ValueSchema(kind=T.INT, low=0, decision_class=COST_ONLY,
                             doc="index of the executed step: passes and pinned set only"),
    },
    required=("step",),
    required_iff=(RequiredIff("index", "step", (STEP_INDEX,)),),
)

ENTRIES = (
    _E("residency_plan", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/schedule/residency_composition", type=T.JSON,
       category=Category.ADVANCED, exposure="user", label="Residency Plan",
       effect="Executes a planned residency step: pinned cores stay programmed across periods",
       doc="Selects the residency plan the scheduled build executes: floor runs the minimum-r "
           "step, stateless the stateless plan, index the step of that index. The plan pins "
           "cores across periods and rewrites the rest; outputs are those of the U1 schedule.",
       value_schema=RESIDENCY_PLAN_SCHEMA, passthrough=True,
       relevant=R.when_true("allow_scheduling"),
       empty_means="U1's pass planner, byte for byte"),
    _E("position_multiplexing", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/position_multiplexing", type=T.BOOL,
       category=Category.ADVANCED, exposure="user", label="Position Multiplexing",
       effect="One copy of each shared weight bank serves its output positions in turn, pass by pass",
       doc="Mapping decision: true holds one copy of every shared weight bank (a conv's kernel, a token-wise "
           "layer's weights) and serves its output positions in turn over passes on that copy, so the chip "
           "commits each weight once per run at the cost of passes, latency and carry; false or absent "
           "gives every position its own copy wherever the chip holds them. Outputs are unchanged. Only false is legal "
           "with pruning and with depth-balancing relays (every LIF run whose recipe arms them): the plan that prices a "
           "deployment before it is built counts neither the compacted copies nor the relay cores.",
       passthrough=True, relevant=R.when_true("allow_scheduling"),
       legal_values=lambda cfg: _multiplexing_legal(cfg),
       empty_means="every position its own copy, the planner byte for byte"),
    _E("pipelined_multiplexing", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/pipelined_multiplexing", type=T.BOOL,
       category=Category.ADVANCED, exposure="user", label="Pipelined Position Multiplexing",
       effect="Layers share passes as a wavefront over the resident copies of their banks",
       doc="Mapping decision under position multiplexing: true lets consecutive layers whose bank copies fit the "
           "declared cores together share passes as a wavefront (a position runs in the first pass after the "
           "positions it reads), each group's first pass loading every copy of the group and every later pass "
           "running on them, so the program costs fewer passes for the same programmed cells and carry; false or "
           "absent runs one level per pass. Outputs are unchanged.",
       passthrough=True, relevant=R.when_true("position_multiplexing"),
       legal_values=lambda cfg: _pipelined_legal(cfg),
       empty_means="one level per pass under position multiplexing, the planner byte for byte"),
    _E("layer_replication", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/pipelined_multiplexing", type=T.BOOL,
       category=Category.ADVANCED, exposure="user", label="Layer Replication",
       effect="A wavefront group's free cores hold more copies of its layers, so each pass serves more positions",
       doc="Mapping decision under pipelined multiplexing: true fills the cores a wavefront group's layout leaves free "
           "with more copies of the group's banks, one at a time to the bank with the most instances per copy while "
           "the layout packs, and each instance runs on its bank's copy that is free earliest, so the program costs "
           "fewer passes for more programmed cells; false or absent keeps one copy per bank. Outputs are unchanged.",
       passthrough=True, relevant=R.when_true("pipelined_multiplexing"),
       legal_values=lambda cfg: _replication_legal(cfg),
       empty_means="one copy per bank, the planner byte for byte"),
    _E("wavefront_group_cores", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/pipelined_multiplexing", type=T.INT,
       category=Category.ADVANCED, exposure="user", label="Wavefront Group Cores",
       effect="One copy of a wavefront group's layers takes at most this many cores, the rest hold copies",
       doc="Mapping decision under layer replication: a wavefront group closes when one copy of its banks no longer "
           "packs on this many cores, so groups end earlier and more of the declared cores hold copies. Outputs are "
           "unchanged.",
       passthrough=True, relevant=R.when_true("layer_replication"), bounds=(1, None),
       empty_means="every declared core"),
    _E("layer_copies", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/resident_copies", type=T.JSON,
       category=Category.ADVANCED, exposure="user", label="Layer Copies",
       effect="The layer copies' allocation (each wavefront group alone, or every group resident together) and the "
              "copies of each layer",
       doc="Mapping decision under layer replication: allocation 'group' lets each wavefront group's copies take the "
           "chip's free cores with the group alone on it, reloaded per group (the fill rule); 'resident' partitions "
           "the chip's cores among the groups so that every group's layout, copies included, stays loaded for the "
           "whole inference and the program writes its weights once. copies (optional) states the allotment: per "
           "perceptron index, the copies of each of that layer's banks (at most one per instance), which replaces "
           "the planner's rule; under 'resident' without it, the planner allots the cores left after one copy of "
           "every group step by step to the group whose passes drop most per added core, while every loading pass "
           "fits the chip side by side. stationary (optional, under 'group' with copies stated) names the layers, by "
           "perceptron index, whose copies stay on fixed cores over every group and every batch: they are written once "
           "and the other layers' groups run in turn on the cores left. The value is judged by one rule "
           "(plan_declarations.layer_copies_declaration), which refuses a malformed one by name. Outputs are "
           "unchanged.",
       passthrough=True, relevant=R.when_true("layer_replication"),
       empty_means="each wavefront group's copies fill the chip alone, the planner byte for byte"),
    _E("wavefront_group_ends", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/wavefront_groups", type=T.INT_LIST,
       category=Category.ADVANCED, exposure="user", label="Wavefront Group Ends",
       effect="The partition of the program into wavefront groups, stated as data: the levels after which a group ends",
       doc="Mapping decision under pipelined multiplexing: the program's dependency levels, numbered from 0 segment by "
           "segment, after which a wavefront group ends, in increasing order; a segment's last level always ends a "
           "group. It replaces the planner's rule (a group ends where one copy of its banks no longer packs) and its "
           "bound wavefront_group_cores. A group whose banks do not pack together, a level that shares no bank inside "
           "a longer group, and a level the program does not have are refused by name. Outputs are unchanged.",
       value_schema=ValueSchema(kind=T.INT_LIST, item=ValueSchema(kind=T.INT, low=0)),
       passthrough=True, relevant=R.when_true("pipelined_multiplexing"),
       empty_means="a group ends where one copy of its banks no longer packs, the planner byte for byte"),
    _E("batch_pipeline_slots", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/pipelined_multiplexing", type=T.INT,
       category=Category.ADVANCED, exposure="user", label="Batch Pipeline Slots",
       effect="A run of the program serves this many inputs, which share the passes of every wavefront group",
       doc="Mapping decision under pipelined multiplexing: a run of the program serves B inputs. The instances of "
           "input 1, then input 2, and so on share each wavefront group's passes, each in the first pass after its own "
           "input's producers on its bank's copy that is free earliest, so a group's start-up passes are paid once "
           "per run; a pass outside every wavefront group runs once per input. The chip must state how many inputs' "
           "carried values it holds at once (carry_input_slots), else B is refused by name, as is a B above it. "
           "Absent, one input per run. Outputs are unchanged.",
       passthrough=True, relevant=R.when_true("pipelined_multiplexing"), bounds=(2, None),
       empty_means="one input per run, the planner byte for byte"),
    _E("products_per_barrier", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/barrier_intervals", type=T.INT,
       category=Category.ADVANCED, exposure="user", label="Products per Barrier",
       effect="A core computes up to this many products between two barriers",
       doc="Mapping decision under pipelined multiplexing: up to D products per core run between two barriers. The "
           "passes between two barriers read no value of one another, and only their first writes weights; the plan "
           "states each pass's barrier interval, the estimate counts the barriers between intervals, and the on-chip "
           "carry buffer holds a value until the interval that reads it last ends. 1 or absent, a barrier ends every "
           "pass. Outputs are unchanged.",
       passthrough=True, relevant=R.when_true("pipelined_multiplexing"), bounds=(1, None),
       empty_means="a barrier ends every pass, the planner byte for byte"),
    _E("unshared_layers_share_passes", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/pipelined_multiplexing", type=T.BOOL,
       category=Category.ADVANCED, exposure="user", label="Unshared Layers Share Passes",
       effect="A layer whose weights serve one instance joins the wavefront groups",
       doc="Mapping decision under pipelined multiplexing: a layer that computes one product per input, as a classifier "
           "does, joins a wavefront group and shares its passes and barriers. Absent or false, it runs in passes of its "
           "own after the group. Outputs are unchanged.",
       passthrough=True, relevant=R.when_true("pipelined_multiplexing"),
       empty_means="such a layer runs in passes of its own, the planner byte for byte"),
    _E("group_serves_batch", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/batch_order", type=T.BOOL,
       category=Category.ADVANCED, exposure="user", label="Group Serves Batch",
       effect="Each load of weights serves the whole batch before the next load",
       doc="Mapping decision under pipelined multiplexing: every run of a batch executes the passes of one load of "
           "weights, then the next load starts, so a load serves all inputs of the batch whatever number a run "
           "overlaps. The values that a later load reads wait outside the chip for the whole batch. Absent or false, "
           "each run of the batch pipeline loads all weights again. Outputs are unchanged.",
       passthrough=True, relevant=R.when_true("pipelined_multiplexing"),
       empty_means="each run of the batch pipeline loads the weights again, the order of the runs byte for byte"),
    _E("carry_input_slots", section="platform_constraints", group="hardware",
       owner="mapping/support/pipelined_multiplexing", type=T.INT,
       category=Category.ADVANCED, exposure="user", label="Carried Input Slots",
       effect="How many inputs' carried values the chip holds at once",
       doc="Chip component: the number of inputs whose values carried between passes the chip holds apart at once. "
           "It admits a batch pipeline of at most this many inputs per run (batch_pipeline_slots); a chip that states "
           "none refuses a declared batch_pipeline_slots by name, and a larger one is refused by name. Stated alone, "
           "it changes nothing.",
       passthrough=True, relevant=R.when_set("batch_pipeline_slots"), bounds=(1, None),
       empty_means="unstated: a declared batch_pipeline_slots is refused by name"),
    _E("carry_buffer_bytes", section="platform_constraints", group="hardware",
       owner="deployment_record/quantities/value_domain", type=T.INT,
       category=Category.ADVANCED, exposure="user", label="On-Chip Carry Buffer (bytes)", unit="B",
       effect="An on-chip buffer holds the values a wavefront group produces and reads itself",
       doc="Chip component: an on-chip carry buffer of this many bytes. A value a pipelined wavefront group produces "
           "and reads itself stays in it (written once, read once) instead of crossing the chip boundary, priced at "
           "the target's e_carry_buffer_per_byte, which the physics must declare with its source or the energy is "
           "refused by name; the buffer leaks and occupies silicon on its declared bytes, filled or not "
           "(p_carry_buffer_static_per_byte and area_carry_buffer_per_byte, each declared with its source or the "
           "energy or the area refused by name); a group whose live carry, sized in the run's domain (values at "
           "activation_bits, or the pass transfer's rasters or counts), exceeds the buffer is refused by name. "
           "Undeclared, every carried value crosses the boundary (off chip), as the chip without one runs it.",
       passthrough=True, relevant=R.when_true("pipelined_multiplexing"), bounds=(1, None),
       empty_means="no on-chip carry buffer: the carry crosses the chip boundary"),
    _E(REDUCTION_BANKS, domain="value", section="platform_constraints", group="mapping_strategy",
       owner="mapping/lanes/ir/reduction_banks", type=T.BOOL,
       category=Category.ADVANCED, exposure="user", label="Shared Reduction Banks",
       effect="A pool lane's reduction cores of one matrix share one bank, served in turn on one copy",
       doc="Mapping decision under position multiplexing: true makes the window groups of each pool lane that hold "
           "one 0/1 matrix and read one producer grid the instances of one shared bank, so the one copy of each bank "
           "serves them in turn over passes (one bank per distinct matrix and grid, not one core per window group): "
           "the chip commits fewer cells and keeps a resident program on fewer cores, at the cost of passes; false or "
           "absent gives every window group its own core. A reduction's reduced cores keep their own weights. "
           "Outputs are unchanged.",
       passthrough=True, relevant=R.when_true("position_multiplexing"),
       legal_values=lambda cfg: _reduction_banks_legal(cfg),
       empty_means="every window group of a pool lane its own core, the lane fusion byte for byte"),
    _E("multiplexed_layers", section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/position_multiplexing", type=T.INT_LIST,
       category=Category.ADVANCED, exposure="user", label="Multiplexed Layers",
       effect="Only the listed layers' weight banks share one copy over passes; every other bank keeps a copy per "
              "position",
       doc="Mapping decision under position multiplexing: the perceptron indices (the IR's layer identity, "
           "perceptron_index) whose shared weight banks hold one copy that serves their output positions in turn "
           "over passes; the instances of every other bank keep one copy per position, rewritten between passes "
           "where the chip does not hold them. A per-layer choice between passes and written cells, which the "
           "batch and the chip's write cost decide. An empty list multiplexes no bank. Outputs are unchanged.",
       value_schema=ValueSchema(kind=T.INT_LIST, item=ValueSchema(kind=T.INT, low=0)),
       passthrough=True, relevant=R.when_true("position_multiplexing"),
       empty_means="every shared bank multiplexed, the planner byte for byte"),
    _E(SPLIT_WIDE_LAYERS_KEY, section="platform_constraints", group="mapping_strategy",
       owner="mapping/support/wide_layers", type=T.BOOL,
       category=Category.ADVANCED, exposure="user", label="Split Wide Layers",
       effect="A convolution that needs more cores than the chip has runs in parts, in different passes",
       doc="Mapping decision: true cuts the kernel of a convolution that no pass of the chip holds along its outputs, "
           "into parts of at most one core's outputs, as a linear layer is cut. Every part reads the whole patch and "
           "the layer's one readout range, and the parts may run in different passes, with a copy per position or with "
           "shared kernels. A kernel that one pass holds stays whole. A layer that needs more cores than the chip has "
           "for a single output stays refused by name. False or absent refuses the wide layer. Outputs are unchanged.",
       passthrough=True, relevant=R.when_true("allow_scheduling"),
       legal_values=lambda cfg: (False,) if cfg.get(CORE_TYPE_RULE_KEY) is not None else (False, True),
       empty_means="every kernel whole, the mapping byte for byte"),
)

#: Declarations whose cores the shape-only plane cannot see: IR elimination compacts bank instances into owned cores
#: (no shared copy on the executed plane), and depth balancing inserts relay cores the layout walk does not record.
_UNSEEN_BY_THE_SHAPE_ONLY_PLANE = ("pruning", "lif_depth_balancing_relays")


def _run_value(cfg, key: str) -> Any:
    """``key`` as the run reads it: the declared value, else the conversion recipe's for the run's mode (the
    ConversionPolicy SSOT that ``recipe_fold`` folds beneath the declarations: the recipe of every per-cycle cascade
    arms the depth-balancing relays), its schedule resolved from the declared variant as the plan resolves it
    ([U-TGAUGE5]: a synchronized timing declaration is no cascade); a value-domain run folds no spiking recipe, and an
    unknown mode (its own schema's keyed error) none."""
    declared = cfg.get(key)
    if declared is not None or is_mvm_core_semantics(resolve_core_semantics(cfg)):
        return declared
    try:
        recipe = ConversionPolicy.derive(resolve_spiking_point(cfg))
    except ValueError:
        return declared
    return recipe.knobs.get(key)


def _multiplexing_legal(cfg):
    """Only false where the run changes the executed cores the shape-only plane plans: both planes refuse it. Each
    such key is judged as the run reads it (``_run_value``; carried minor N1 of the pack verify: a LIF document that
    leaves the relays undeclared runs them). An operand core type (N2) is admitted: the planner decides per segment,
    and a segment holding a dynamic operand bank takes the capacity split. [U-L] Executed pool lanes (WI-5e, class P)
    are admitted: every core the lane fusion inserts carries a layout record of its own
    (``lanes/ir/layout_records.py``), which the multiplexing planner orders by its level in the fused program, and the
    shape-only plane walks the same fused program. On a chip that packs per axon only false: no kernel is shared there
    (``platform_sharing_errors``)."""
    unseen = any(_run_value(cfg, key) for key in _UNSEEN_BY_THE_SHAPE_ONLY_PLANE)
    signed = platform_sharing_errors({**cfg, "position_multiplexing": True, "allow_scheduling": True})
    return (False,) if unseen or signed else (False, True)


def _pipelined_legal(cfg):
    """True only where position multiplexing may be true and the run's executors compose a wavefront pass: the value
    domain, streamed LIF and every TTFS variant; the synchronized LIF variant refuses it by name under every
    lif_window_firing, for two reasons: its recipe arms per-hop re-timing (each level its own unit), and under
    integrate_then_emit one membrane holds a window's charge through its emission window, so a neuron is busy 2T
    cycles an inference and no executor declares a window-end count emission. An unresolvable semantics axis rules
    nothing out here: its own keyed error is the single truth."""
    if True not in _multiplexing_legal(cfg):
        return (False,)
    try:
        windowed = (not is_mvm_core_semantics(resolve_core_semantics(cfg))
                    and resolve_activation_semantics(cfg).mode_id == "lif_sync")
    except ValueError:
        windowed = False
    return (False,) if windowed else (False, True)


def _replication_legal(cfg):
    """True exactly where pipelined multiplexing may be true: the copies are copies of its wavefront groups."""
    return _pipelined_legal(cfg)


def _reduction_banks_legal(cfg):
    """True exactly where position multiplexing may be true: the decision shapes what its one copy serves."""
    return (False,) if True not in _multiplexing_legal(cfg) else (False, True)
