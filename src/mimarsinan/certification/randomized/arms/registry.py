"""The arms by name."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Tuple
from mimarsinan.certification.randomized.instance import (
    ANALYTICAL_TTFS, CASCADED_TTFS, STREAMED_LIF, SYNCHRONIZED_LIF, SYNCHRONIZED_TTFS, VALUE, WINDOWED_LIF,
)
from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK, STEP_LEAK
from mimarsinan.mapping.support.schedule.pass_cut import COLLAPSE, VERBATIM
from mimarsinan.certification.randomized.arms.arm import Arm
from mimarsinan.certification.randomized.arms.leak_switches import (
    _leak_before_the_comparison,
    _leak_per_member_core,
    _membrane_kept_between_windows,
)
from mimarsinan.certification.randomized.arms.switches import (
    _values_classes,
    _threshold_unconstrained,
    _latency_unchecked,
    _own_pass_timing,
    _own_start_steps,
    _no_delivery_delays,
    _latency_order_walks,
    _coalescing_unleveled,
    _position_keyed_rotation,
)


ON = "on"


#: The hypothesis-on arm restricted to scheduled declarations of small core budgets, so passes are exercised.
ON_SCHEDULED = "on_scheduled"


BOUNDARY_ANALYTICAL = "boundary_analytical_ttfs"


#: The hypothesis-on arm under value-keyed runtime residency classes (layers may share cores): a harness
#: setting (``legacy_convert._residency_class_of`` replaced), outside the toolchain-as-shipped line.
ON_VALUES = "on_values_classes"


#: The hypothesis-on arm beyond the declared window range (T in 9-64), scheduled synchronized deployments: a targeted
#: stratum for defects that bind only at long windows (H8's count rebuild), reported apart from the declared range.
ON_LONG_WINDOW = "on_long_window"


#: CL-SG: the hypothesis-on arm with every core type declaring per-axon weight sign (mixed-sign rows split into
#: W+ then W- pairs), declared draws otherwise, and its scheduled twin (small core budgets, so passes are cut).
ON_SIGN_SPLIT = "on_sign_split"


ON_SIGN_SPLIT_SCHEDULED = "on_sign_split_scheduled"


#: Closure fix round (X1): TTFS, the encoder on chip (the first segment reads the raw input), T in 3-12, half per-axon.
ON_TTFS_OFFLOAD = "on_ttfs_offload"


#: [thru:w4] The throughput branch's arm: both base forms of position multiplexing and the four keys of layer copies and
#: the batch pipeline drawn on networks applied at several positions (``batch_arm``), on its own stream.
ON_BATCH_PIPELINE = "on_batch_pipeline"
#: [partition] The same networks with the partition stated as data and layers that stay (``arms/partition``), on its own
#: stream.
ON_PARTITION = "on_partition"


#: The membrane leak's hypothesis-on arms, one per form: relay cores on, small core budgets, over the two semantics
#: that admit a leak; and its faults, each one seeded into the deployment's executor.
ON_LEAK_SHIFT = "on_leak_shift"
ON_LEAK_STEP = "on_leak_step"
LEAK_FAULTS = ("leak-order", "leak-split", "leak-state")


_SCHEDULED = {"allow_scheduling": True, "max_schedule_passes": 8, "count": (1, 4)}


_CO_RESIDENT = {"axons": (32, 64), "neurons": (32, 64), "count": (2, 6), "allow_scheduling": True,
                "max_schedule_passes": 8}


_MODEL_LEVEL = "model level only: "


_LEAKING = (STREAMED_LIF, WINDOWED_LIF)


ARMS: Dict[str, Arm] = {arm.id: arm for arm in (
    Arm(ON, "", ""),
    Arm(ON_SCHEDULED, "", "", declaration=_SCHEDULED, stream=ON_SCHEDULED),
    Arm("H1-theta", "H1-theta", "the singleton set co-residency admits on (the threshold no longer)",
        motifs=("siblings",), declaration=_CO_RESIDENT, setting=_values_classes, switch=_threshold_unconstrained),
    Arm("H1-latency", "H1-latency", "the latency clause of the packing predicate; retired at CL1: the pass "
                                    "projection refuses by name (PassTimingError) every co-residency of two fused "
                                    "latencies the predicate admits, so the off arm runs no deployment that violates "
                                    "it (the hypothesis is asserted at run time)",
        semantics=(STREAMED_LIF, CASCADED_TTFS, SYNCHRONIZED_LIF, WINDOWED_LIF), motifs=("narrow_chain",),
        declaration=_CO_RESIDENT, setting=_values_classes, switch=_latency_unchecked, exercisable=False),
    Arm(ON_VALUES, "", "", declaration=_CO_RESIDENT, motifs=("siblings", "narrow_chain"), setting=_values_classes,
        stream=ON_VALUES),
    Arm(ON_LONG_WINDOW, "", "", semantics=(SYNCHRONIZED_LIF, SYNCHRONIZED_TTFS), declaration=_SCHEDULED,
        stream=ON_LONG_WINDOW, timesteps=(9, 64)),
    Arm(ON_SIGN_SPLIT, "", "", declaration={"sign_split_rate": 1.0}, stream=ON_SIGN_SPLIT),
    Arm(ON_SIGN_SPLIT_SCHEDULED, "", "", declaration={**_SCHEDULED, "sign_split_rate": 1.0},
        stream=ON_SIGN_SPLIT_SCHEDULED),
    Arm(ON_TTFS_OFFLOAD, "", "", semantics=(SYNCHRONIZED_TTFS, CASCADED_TTFS), declaration={"sign_split_rate": 0.5},
        stream=ON_TTFS_OFFLOAD, timesteps=(3, 12), encoding_placement="offload"),
    Arm(ON_BATCH_PIPELINE, "", "", semantics=(VALUE, STREAMED_LIF, CASCADED_TTFS, SYNCHRONIZED_TTFS, ANALYTICAL_TTFS),
        declaration=_SCHEDULED, stream=ON_BATCH_PIPELINE),
    Arm(ON_PARTITION, "", "", semantics=(VALUE, STREAMED_LIF, CASCADED_TTFS, SYNCHRONIZED_TTFS),
        declaration={**_SCHEDULED, "count": (2, 8)}, stream=ON_PARTITION),
    *(Arm(name, "", "", semantics=_LEAKING, motifs=("chain", "skip"), declaration=_SCHEDULED, stream=name, leak=form,
          relay_cores=True) for name, form in ((ON_LEAK_SHIFT, SHIFT_LEAK), (ON_LEAK_STEP, STEP_LEAK))),
    Arm("leak-order", "", "the leak before the comparison: a relay core's charge falls below its threshold",
        semantics=_LEAKING, motifs=("skip", "uneven_branches"), declaration=_SCHEDULED, leak=STEP_LEAK,
        relay_cores=True, switch=_leak_before_the_comparison),
    Arm("leak-split", "", "a leak per member core of a split fan-in: leaking partial sums do not add",
        semantics=_LEAKING, motifs=("wide_fan_in",), declaration={"allow_coalescing": True, "axons": (8, 24)},
        leak=SHIFT_LEAK, relay_cores=True, switch=_leak_per_member_core),
    Arm("leak-state", "", "a window that starts from the membranes the one before it left", semantics=_LEAKING,
        motifs=("chain",), declaration=_SCHEDULED, leak=SHIFT_LEAK, relay_cores=True,
        switch=_membrane_kept_between_windows),
    Arm("H2", "H2", _MODEL_LEVEL + "window coverage relates the identity program to N", exercisable=False),
    Arm("H3", "H3", _MODEL_LEVEL + "terminal overshoot relates the identity program to N", exercisable=False),
    Arm("H4", "H4", _MODEL_LEVEL + "chase completion relates the identity program to N", exercisable=False),
    Arm("H5-collapse", "H5-collapse", "the pass transfer of a streamed run (collapse instead of verbatim)",
        semantics=(STREAMED_LIF,), motifs=("chain",), declaration=_SCHEDULED, transfer=COLLAPSE),
    Arm("H5-collapse/windowed", "H5-collapse", "the pass transfer of a windowed run (verbatim instead of "
                                               "collapse); retired at CL1: every carried wire of a windowed run is "
                                               "read by a level unit that re-encodes its count (G5's R5), and the "
                                               "TTFS and count executors read no transfer, so it changes no output",
        semantics=(WINDOWED_LIF, SYNCHRONIZED_LIF, CASCADED_TTFS, SYNCHRONIZED_TTFS),
        motifs=("chain",), declaration=_SCHEDULED, transfer=VERBATIM, exercisable=False),
    Arm("H5-skew", "H5-skew", "the pass projection's timing (G5's R1 pins and R2 delivery delays): each pass of a "
                              "timing-moving cut at its own timing", semantics=(STREAMED_LIF, CASCADED_TTFS),
        motifs=("skip",), declaration=_SCHEDULED, switch=_own_pass_timing),
    Arm("H6", "H6", _MODEL_LEVEL + "the toolchain's fused core is one exact dot product; no field declares "
                    "a partial-sum width", exercisable=False),
    Arm("H7", "H7", "fire checks at the neuron's own synaptic events in canonical rank order on per-event cores "
                    "(FPGA branch only)", exercisable=False),
    Arm("H8", "H8", "the accumulator bound: partial sums past the executor's exact integer range (2^53 for "
                    "the deployed float64 executors; 2^24 for the arm's declared float32 value counterfactual)",
        motifs=("wide_fan_in",), declaration={"allow_coalescing": True}, scale=(1 << 49) + 1,
        value_scale=(1 << 20) + 1, value_dtype="float32"),
    Arm("H9", "H9", "a stage before its producer reads a missing node and crashes (no silent counterexample "
                    "exists at code level); the stage loop's assertion names it", exercisable=False),
    Arm("H10", "H10", _MODEL_LEVEL + "the code level draws residency_plan from CL1 (its step changes the pass "
                                     "partition and the pinned set), but no executor holds a core's programmed "
                                     "contents across passes, so a broken residency is not observable there",
        exercisable=False),
    Arm("R6", "R6", "the walk order: the value, synchronized LIF count and TTFS segment walks by stored latency "
                    "instead of dependency order; the arm targets a producer and its consumer at one latency",
        semantics=(SYNCHRONIZED_LIF, SYNCHRONIZED_TTFS, VALUE), motifs=("skip",), switch=_latency_order_walks),
    Arm("H0", "H0", "the leveling of a coalescing group as one unit (segment_depth_groups, CL1 fix round): off, a "
                    "windowed segment holding a coalescing group gets no level stages and runs streamed (the base "
                    "tree's rule); the arm targets coalescing under windowed LIF", semantics=(WINDOWED_LIF,),
        motifs=("wide_fan_in",), declaration={"allow_coalescing": True, "axons": (8, 24)},
        switch=_coalescing_unleveled),
    Arm("R4", "R4", "the dithered encode's key (E1): each channel's comb rotated by its position in the executed "
                    "unit's stage input (the rule before E1) instead of its channel at unbounded geometry; the arm "
                    "declares the dithered encode on both programs under windowed LIF (no coalescing)",
        semantics=(WINDOWED_LIF,), motifs=("chain",), declaration={**_SCHEDULED, "allow_coalescing": False},
        phase_dither=True, switch=_position_keyed_rotation),
    Arm(BOUNDARY_ANALYTICAL, "", "boundary row: analytical TTFS evaluates real-valued activations (outside the "
                                 "integer scope by name), measured under the hypothesis-on draws",
        semantics=(ANALYTICAL_TTFS,)),
)}


#: The arms that probe the box's hypotheses (the on arms and the boundary row excluded).
HYPOTHESIS_ARMS = tuple(a for a, arm in ARMS.items() if arm.hypothesis)


def _alone(base: str, condition: str, *, relay_cores: bool, **changes: Any) -> Arm:
    return replace(ARMS[base], id=f"only/{condition}", hypothesis=condition, relay_cores=relay_cores, **changes)


_UNEVEN = ("skip", "uneven_branches")


#: One condition of the exactness theorem switched off, every other as deployed: the record behind one bar each. With
#: relay cores every edge inside a segment spans one step, so a pass needs no pinned start step and no delivery delay,
#: and a switched-off R1 or R2 changes nothing: those two, and R6, are switched off on programs without relay cores.
_ALONE: Tuple[Arm, ...] = (
    *(_alone(condition, condition, relay_cores=True) for condition in ("H0", "H1-theta", "H5-collapse", "R4", "H8")),
    _alone("H5-skew", "R1", relay_cores=False, motifs=_UNEVEN, switch=_own_start_steps,
           off_field="the pinned start steps of a pass (R1), its delivery delays as deployed"),
    _alone("H5-skew", "R2", relay_cores=False, motifs=_UNEVEN, switch=_no_delivery_delays,
           off_field="the delivery delays of carried trains (R2), the start steps as deployed"),
    _alone("R6", "R6", relay_cores=False))


SINGLE_CONDITION_ARMS = tuple(arm.id for arm in _ALONE)


ARMS.update({arm.id: arm for arm in _ALONE})
