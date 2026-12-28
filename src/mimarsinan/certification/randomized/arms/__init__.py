"""X3a arms: the hypothesis-on arm and one hypothesis-off arm per exercisable hypothesis, one field each."""

from __future__ import annotations

from mimarsinan.certification.randomized.arms.arm import (
    Arm as Arm,
    _patched as _patched,
    scaled as scaled,
)
from mimarsinan.certification.randomized.arms.switches import (
    UNCONSTRAINED_THRESHOLD as UNCONSTRAINED_THRESHOLD,
    _ANY_THRESHOLD as _ANY_THRESHOLD,
    _values_classes as _values_classes,
    _threshold_unconstrained as _threshold_unconstrained,
    _latency_unchecked as _latency_unchecked,
    _latest_resident_latency as _latest_resident_latency,
    one_latency_unrefused as one_latency_unrefused,
    _own_pass_timing as _own_pass_timing,
    _own_start_steps as _own_start_steps,
    _no_delivery_delays as _no_delivery_delays,
    _latency_order as _latency_order,
    _latency_order_walks as _latency_order_walks,
    _base_depth_groups as _base_depth_groups,
    _coalescing_unleveled as _coalescing_unleveled,
    _position_keyed_rotation as _position_keyed_rotation,
)
from mimarsinan.certification.randomized.arms.registry import (
    ON as ON,
    ON_SCHEDULED as ON_SCHEDULED,
    BOUNDARY_ANALYTICAL as BOUNDARY_ANALYTICAL,
    ON_VALUES as ON_VALUES,
    ON_LONG_WINDOW as ON_LONG_WINDOW,
    ON_SIGN_SPLIT as ON_SIGN_SPLIT,
    ON_SIGN_SPLIT_SCHEDULED as ON_SIGN_SPLIT_SCHEDULED,
    ON_TTFS_OFFLOAD as ON_TTFS_OFFLOAD,
    ON_BATCH_PIPELINE as ON_BATCH_PIPELINE,
    ON_PARTITION as ON_PARTITION,
    ON_LEAK_SHIFT as ON_LEAK_SHIFT,
    ON_LEAK_STEP as ON_LEAK_STEP,
    LEAK_FAULTS as LEAK_FAULTS,
    ON_EVENT as ON_EVENT,
    ON_EVENT_LEAK_SHIFT as ON_EVENT_LEAK_SHIFT,
    ON_EVENT_LEAK_STEP as ON_EVENT_LEAK_STEP,
    EVENT_FAULTS as EVENT_FAULTS,
    _SCHEDULED as _SCHEDULED,
    _CO_RESIDENT as _CO_RESIDENT,
    _MODEL_LEVEL as _MODEL_LEVEL,
    ARMS as ARMS,
    HYPOTHESIS_ARMS as HYPOTHESIS_ARMS,
    SINGLE_CONDITION_ARMS as SINGLE_CONDITION_ARMS,
)
