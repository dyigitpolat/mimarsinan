"""The guards an off arm disables and the harness settings, each one replaced toolchain function."""

from __future__ import annotations

import contextlib
import functools
from typing import Any, Dict, Iterator
import torch
import mimarsinan.chip_simulation.ttfs.ttfs_segment as ttfs_segment
from mimarsinan.chip_simulation import stage_wiring
from mimarsinan.chip_simulation.value_run import value_execution
from mimarsinan.mapping.ir import legacy_convert
from mimarsinan.mapping.layout import segmentation
from mimarsinan.mapping.packing import canonical, hybrid_build_scheduled, pass_timing, retimed_levels
from mimarsinan.mapping.platform import core_residency
from mimarsinan.mapping.platform.core_residency import ALL_SINGLETON_NAMES, SingletonProperty, residency_key
from mimarsinan.models.spiking.hybrid.executors import sync_counts
import mimarsinan.spiking.segment_boundary as segment_boundary
from mimarsinan.certification.randomized.arms.arm import _patched


#: H1 off: the hardware core still holds ONE threshold (its first resident's), but packing no longer requires
#: its residents to agree: residency classes ignore the threshold and the residency check accepts any.
UNCONSTRAINED_THRESHOLD = frozenset(ALL_SINGLETON_NAMES - {"threshold"})


_ANY_THRESHOLD = tuple(
    SingletonProperty(p.name, (lambda _a, _b: True) if p.name == "threshold" else p.compare)
    for p in core_residency.CORE_SINGLETON_PROPERTIES)


def _values_classes(constrained=ALL_SINGLETON_NAMES) -> contextlib.AbstractContextManager:
    """Runtime residency classes keyed on the stored values (the layout finalizer's rule), not on the
    source perceptron: the runtime plane's segment subgraphs carry no layout record, so its classes fall
    back to the perceptron (``legacy_convert._residency_class_of``) and no two layers ever share a core."""
    interned: Dict[Any, int] = {}

    def class_of(neural_core, graph, _pi):
        banks = getattr(graph, "weight_banks", None)
        return interned.setdefault(residency_key(neural_core, constrained=constrained, weight_banks=banks),
                                   len(interned))

    return _patched(legacy_convert, "_residency_class_of", class_of)


@contextlib.contextmanager
def _threshold_unconstrained() -> Iterator[None]:
    with _values_classes(UNCONSTRAINED_THRESHOLD), \
            _patched(core_residency, "CORE_SINGLETON_PROPERTIES", _ANY_THRESHOLD):
        yield


def _latency_unchecked() -> contextlib.AbstractContextManager:
    return _patched(canonical, "_read_latency", lambda _obj: None)


def _latest_resident_latency(pl, fused, _label):
    """A hard core whose residents the fused segment runs at several latencies starts at the latest of them
    (ChipLatency's ALAP raise, the timing the base tree ran) instead of being refused."""
    return [max((fused[n] for n in pl.nodes(h)), default=0) for h in range(len(pl.cores))]


def one_latency_unrefused() -> contextlib.AbstractContextManager:
    """G5's one-latency refusal off (``pass_timing._core_latencies``), the H1-latency assertion site on the merged
    tree: its necessity witness runs the co-residency it refuses (``test_witnesses.TestLatentDefects``)."""
    return _patched(pass_timing, "_core_latencies", _latest_resident_latency)


def _refusals_only(stage, pl, fused, *_produced) -> None:
    """A step of the pass projection that keeps its refusals and moves nothing."""
    pass_timing._core_latencies(pl, fused, stage.name)


def _own_start_steps() -> contextlib.AbstractContextManager:
    """R1 off: no pass is pinned at the fused latencies, so its cores start at their own depth in the pass."""
    return _patched(pass_timing, "_pin", _refusals_only)


def _no_delivery_delays() -> contextlib.AbstractContextManager:
    """R2 off: every carried slice is replayed from its producer's first step, whatever its reader's start."""
    return _patched(pass_timing, "_delay", _refusals_only)


@contextlib.contextmanager
def _own_pass_timing() -> Iterator[None]:
    """H5-skew off: the pass projection keeps its refusals but pins no pass at the fused latencies (R1) and replays
    no carried slice at its fused delivery delay (R2), so each pass runs at its own timing (U1 before G5)."""
    with _own_start_steps(), _no_delivery_delays():
        yield


def _latency_order(_sources, latencies):
    """A segment's cores by stored latency, then index: the walk order before R6 (no dependency check)."""
    return sorted(range(len(latencies)), key=lambda i: (int(latencies[i]), i))


@contextlib.contextmanager
def _latency_order_walks() -> Iterator[None]:
    """R6 off: the value, count and TTFS walks and the gated executor's one leveling walk by stored latency."""
    with _patched(value_execution, "dependency_order", _latency_order), _patched(sync_counts, "dependency_order",
            _latency_order), _patched(stage_wiring, "dependency_order", _latency_order), \
            _patched(ttfs_segment, "dependency_order", lambda seg: _latency_order(None, seg.latencies)):
        yield


def _base_depth_groups(original):
    def depth_groups(nodes):
        """The base's rule: no levels for a segment holding any coalescing group (it then runs streamed)."""
        if any(getattr(n, "coalescing_group_id", None) is not None for n in nodes):
            return None
        return original(nodes)
    return depth_groups


@contextlib.contextmanager
def _coalescing_unleveled() -> Iterator[None]:
    """H0 off: a segment holding a coalescing group gets no depth levels (the base tree's ``segment_depth_groups``),
    so a windowed segment holding one runs streamed, at every reader of the rule."""
    groups = _base_depth_groups(segmentation.segment_depth_groups)
    with _patched(segmentation, "segment_depth_groups", groups), \
            _patched(hybrid_build_scheduled, "segment_depth_groups", groups), \
            _patched(retimed_levels, "segment_depth_groups", groups):
        yield


#: R4 off (E1): every dithered comb rotated by its channel's position in the executed unit's stage input (ordered by IR
#: node id) instead of by its channel at unbounded geometry.
_position_keyed_rotation = functools.partial(_patched, segment_boundary, "stage_input_channels",
                                             lambda _mapping, _stage, width, cached=(): torch.arange(int(width)))
