"""The pass planner's answers: one segment's composed passes and the program's."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from mimarsinan.mapping.layout.layout_types import (
    LayoutSoftCoreSpec,
)
from mimarsinan.mapping.support.pipelined_multiplexing import (
    WavefrontPlan)
from mimarsinan.mapping.support.schedule.residency_composition import (
    ResidencyComposition)


def resident_passes(pass_count: int, *, policy_applied: bool) -> Tuple[bool, ...]:
    """Which passes of ONE segment execute on already-programmed weights.

    The residency composition streams one shared bank over its passes: pass 0 programs the banks and every later pass
    places a SUBSET of the same (bank, region) geometry — verified core-by-core in ``mark_bank_residency`` — so it sends
    no weight payload and pays no per-core programming. Any other composition (the capacity split) places different
    weights each pass and reprograms all of them. Core INIT is not credited either way: a pass resets its cores' neuron
    state whether or not the weights stayed.
    """
    return tuple(bool(policy_applied) and index > 0 for index in range(int(pass_count)))


def compute_schedule_sync_count(per_segment_passes: Dict[int, int]) -> int:
    """Sync barriers from scheduled passes: a segment with N passes needs N-1 barriers."""
    return sum(max(n - 1, 0) for n in per_segment_passes.values())


@dataclass(frozen=True)
class SegmentPassPlan:
    """One segment's composed passes and how they were composed."""

    pass_lists: Tuple[Tuple[LayoutSoftCoreSpec, ...], ...]
    feasible: bool
    residency_applied: bool
    #: [W02] Under position multiplexing, per pass: True where it programs its weights (a run's first pass).
    run_heads: Optional[Tuple[bool, ...]] = None
    #: [U-F4] Under pipelined position multiplexing, the wavefront composition (groups, each spec's pass).
    wavefront: Optional[WavefrontPlan] = None
    #: [thru:w2] Under a declared ``batch_pipeline_slots``: B, and per pass the input slot of each of its specs
    #: (``pass_lists[q][k]`` serves input slot ``input_slots[q][k]``). None undeclared (one input per run).
    slots: Optional[int] = None
    input_slots: Optional[Tuple[Tuple[int, ...], ...]] = None

    @property
    def pass_count(self) -> int:
        return len(self.pass_lists)

    @property
    def resident_flags(self) -> Tuple[bool, ...]:
        if self.run_heads is not None:
            return tuple(not head for head in self.run_heads)
        return resident_passes(self.pass_count, policy_applied=self.residency_applied)


@dataclass(frozen=True)
class ProgramPassPlan:
    """Every segment's plan, in segment order — the program the chip runs."""

    segments: Tuple[Tuple[int, SegmentPassPlan], ...]
    budget: int
    residency: Optional[ResidencyComposition] = None  # [E85] set under a declared residency_plan
    #: [resident] The allotment of the layer copies the program was planned with (per perceptron index, the copies of
    #: each of its banks), under a declared ``layer_copies``; None undeclared.
    copies: Optional[Dict[int, int]] = None

    @property
    def feasible(self) -> bool:
        return all(plan.feasible for _, plan in self.segments)

    @property
    def pass_lists(self) -> Tuple[Tuple[LayoutSoftCoreSpec, ...], ...]:
        return tuple(
            chunk for _, plan in self.segments for chunk in plan.pass_lists
        )

    @property
    def resident_flags(self) -> Tuple[bool, ...]:
        return tuple(
            flag for _, plan in self.segments for flag in plan.resident_flags
        )

    @property
    def per_segment_passes(self) -> Dict[int, int]:
        return {
            sid: max(plan.pass_count, 1) for sid, plan in self.segments
        }

    @property
    def total_pass_count(self) -> int:
        return sum(self.per_segment_passes.values())

    @property
    def sync_count(self) -> int:
        return compute_schedule_sync_count(self.per_segment_passes)

    def infeasible_segments(self) -> Tuple[int, ...]:
        return tuple(sid for sid, plan in self.segments if not plan.feasible)
