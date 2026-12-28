"""``LayoutPlan`` -- shape-only placement plan tying segmentation, specs, packing, and stats together."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Any, Dict, List, Optional, Tuple

from mimarsinan.mapping.layout.layout_types import (
    LayoutCoreSnapshot,
    LayoutPackingResult,
)
from mimarsinan.mapping.verification.layout_verification_packing import (
    _empty_stats,
    build_stats_from_packing_result,
)
from mimarsinan.mapping.verification.layout_verification_types import (
    LayoutVerificationStats,
)
from mimarsinan.mapping.verification.verifier import verify_hardware_config


@dataclass(frozen=True)
class LayoutPlan:
    """Shape-only placement plan + derived statistics."""

    feasible: bool
    stats: LayoutVerificationStats
    layout_preview: Optional[dict] = None
    host_side_segment_count: int = 0
    packing_result: Optional[LayoutPackingResult] = None
    schedule_info: Optional[dict] = None
    errors: Tuple[str, ...] = ()
    field_errors: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_hybrid_mapping(
        cls, mapping: Any, core_types: Optional[Sequence[Any]] = None,
    ) -> Optional["LayoutPlan"]:
        """Derive a ``LayoutPlan`` from a compiled ``HybridHardCoreMapping``, feeding
        its per-softcore placement provenance through the shared stats builder so
        deployment and wizard layout stats use identical formulas."""
        stages = getattr(mapping, "stages", None)
        if not stages:
            return None

        snapshots: List[LayoutCoreSnapshot] = []
        coalescing_counts: Dict[Any, int] = {}
        split_fragments_per_sc: Dict[Any, int] = {}
        total_placements = 0
        schedule_pass_present = False
        max_pass_by_segment: Dict[int, int] = {}

        for stage in stages:
            if getattr(stage, "kind", None) != "neural":
                continue
            hcm = getattr(stage, "hard_core_mapping", None)
            if hcm is None:
                continue

            sched_idx = getattr(stage, "schedule_pass_index", None)
            seg_idx = getattr(stage, "schedule_segment_index", None) or 0
            if sched_idx is not None:
                schedule_pass_present = True
                max_pass_by_segment[seg_idx] = max(
                    max_pass_by_segment.get(seg_idx, 0), sched_idx + 1
                )

            placements_per_core = getattr(hcm, "soft_core_placements_per_hard_core", []) or []
            for core_idx, hc in enumerate(getattr(hcm, "cores", []) or []):
                placements = (
                    placements_per_core[core_idx]
                    if core_idx < len(placements_per_core)
                    else []
                )
                total_placements += len(placements)
                used_area = sum(
                    int(p.get("axons", 0)) * int(p.get("neurons", 0))
                    for p in placements
                )
                ax_total = int(getattr(hc, "axons_per_core", 0))
                neu_total = int(getattr(hc, "neurons_per_core", 0))
                snapshots.append(
                    LayoutCoreSnapshot(
                        axons_per_core=ax_total,
                        neurons_per_core=neu_total,
                        used_axons=max(0, ax_total - int(getattr(hc, "available_axons", 0))),
                        used_neurons=max(0, neu_total - int(getattr(hc, "available_neurons", 0))),
                        used_area=int(used_area),
                        softcore_count=len(placements),
                    )
                )
                for p in placements:
                    cg = p.get("coalescing_group_id")
                    if cg is not None:
                        coalescing_counts[cg] = coalescing_counts.get(cg, 0) + 1
                    sg = p.get("split_group_id")
                    if sg is not None:
                        key = (p.get("ir_node_id"), p.get("split_group_id"))
                        node_key = p.get("ir_node_id")
                        split_fragments_per_sc[node_key] = (
                            split_fragments_per_sc.get(node_key, 0) + 1
                        )

        if not snapshots:
            return None

        coalescing_group_sizes = tuple(
            c for c in coalescing_counts.values() if c > 1
        )
        split_counts_per_sc = tuple(
            n - 1 for n in split_fragments_per_sc.values() if n > 1
        )

        cores_used = len(snapshots)
        total_capacity = sum(s.capacity for s in snapshots)
        used_area = sum(s.used_area for s in snapshots)
        unused_total = int(total_capacity - used_area)

        packing = LayoutPackingResult(
            feasible=True,
            cores_used=cores_used,
            total_capacity=int(total_capacity),
            used_area=int(used_area),
            unused_area_total=unused_total,
            avg_unused_area_per_core=(
                float(unused_total / cores_used) if cores_used else float("inf")
            ),
            unusable_space_total=0,
            avg_unusable_space_per_core=0.0,
            used_core_softcore_counts=tuple(s.softcore_count for s in snapshots),
            used_core_snapshots=tuple(snapshots),
            coalesced_fragment_count=sum(coalescing_group_sizes),
            split_fragment_count=sum(split_counts_per_sc),
            coalescing_group_sizes=coalescing_group_sizes or None,
            split_counts_per_sc=split_counts_per_sc or None,
        )

        stats = build_stats_from_packing_result(
            packing,
            num_original_softcores=total_placements or cores_used,
            softcores=None,
            # [R1] The DECLARED chip when the caller states it — chip-relative
            # figures must not silently divide by the allocation.
            core_types=core_types,
        )
        stats_dict = stats.to_dict()

        stats_dict["total_hw_cores"] = cores_used
        stats_dict["neural_segment_count"] = len(mapping.get_neural_segments())
        if schedule_pass_present:
            schedule_pass_count = sum(max_pass_by_segment.values())
            stats_dict["schedule_pass_count"] = int(schedule_pass_count)
            stats_dict["schedule_sync_count"] = max(
                0, schedule_pass_count - len(max_pass_by_segment)
            )

        return cls(
            feasible=True,
            stats=LayoutVerificationStats(**stats_dict),
            packing_result=packing,
        )


def build_layout_plan(
    verification: Any,
    core_types: List[Dict[str, Any]],
    *,
    allow_neuron_splitting: bool = False,
    allow_coalescing: bool = False,
    allow_scheduling: bool = False,
    max_schedule_passes: int = 8,
    residency_plan: Optional[dict] = None,
    position_multiplexing: Optional[bool] = None,
    pipelined_multiplexing: Optional[bool] = None,
    multiplexed_layers: Optional[Sequence[int]] = None,
    layer_replication: Optional[bool] = None,
    wavefront_group_cores: Optional[int] = None,
    batch_pipeline_slots: Optional[int] = None,
    carry_input_slots: Optional[int] = None,
    layer_copies: Optional[Any] = None,
    wavefront_group_ends: Optional[Sequence[int]] = None,
) -> LayoutPlan:
    """Build a ``LayoutPlan`` from a shape-only ``MappingVerificationResult``.

    Routes through :func:`verify_hardware_config` (which packs and computes
    stats via the shared ``build_stats_from_packing_result``), so the wizard
    miniview consumes exactly the same stats engine — and, under scheduling,
    the same pass planner, given the walk's ``runs`` — as the deployment path.
    """
    hw = verify_hardware_config(
        verification.softcores,
        core_types,
        allow_neuron_splitting=allow_neuron_splitting,
        allow_coalescing=allow_coalescing,
        allow_scheduling=allow_scheduling,
        max_schedule_passes=max_schedule_passes,
        residency_plan=residency_plan,
        runs=getattr(verification, "runs", None),
        position_multiplexing=position_multiplexing,
        pipelined_multiplexing=pipelined_multiplexing,
        multiplexed_layers=multiplexed_layers,
        layer_replication=layer_replication,
        wavefront_group_cores=wavefront_group_cores,
        batch_pipeline_slots=batch_pipeline_slots,
        carry_input_slots=carry_input_slots,
        layer_copies=layer_copies,
        wavefront_group_ends=wavefront_group_ends,
    )

    stats_dict = dict(hw.get("stats") or {})
    return LayoutPlan(
        feasible=bool(hw.get("feasible", False)),
        stats=LayoutVerificationStats(
            **{k: v for k, v in stats_dict.items() if k in _STATS_FIELDS}
        )
        if stats_dict
        else _empty_layout_stats(),
        layout_preview=getattr(verification, "layout_preview", None),
        host_side_segment_count=getattr(verification, "host_side_segment_count", 0),
        packing_result=hw.get("packing_result"),
        schedule_info=hw.get("schedule_info"),
        errors=tuple(hw.get("errors") or ()),
        field_errors=dict(hw.get("field_errors") or {}),
    )


_STATS_FIELDS = set(LayoutVerificationStats.__dataclass_fields__.keys())


def _empty_layout_stats() -> LayoutVerificationStats:
    return _empty_stats(feasible=False)
