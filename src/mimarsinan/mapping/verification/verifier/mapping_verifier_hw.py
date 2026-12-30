from __future__ import annotations
import copy
import math
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.layout.layout_packer import pack_layout
from mimarsinan.mapping.packing.infeasibility_proofs import largest_extents, no_core_type_fits
from mimarsinan.mapping.verification.layout_verification_packing import build_stats_from_packing_result
from mimarsinan.mapping.platform.mapping_structure import (
    products_between_barriers, refuse_batch_slots, unshared_layers_join)
from mimarsinan.mapping.support.pipelined_multiplexing import refuse_layer_copies, refuse_without_wire_census
from mimarsinan.mapping.support.schedule.pass_planner import (
    compute_schedule_sync_count,
    plan_program_passes,
)
from mimarsinan.mapping.support.schedule.residency_composition import refuse_without_cut_census

# One layout question is asked several times per run (build-time capacity gate,
# per-model-update GUI snapshots, wizard previews) on identical shape-only
# inputs; packing is pure in those inputs, so the answer is memoized exactly.
_MEMO: "OrderedDict[Tuple, Dict[str, Any]]" = OrderedDict()
_MEMO_MAX = 8


def clear_verify_hardware_config_memo() -> None:
    _MEMO.clear()


def _memo_key(
    softcores, core_types, splitting, coalescing, scheduling, max_passes, runs=None, multiplexing=None, layers=None,
) -> Tuple:
    return (
        tuple(
            (
                int(sc.input_count), int(sc.output_count),
                sc.residency_class_id, sc.latency_tag, sc.segment_id,
                sc.bank_id, sc.perceptron_index, sc.name,
            )
            for sc in softcores
        ),
        tuple(
            (int(ct.get("max_axons", 0)), int(ct.get("max_neurons", 0)), int(ct.get("count", 0)))
            for ct in core_types
        ),
        bool(splitting), bool(coalescing), bool(scheduling),
        int(max_passes), None if runs is None else tuple(int(r) for r in runs), multiplexing, layers,
    )


def verify_hardware_config(
    softcores: List[LayoutSoftCoreSpec],
    core_types: List[Dict[str, Any]],
    *,
    allow_neuron_splitting: bool = False,
    allow_coalescing: bool = False,
    allow_scheduling: bool = False,
    max_schedule_passes: int = 8,
    residency_plan: Optional[dict] = None,
    runs: Optional[Sequence[int]] = None,
    position_multiplexing: Optional[bool] = None,
    pipelined_multiplexing: Optional[bool] = None,
    multiplexed_layers: Optional[Sequence[int]] = None,
    layer_replication: Optional[bool] = None,
    wavefront_group_cores: Optional[int] = None,
    batch_pipeline_slots: Optional[int] = None,
    carry_input_slots: Optional[int] = None,
    layer_copies: Optional[Any] = None,
    wavefront_group_ends: Optional[Sequence[int]] = None, products_per_barrier: Optional[int] = None,
    unshared_layers_share_passes: Optional[bool] = None,
) -> Dict[str, Any]:
    """Memoizing front of :func:`_verify_hardware_config_uncached` (LRU, deep-copied). ``runs``: the walk's builder
    segments (``residency_rules.spec_runs``), so the preview plans the deployed passes [U1 W9]. [thru:k] The layer
    copies' keys are judged by the one planner's rule (``refuse_layer_copies``): copies need the wavefront, which this
    preview refuses without a wire census, so a declared ``layer_replication`` true refuses here by name and the memo
    never holds a program of copies. [thru:w2] The batch pipeline's keys likewise (``refuse_batch_slots``): its slots
    need the wavefront, so a declared ``batch_pipeline_slots``, ``products_per_barrier`` or
    ``unshared_layers_share_passes`` refuses here by name."""
    refuse_without_cut_census("verify_hardware_config (the wizard layout preview)", residency_plan)
    refuse_without_wire_census("verify_hardware_config (the wizard layout preview)", pipelined_multiplexing)
    refuse_layer_copies(layer_replication, wavefront_group_cores, pipelined_multiplexing, layer_copies, wavefront_group_ends)
    refuse_batch_slots(batch_pipeline_slots, carry_input_slots, pipelined_multiplexing)
    products_between_barriers(products_per_barrier, pipelined_multiplexing)
    unshared_layers_join(unshared_layers_share_passes, pipelined_multiplexing)
    key = _memo_key(
        softcores, core_types, allow_neuron_splitting, allow_coalescing,
        allow_scheduling, max_schedule_passes, runs, position_multiplexing,
        None if multiplexed_layers is None else tuple(multiplexed_layers),
    )
    hit = _MEMO.get(key)
    if hit is None:
        hit = _verify_hardware_config_uncached(
            softcores, core_types, allow_neuron_splitting=allow_neuron_splitting,
            allow_coalescing=allow_coalescing,
            allow_scheduling=allow_scheduling,
            max_schedule_passes=max_schedule_passes,
            runs=runs,
            position_multiplexing=position_multiplexing,
            multiplexed_layers=multiplexed_layers,
        )
        _MEMO[key] = copy.deepcopy(hit)
        while len(_MEMO) > _MEMO_MAX:
            _MEMO.popitem(last=False)
        return hit
    _MEMO.move_to_end(key)
    return copy.deepcopy(hit)


def _verify_hardware_config_uncached(
    softcores: List[LayoutSoftCoreSpec],
    core_types: List[Dict[str, Any]],
    *,
    allow_neuron_splitting: bool = False,
    allow_coalescing: bool = False,
    allow_scheduling: bool = False,
    max_schedule_passes: int = 8,
    runs: Optional[Sequence[int]] = None,
    position_multiplexing: Optional[bool] = None,
    multiplexed_layers: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Check whether a hardware core configuration can pack the given softcores.

    Returns a dict with ``feasible``, ``errors``, ``field_errors``,
    ``packing_result`` and ``stats`` (plus ``schedule_info`` when scheduled).
    """
    errors: List[str] = []
    field_errors: Dict[str, str] = {}

    if not softcores:
        return {
            "feasible": False,
            "errors": ["No softcores to verify against."],
            "field_errors": {},
            "packing_result": None,
        }

    if not core_types:
        return {
            "feasible": False,
            "errors": ["No core types defined. Add at least one core type."],
            "field_errors": {"core_types": "Add at least one core type."},
            "packing_result": None,
        }

    max_req_axons, max_req_neurons = largest_extents(softcores)

    hw_types: List[LayoutHardCoreType] = []
    for ct in core_types:
        hw_types.append(LayoutHardCoreType(
            max_axons=int(ct.get("max_axons", 0)),
            max_neurons=int(ct.get("max_neurons", 0)),
            count=int(ct.get("count", 0)),
        ))

    if not (allow_coalescing and allow_neuron_splitting) and not allow_scheduling:
        # [TS4] ONE home for the largest-softcore proof: the packer's verdict and
        # this field error must never disagree about what the declaration covers.
        if no_core_type_fits(
            softcores, hw_types,
            neurons_may_split=allow_neuron_splitting,
            axons_may_spread=allow_coalescing,
        ):
            if allow_neuron_splitting:
                field_errors["core_types"] = (
                    f"No core type fits the largest soft core's axon count ({max_req_axons} axons). "
                    "At least one type must have max_axons >= this value (neurons will be split)."
                )
            elif allow_coalescing:
                field_errors["core_types"] = (
                    f"No core type fits the largest soft core's neuron count ({max_req_neurons} neurons). "
                    "At least one type must have max_neurons >= this value (axons will be coalesced)."
                )
            else:
                field_errors["core_types"] = (
                    f"No core type fits the largest soft core ({max_req_axons} axons, {max_req_neurons} neurons). "
                    "At least one type must have max_axons and max_neurons >= these values."
                )

    all_softcores = list(softcores)

    result = pack_layout(
        softcores=softcores,
        core_types=hw_types,
        allow_neuron_splitting=allow_neuron_splitting,
        allow_coalescing=allow_coalescing,
    )

    schedule_info: Dict[str, Any] = {}
    # [C4]/[U1] A scheduled platform composes passes even over a fitting pack
    # — the hard-core builder always routes through the scheduled build, so
    # the preview must show the deployed program. The composition comes from
    # the ONE planner both the search census and the builder consume.
    if allow_scheduling:
        plan = plan_program_passes(
            all_softcores, hw_types,
            allow_coalescing=allow_coalescing,
            allow_splitting=allow_neuron_splitting,
            max_schedule_passes=max_schedule_passes,
            runs=runs,
            position_multiplexing=position_multiplexing,
            multiplexed_layers=multiplexed_layers,
        )
        per_segment_passes = plan.per_segment_passes
        per_segment_pass_lists = {
            sid: [list(chunk) for chunk in seg_plan.pass_lists]
            for sid, seg_plan in plan.segments
        }
        sched_feasible = plan.feasible
        total_pass_count = plan.total_pass_count

        best_pass_result = None
        best_pass_softcores = all_softcores
        if sched_feasible:
            for pass_scs in sorted(
                [list(chunk) for chunk in plan.pass_lists],
                key=len, reverse=True,
            ):
                pr = pack_layout(
                    softcores=pass_scs,
                    core_types=hw_types,
                    allow_neuron_splitting=allow_neuron_splitting,
                    allow_coalescing=allow_coalescing,
                )
                if pr.feasible:
                    best_pass_result = pr
                    best_pass_softcores = pass_scs
                    break

        schedule_info = {
            "scheduled_feasible": sched_feasible,
            "total_passes": total_pass_count,
            "per_segment_passes": per_segment_passes,
            "per_segment_pass_lists": per_segment_pass_lists,
            "max_cores_per_pass": plan.budget,
            "message": (
                f"Scheduled mapping: {total_pass_count} total passes across "
                f"{len(per_segment_passes)} segment(s) (cores reused between passes)."
            ) if sched_feasible else (
                "Scheduling cannot help: at least one softcore cannot be packed "
                "onto the given hardware core types (even with splitting/retries)."
            ),
        }
        if sched_feasible:
            if best_pass_result is not None and best_pass_result.feasible:
                result = best_pass_result
                softcores = best_pass_softcores
            field_errors.clear()

    if not result.feasible and not schedule_info.get("scheduled_feasible"):
        err_msg = result.error or "Hardware configuration cannot fit all soft cores."
        errors.append(err_msg)
        total_core_count = sum(int(ct.get("count", 0)) for ct in core_types)

        max_hw_ax = max(hw.max_axons for hw in hw_types) if hw_types else 1
        max_hw_neu = max(hw.max_neurons for hw in hw_types) if hw_types else 1
        per_sc_costs = []
        for sc in softcores:
            ax_f = math.ceil(sc.input_count / max_hw_ax) if allow_coalescing else 1
            neu_f = math.ceil(sc.output_count / max_hw_neu) if allow_neuron_splitting else 1
            per_sc_costs.append(ax_f * neu_f)

        if allow_scheduling:
            est_min = max(per_sc_costs) if per_sc_costs else 1
        else:
            est_min = sum(per_sc_costs)

        hint = f"Increase core counts (estimated minimum ~{est_min}) or core dimensions."
        field_errors["total_count"] = (
            f"Packing failed ({total_core_count} cores for {len(softcores)} soft cores): "
            f"{hint}"
        )

    errors = list(field_errors.values()) if field_errors else errors

    stats = build_stats_from_packing_result(
        result,
        num_original_softcores=len(all_softcores),
        softcores=all_softcores,
        core_types=hw_types,
    )
    stats_dict = stats.to_dict()

    if schedule_info.get("scheduled_feasible"):
        per_seg_passes = schedule_info.get("per_segment_passes", {})
        stats_dict["feasible"] = True
        stats_dict["schedule_pass_count"] = schedule_info.get("total_passes", 0)
        stats_dict["schedule_sync_count"] = compute_schedule_sync_count(per_seg_passes)
        stats_dict["max_cores_per_pass"] = schedule_info.get("max_cores_per_pass", 0)
        stats_dict["per_segment_passes"] = per_seg_passes

    out: Dict[str, Any] = {
        "feasible": result.feasible or schedule_info.get("scheduled_feasible", False),
        "errors": errors,
        "field_errors": field_errors,
        "packing_result": result,
        "stats": stats_dict,
    }
    if schedule_info:
        out["schedule_info"] = schedule_info
    return out
