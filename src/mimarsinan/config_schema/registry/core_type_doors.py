"""The core-type door rules both doors call over the layout they judge, beside the platform bias rule: why a
declared core type refuses before any training spend (moved from ``entries_write``, which re-exports them)."""

from __future__ import annotations

from typing import Any, List, Mapping

from mimarsinan.chip_simulation.core_semantics import is_mvm_core_semantics, resolve_core_semantics
from mimarsinan.mapping.lanes.declaration import lane_operand_conflict
from mimarsinan.mapping.platform.cell_error import CELL_ERROR, cell_error_errors
from mimarsinan.mapping.platform.platform_constraints import (
    PER_AXON, PER_SYNAPSE, SIGN_GRANULARITY_FIELD, SignGranularityError, operand_sign_conflict, pool_sign_granularity,
)
from mimarsinan.mapping.platform.weight_cells import weight_cell_errors
from mimarsinan.mapping.support.conversion_groups import conversion_row_errors
from mimarsinan.mapping.support.plan_declarations import (
    PositionMultiplexingError, refuse_kernel_sharing_on_signed_rows, refuse_resident_copies_on_role_pools,
    refuse_batch_loads_beside_operands, refuse_slots_beside_operands,
)


def platform_sign_errors(config: Mapping[str, Any]) -> List[str]:
    """Why a per-axon core type refuses, else [] (the one rule both doors call over the layout they judge, beside the
    bias rule): under float weights (``pipeline_mode`` 'vanilla' or ``weight_quantization`` false, the derivation's
    reading) its split stores each weight in sign pairs, exact only on the integer grid (``SignSplitError`` names it at
    hard-core mapping, after training); beside an operand core type it is not composed (``operand_sign_conflict``)."""
    cores = declared if isinstance(declared := config.get("cores"), (list, tuple)) else ()
    float_weights = config.get("pipeline_mode") == "vanilla" or config.get("weight_quantization") is False
    named = [f"cores[{i}].weight_sign_granularity='{PER_AXON}' needs weights on the integer grid, and the run "
             "declares float weights (pipeline_mode 'vanilla' or weight_quantization false): a per-axon core stores "
             f"each weight in sign pairs; declare weight quantization or a {PER_SYNAPSE} core type"
             for i, core in enumerate(cores)
             if float_weights and isinstance(core, Mapping) and core.get("weight_sign_granularity") == PER_AXON]
    return named + [c for c in (operand_sign_conflict(cores),) if c is not None]


def platform_lane_errors(config: Mapping[str, Any]) -> List[str]:
    """Why executed lanes refuse beside the chip's core types, else [] (both doors, beside the per-axon rule): an
    operand core type is not composed with lanes on the integer path (``lane_operand_conflict``)."""
    return [c for c in (lane_operand_conflict(config),) if c is not None]


def platform_operand_plan_errors(config: Mapping[str, Any]) -> List[str]:
    """Why a declared plan refuses beside the chip's operand core types, else [] (both doors): a batch pipeline
    (``refuse_slots_beside_operands``), loads that serve a whole batch (``refuse_batch_loads_beside_operands``), and
    resident layer copies where the operand cores are a pool of their own (``refuse_resident_copies_on_role_pools``)."""
    cores = declared if isinstance(declared := config.get("cores"), (list, tuple)) else ()
    operand = [isinstance(core, Mapping) and core.get("operand") is not None for core in cores]
    if not any(operand):
        return []
    copies = config.get("layer_copies")
    errors: List[str] = []
    for rule in (lambda: refuse_slots_beside_operands(config.get("batch_pipeline_slots")),
                 lambda: refuse_batch_loads_beside_operands(config.get("group_serves_batch")),
                 lambda: refuse_resident_copies_on_role_pools(
                     copies.get("allocation") if isinstance(copies, Mapping) else None, not all(operand))):
        try:
            rule()
        except PositionMultiplexingError as refusal:
            errors.append(str(refusal))
    return errors


def platform_residency_errors(config: Mapping[str, Any]) -> List[str]:
    """Why a declared residency plan refuses on the chip's core types, else [] (both doors, beside the lane rule): [G2]
    on a chip that packs per axon the plan plane does not read the sign-split rows the builder places, so the plan's
    period census and the built program's record disagree (outputs exact); refused until the two planes agree. Whether
    the chip packs per axon is ``pool_sign_granularity``'s fold, the one the builder runs; a value the fold refuses is
    refused here in the fold's words."""
    if config.get("residency_plan") is None or not config.get("allow_scheduling"):
        return []
    cores = declared if isinstance(declared := config.get("cores"), (list, tuple)) else ()
    try:
        packs_per_axon = pool_sign_granularity([c for c in cores if isinstance(c, Mapping)]) == PER_AXON
    except SignGranularityError as refusal:
        return [str(refusal)]
    if not packs_per_axon:
        return []
    axon = [i for i, c in enumerate(cores) if isinstance(c, Mapping) and c.get(SIGN_GRANULARITY_FIELD) == PER_AXON]
    return [f"residency_plan is not composed with per-axon weight sign on this tree: cores {axon} declare "
            f"{SIGN_GRANULARITY_FIELD} '{PER_AXON}', so the builder places each mixed-sign row as a W+ and a W- row, "
            "which the residency planner's plan plane does not read: the plan's period census (resident cores, "
            "backing-store cells) and the built program's record disagree, refused until the two planes agree "
            f"(declare '{PER_SYNAPSE}' on every core type, or no residency_plan)"]


def platform_sharing_errors(config: Mapping[str, Any]) -> List[str]:
    """Why a declared ``position_multiplexing`` refuses on the chip's core types, else [] (both doors): no kernel is
    shared on a chip that packs per axon (``refuse_kernel_sharing_on_signed_rows``)."""
    if not config.get("allow_scheduling"):
        return []
    cores = declared if isinstance(declared := config.get("cores"), (list, tuple)) else ()
    try:
        refuse_kernel_sharing_on_signed_rows(config.get("position_multiplexing"), cores)
    except (PositionMultiplexingError, SignGranularityError) as refusal:
        return [str(refusal)]
    return []


def platform_weight_cell_errors(config: Mapping[str, Any]) -> List[str]:
    """[U-C4] Why a core type's weight cells refuse at both doors, else []: a ``cells_per_weight`` above 1 without its
    ``weight_cell_rows``, or rows that do not divide it (``weight_cells.weight_cell_errors``)."""
    return weight_cell_errors(config.get("cores"))


def platform_array_errors(config: Mapping[str, Any]) -> List[str]:
    """Why the declared error of the cells or the declared conversion groups refuse at both doors, else []: no such
    shipped description or curve, an error on spiking cores (the array executor runs value programs), or a core type
    whose rows are not one conversion group."""
    cores = declared if isinstance(declared := config.get("cores"), (list, tuple)) else ()
    noisy = [i for i, core in enumerate(cores) if isinstance(core, Mapping) and core.get(CELL_ERROR) is not None]
    spiking = [] if not noisy or is_mvm_core_semantics(resolve_core_semantics(config)) else [
        f"cores {noisy} declare {CELL_ERROR} on spiking cores: the write error is modelled on value cores only"]
    return spiking + cell_error_errors(cores) + conversion_row_errors(config)
