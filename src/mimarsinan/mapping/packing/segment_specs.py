"""The shape-only specs of one segment's IR cores, the pass planner's input on the builder's plane (``_segment_specs``,
at the declared pool's weight-sign granularity through ``segment_specs_for``)."""

from __future__ import annotations

import functools
import logging
from dataclasses import replace
from typing import Sequence

from mimarsinan.mapping.ir import IRGraph, NeuralCore
from mimarsinan.mapping.ir.lane_law import inserted_record, operand_axons, operand_producers
from mimarsinan.mapping.layout.softcore_spec_adapter import (
    spec_at_compacted_extent,
    spec_at_deployed_extent,
    spec_from_neural_core,
)
from mimarsinan.mapping.platform.core_residency import BASIS_PROVENANCE, provenance_group_id, ungrouped_fallback_id
from mimarsinan.mapping.platform.platform_constraints import PER_AXON, PER_SYNAPSE, pool_sign_granularity
from mimarsinan.mapping.support.stage_order import records_order_operands


_SPLIT_FALLBACK_LOGGED = False


def segment_specs_for(cores_config: Sequence[dict]):
    """``_segment_specs`` at the declared pool's weight-sign granularity (the planner's spec reader)."""
    return functools.partial(_segment_specs, sign_granularity=pool_sign_granularity(cores_config))


def _segment_specs(
    cores: list[NeuralCore],
    *,
    ir_graph: IRGraph | None = None,
    hardware_bias: bool = False,
    sign_granularity: str = PER_SYNAPSE,
) -> "tuple[list, dict[int, NeuralCore], list[int | None]]":
    """Shape-only specs for one segment's IR cores, sized POST-compaction (and, under per-axon sign, at the
    exact physical rows the runtime soft cores pack: ``spec_at_deployed_extent``).

    [U1] The pass PLANNING moved to ``pass_planner`` (one planner, both
    planes); this only produces its inputs: the specs, the spec→core map the
    materialization walks back through, and the coalescing group ids that
    keep a wide fan-in's fragments in one pass. Every spec is sized by the
    post-compaction extent: elimination reaches the pass ladder only if a
    pruned instance is budgeted for what it occupies.

    [F2] The spec is chosen per core: a core's layout record where it has one,
    the reconstruction only for a core without one (a core inserted after the
    layout walk: a lane fusion's pool cores, a depth-balancing relay), whose
    ungrouped residency ids then follow the records' so no two collide. A
    record predates the rows a lane fusion adds: its extent gains the core's
    operand rows, and every spec states them (``operand_axons``), so the planner
    packs the axons the builder places and counts the cells the record counts.
    The order facts the capacity split reads (``segment_id``, ``latency_tag``)
    have one source per segment: the records' where every core has one and they
    run every fused add's operand before its core (``records_order_operands``),
    else every core's reconstruction (the records predate the fused program).
    [U-L] A core the lane fusion inserted carries a record of its own
    (``lanes/ir/layout_records.py``), written as the fused program holds it,
    the reconstruction's values: its spec is that record, and it counts as an
    inserted core for the segment's one source (the walk's records predate it).
    """
    global _SPLIT_FALLBACK_LOGGED
    if not cores:
        return [], {}, []

    layout_specs = list(getattr(ir_graph, "layout_softcores", None) or [])
    has_record = [bool(layout_specs) and getattr(c, "layout_softcore_index", None) is not None for c in cores]
    recorded = [r and not inserted_record(c) for r, c in zip(has_record, cores)]  # the walk's records
    fallback_base = len(layout_specs) if any(recorded) else 0
    fused_facts = any(recorded) and not (all(recorded) and records_order_operands(
        {int(c.id): layout_specs[int(c.layout_softcore_index)] for c in cores},  # type: ignore[arg-type]
        {int(c.id): operand_producers(c) for c in cores}))

    specs: list = []
    coalescing_group_ids: list[int | None] = []
    spec_to_core: dict[int, NeuralCore] = {}
    for idx, core in enumerate(cores):
        if has_record[idx]:
            sc_idx = int(core.layout_softcore_index)  # type: ignore[arg-type]
            # [U-L] An inserted core's own record already states its compacted extent, operand rows and fused level.
            spec = spec_at_compacted_extent(layout_specs[sc_idx], core) if recorded[idx] else layout_specs[sc_idx]
            # [W04] The class the packer reads on this core's soft core (a segment subgraph carries no layout record:
            # the source perceptron's), as the shape-only walk keys it; the record's values class merged layers the
            # packer keeps apart, and the build refused its own plan (``PlannedPassPackingRefusal``).
            spec = replace(spec, residency_basis=BASIS_PROVENANCE, residency_class_id=provenance_group_id(
                getattr(core, "perceptron_index", None), fallback=ungrouped_fallback_id(sc_idx)))
            if recorded[idx] and operand_axons(core):
                spec = replace(spec, input_count=int(spec.input_count) + operand_axons(core))
            if recorded[idx] and fused_facts:
                rebuilt = spec_from_neural_core(core, hardware_bias=hardware_bias, fallback_residency_class_id=0)
                spec = replace(spec, segment_id=rebuilt.segment_id, latency_tag=rebuilt.latency_tag)
        else:
            if not _SPLIT_FALLBACK_LOGGED:
                logging.getLogger(__name__).warning(
                    "Scheduled split: reconstructing LayoutSoftCoreSpec from NeuralCore "
                    "(a core without an IRGraph.layout_softcores record); input_count may diverge from SCM, "
                    "and residency classes fall back to the source-perceptron proxy "
                    "(residency_basis=provenance_fallback) rather than the core values."
                )
                _SPLIT_FALLBACK_LOGGED = True
            spec = spec_from_neural_core(
                core,
                hardware_bias=hardware_bias,
                fallback_residency_class_id=ungrouped_fallback_id(fallback_base + idx),
            )
        spec = spec_at_deployed_extent(spec, core, sign_granularity, graph=ir_graph)
        bank_id = None if sign_granularity == PER_AXON else getattr(core, "weight_bank_id", None)
        if spec.bank_id is None and bank_id is not None:
            # The core is the authority on bank identity: a layout spec that
            # predates bank stamping must not silently disqualify residency.
            spec = replace(spec, bank_id=int(bank_id))
        if operand_axons(core):
            spec = replace(spec, operand_axons=operand_axons(core))
        specs.append(spec)
        coalescing_group_ids.append(getattr(core, "coalescing_group_id", None))
        spec_to_core[id(spec)] = core

    return specs, spec_to_core, coalescing_group_ids
