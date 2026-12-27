"""A scheduled segment's inputs to the one planner, and the resident allotment resolved over every segment."""

from __future__ import annotations

from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType
from mimarsinan.mapping.layout.segmentation import NeuralSegment
from mimarsinan.mapping.packing.canonical import declared_core_roles
from mimarsinan.mapping.packing.segment_specs import segment_specs_for
from mimarsinan.mapping.packing.pipelined_build import ir_producers
from mimarsinan.mapping.packing.schedule_bank_clustered import multiplexing_shares
from mimarsinan.mapping.support.resident_copies import resolve_layer_copies
from mimarsinan.mapping.support.schedule.pass_planner import plan_segment_passes
from mimarsinan.mapping.support.schedule.schedule_budget import effective_core_budget


def _planner_inputs(cores, cores_config, ir_graph, label, position_multiplexing, multiplexed_layers,
                    hardware_bias=False):
    """One segment's inputs to the one planner, as the flush plans it: its specs, the spec->core map, the coalescing
    groups, the declared core types and which cores share their bank's copy."""

    shares = multiplexing_shares(cores, ir_graph, label, position_multiplexing, multiplexed_layers)
    specs, spec_to_core, coalescing_group_ids = segment_specs_for(cores_config)(
        cores, ir_graph=ir_graph, hardware_bias=hardware_bias,
    )
    hw_types = [
        LayoutHardCoreType(
            max_axons=int(ct["max_axons"]),
            max_neurons=int(ct["max_neurons"]),
            count=int(ct["count"]),
            accepted_roles=roles,
        )
        for ct, roles in zip(cores_config, declared_core_roles(list(cores_config)))
    ]
    return specs, spec_to_core, coalescing_group_ids, hw_types, shares


def _resolved_copies(segments, *, cores_config, ir_graph, layer_copies, max_schedule_passes, allow_coalescing,
                     allow_neuron_splitting, position_multiplexing, pipelined_multiplexing, multiplexed_layers,
                     layer_replication, wavefront_group_cores, batch_pipeline_slots, carry_input_slots):
    """[resident] The allotment a declared ``layer_copies`` builds with, resolved once over every neural segment's
    plan by the rule the shape-only plane applies (``resident_copies.resolve_layer_copies``); None undeclared."""
    if layer_copies is None:
        return None

    inputs = [(seg.label, seg.nodes, _planner_inputs(seg.nodes, cores_config, ir_graph, seg.label,
                                                     position_multiplexing, multiplexed_layers))
              for seg in segments if isinstance(seg, NeuralSegment) and seg.nodes]
    budget = effective_core_budget(list(cores_config))

    def plan_all(copies):
        return [plan_segment_passes(
            specs, budget, core_types=hw_types, allow_coalescing=allow_coalescing,
            allow_splitting=allow_neuron_splitting, max_schedule_passes=max_schedule_passes,
            coalescing_group_ids=groups, position_multiplexing=position_multiplexing, shares=shares,
            pipelined_multiplexing=pipelined_multiplexing,
            producers=ir_producers(nodes) if pipelined_multiplexing else None,
            layer_replication=layer_replication, wavefront_group_cores=wavefront_group_cores,
            batch_pipeline_slots=batch_pipeline_slots, carry_input_slots=carry_input_slots, layer_copies=copies)
            for _label, nodes, (specs, _map, groups, hw_types, shares) in inputs]

    core_types = inputs[0][2][3] if inputs else []
    return resolve_layer_copies(layer_copies, plan_all, core_types, allow_coalescing=allow_coalescing,
                                allow_splitting=allow_neuron_splitting, label="the built program")
