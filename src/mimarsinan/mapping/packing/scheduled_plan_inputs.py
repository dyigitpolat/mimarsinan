"""A scheduled segment's inputs to the one planner, and the program-level plan keys resolved over every segment."""

from __future__ import annotations

from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType
from mimarsinan.mapping.layout.segmentation import NeuralSegment
from mimarsinan.mapping.packing.canonical import declared_core_roles
from mimarsinan.mapping.packing.segment_specs import segment_specs_for
from mimarsinan.mapping.packing.pipelined_build import ir_producers
from mimarsinan.mapping.packing.schedule_bank_clustered import multiplexing_shares
from mimarsinan.mapping.support.segment_keys import resolve_segment_keys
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


def _resolved_keys(segments, *, cores_config, ir_graph, layer_copies, wavefront_group_ends, max_schedule_passes,
                   allow_coalescing, allow_neuron_splitting, position_multiplexing, multiplexed_layers, **declared):
    """[resident, partition] Per neural segment, the resolved keys its plan takes (``segment_keys``: the allotment of
    a declared ``layer_copies`` with its stationary layers, the segment's declared group ends), resolved once over
    every segment by the rule the shape-only plane applies. ``declared``: the other wavefront keys, as declared."""
    neural = [seg for seg in segments if isinstance(seg, NeuralSegment)]
    if layer_copies is None and wavefront_group_ends is None:
        return [{} for _ in neural]

    planned = [(k, seg.nodes, _planner_inputs(seg.nodes, cores_config, ir_graph, seg.label, position_multiplexing,
                                              multiplexed_layers))
               for k, seg in enumerate(neural) if seg.nodes]
    budget = effective_core_budget(list(cores_config))

    def plan_all(keys):
        return [plan_segment_passes(
            specs, budget, core_types=hw_types, allow_coalescing=allow_coalescing,
            allow_splitting=allow_neuron_splitting, max_schedule_passes=max_schedule_passes,
            coalescing_group_ids=groups, position_multiplexing=position_multiplexing, shares=shares,
            producers=ir_producers(nodes) if declared.get("pipelined_multiplexing") else None, **declared, **own)
            for (_k, nodes, (specs, _map, groups, hw_types, shares)), own in zip(planned, keys)]

    core_types = planned[0][2][3] if planned else []
    _copies, keys = resolve_segment_keys(
        [(specs, shares) for _k, _nodes, (specs, _map, _groups, _types, shares) in planned], plan_all, core_types,
        layer_copies=layer_copies, wavefront_group_ends=wavefront_group_ends, allow_coalescing=allow_coalescing,
        allow_splitting=allow_neuron_splitting, label="the built program")
    out = [{} for _ in neural]
    for (k, _nodes, _inputs), own in zip(planned, keys):
        out[k] = own
    return out
