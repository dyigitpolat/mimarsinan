"""A fused add's core runs in a pass after its operand's, on both planes; a program that would not is refused by name.

The walk's layout records predate the lane fusion: they order every read but the one a fused add's operand row brings,
and in ``proj(x) + f(x)`` the add accumulates into ``proj``, which the records run long before the end of ``f``.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
from mimarsinan.chip_simulation.value_run.value_execution import ensure_core_latencies
from mimarsinan.deployment_record.introspection import scaling_ladder as LD
from mimarsinan.mapping.ir.lane_law import operand_producers
from mimarsinan.mapping.latency.chip import PINNED_LATENCIES
from mimarsinan.mapping.latency.core_graph import alap_latencies
from mimarsinan.mapping.layout.segmentation import NeuralSegment, partition_ir_graph
from mimarsinan.mapping.layout.layout_types import LayoutSoftCoreSpec, core_types_from_declaration
from mimarsinan.mapping.packing.pass_timing import executed_core_latencies
from mimarsinan.mapping.packing.segment_specs import segment_specs_for
from mimarsinan.mapping.support.stage_order import (
    StageOrderError, records_order_operands, require_pass_order, require_program_order)
from mimarsinan.mapping.verification.layout_verification_scheduling import compute_mapping_stats
from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline
from unit.chip_simulation.value_run.integer_programs import assert_exact, residual_block_net
from unit.mapping.lanes.lane_planes import builder_plane, candidate_plane, ir_geometry, network_of, plane_platform
from unit.mapping.lanes.lane_programs import build_lane_program, lane_platform, real_inputs

CLASSES, SHAPE, OUTPUTS, POOLED = ("L", "E", "P"), (2, 6, 6), 72, 18


class _ShortcutFirst(nn.Module):
    """``relu(proj(x) + f(x))`` behind an on-chip stem, every operation on the cores: one segment, whose add
    accumulates into ``proj`` with the end of the two-layer branch ``f`` as its operand. ``pooled``: an average pool
    lane ends the segment, so it holds cores the walk recorded none of."""

    def __init__(self, pooled: bool = False):
        super().__init__()
        self.pool = nn.AvgPool2d(2) if pooled else nn.Identity()
        self.stem, self.proj = nn.Conv2d(2, 2, 1), nn.Conv2d(2, 2, 1)
        self.b, self.c = nn.Conv2d(2, 2, 3, padding=1), nn.Conv2d(2, 2, 1)

    def forward(self, x):
        x = torch.relu(self.stem(x))
        return self.pool(torch.relu(self.proj(x) + self.c(torch.relu(self.b(x))))).flatten(1)


def _case(count: int, model=_ShortcutFirst, shape=SHAPE, outputs=OUTPUTS, axons=32, neurons=8, classes=CLASSES,
          **declared):
    platform = {**plane_platform(classes, axons=axons, neurons=neurons, count=count, passes=4096), **declared}
    ir = ir_geometry(platform)
    torch.manual_seed(1)
    program = build_lane_program(model(), shape, num_classes=outputs,
                                 platform=lane_platform(classes, cores=[dict(c) for c in platform["cores"]]),
                                 max_axons=ir["max_axons"], max_neurons=ir["max_neurons"])
    return platform, program


def _segment_specs(platform, program):
    """The planner's specs of the program's one segment, by IR node."""
    (segment,) = [s for s in partition_ir_graph(program.ir) if isinstance(s, NeuralSegment)]
    specs, core_of, _groups = segment_specs_for(platform["cores"])(segment.nodes, ir_graph=program.ir)
    return {int(core_of[id(s)].id): s for s in specs}, segment.nodes


#: The planners a segment's passes can come from: the capacity split, one stored copy per kernel (layers in turn, or
#: sharing passes), a declared residency plan.
PLANNERS = {
    "capacity": {}, "one_copy": {"position_multiplexing": True},
    "shared_passes": {"position_multiplexing": True, "pipelined_multiplexing": True},
    "residency_floor": {"residency_plan": {"step": "floor"}},
}


@pytest.mark.parametrize("pooled,planner", [
    (pooled, planner) for pooled in (False, True) for planner in sorted(PLANNERS)
    if not (pooled and planner == "residency_floor")])  # such a plan refuses a final pool lane by name: no layer
@pytest.mark.parametrize("count", [4, 8, 24])
def test_the_scheduled_program_computes_the_network(pooled, count, planner):
    outputs = POOLED if pooled else OUTPUTS
    platform, program = _case(count, lambda: _ShortcutFirst(pooled), outputs=outputs, **PLANNERS[planner])
    candidate, builder = candidate_plane(program, platform, outputs), builder_plane(program, platform)
    if planner == "residency_floor":  # the plane states its specs on the plan's depth segments
        candidate.pop("specs"), builder.pop("specs")
    assert candidate == builder, "both planes state one program"
    mapping = build_hybrid_mapping_for_pipeline(program.ir, platform)
    assert len(mapping.stages) == builder["passes"] > 1, "the segment is cut"
    x = real_inputs(program)
    with torch.no_grad():
        expected = program.nf()(x)
        assert_exact(program.identity()(x), expected)
        assert_exact(ValueHybridCoreFlow(mapping, dtype=torch.float64, device="cpu")(x), expected)


def test_the_planner_orders_the_accumulator_after_its_operand():
    platform, program = _case(8)
    specs, nodes = _segment_specs(platform, program)
    reads = [(int(node.id), producer) for node in nodes for producer in operand_producers(node)]
    assert reads and all(specs[p].latency_tag < specs[c].latency_tag for c, p in reads)
    records = {int(n.id): program.ir.layout_softcores[int(n.layout_softcore_index)] for n in nodes}
    assert all(records[p].latency_tag > records[c].latency_tag for c, p in reads), "the walk's records do not"


def test_a_segment_whose_records_order_its_operands_keeps_their_facts():
    """The branch's end holds the add of a block written ``f(x) + shortcut(x)``: its records stand, so do its passes."""
    platform, program = _case(8, residual_block_net, (3, 16, 16), 10, axons=1024, neurons=32, classes=("L", "E"))
    operands = 0
    for segment in (s for s in partition_ir_graph(program.ir) if isinstance(s, NeuralSegment)):
        specs, core_of, _groups = segment_specs_for(platform["cores"])(segment.nodes, ir_graph=program.ir)
        for spec in specs:
            core = core_of[id(spec)]
            record = program.ir.layout_softcores[int(core.layout_softcore_index)]
            assert (spec.segment_id, spec.latency_tag) == (record.segment_id, record.latency_tag)
            operands += len(operand_producers(core))
    assert operands


def _pass_reads(segment):
    """Per core of a built pass, the cores of the pass it reads on a weighted row and on an operand row."""
    weighted, operands = [], []
    for core in segment.cores:
        matrix, sources = core.get_core_matrix(), list(core.axon_sources)
        rows = {int(r) for r in core.readout_law.operand_row if r >= 0}
        inside = {a: int(s.core_) for a, s in enumerate(sources)
                  if not (s.is_off_ or s.is_input_ or s.is_always_on_)}
        operands.append({c for a, c in inside.items() if a in rows})
        weighted.append({c for a, c in inside.items() if a not in rows and matrix[a].any()})
    return weighted, operands


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("count", [24, 60, 999])
def test_a_pass_starts_a_fused_adds_core_after_its_operand(count, pooled):
    """``ChipLatency`` places a core one level above every core it reads, a fused add's operand among them, whose row
    holds no weight. Where the projection left the pass its own timing, that is the longest path of the reads."""
    platform, program = _case(count, lambda: _ShortcutFirst(pooled), outputs=POOLED if pooled else OUTPUTS)
    inside = 0
    for stage in build_hybrid_mapping_for_pipeline(program.ir, platform).stages:
        weighted, operands = _pass_reads(stage.hard_core_mapping)
        stored = [core.latency for core in stage.hard_core_mapping.cores]
        assert getattr(stage.hard_core_mapping, PINNED_LATENCIES, None) is None
        given = executed_core_latencies(stage.hard_core_mapping)
        assert [core.latency for core in stage.hard_core_mapping.cores] == stored
        reads = [sorted(w | o) for w, o in zip(weighted, operands)]
        assert given == alap_latencies(reads)
        for core, producers in enumerate(operands):
            assert all(given[p] < given[core] for p in producers)
            inside += len(producers - weighted[core])
    assert inside, "a pass holds an add beside its operand"


def test_cores_without_a_stored_latency_take_the_levels_of_the_program():
    """A pass whose cores carry no latency takes ``ChipLatency``'s: the add's core on the IR's level, above ``f``."""
    platform, program = _case(999)
    (stage,) = build_hybrid_mapping_for_pipeline(program.ir, platform).stages
    segment = stage.hard_core_mapping
    stored = [core.latency for core in segment.cores]
    for core in segment.cores:
        core.latency = None
    ensure_core_latencies(segment)
    assert max(core.latency for core in segment.cores) == max(stored) == 3


def _spec(segment: int, level: int, name: str = "core") -> LayoutSoftCoreSpec:
    return LayoutSoftCoreSpec(input_count=4, output_count=4, residency_class_id=0, segment_id=segment,
                              latency_tag=level, name=name)


@pytest.mark.parametrize("producer,ordered", [((0, 1), True), ((1, 1), True), ((1, 2), False), ((1, 3), False),
                                              ((2, 1), False)])
def test_an_operand_runs_before_its_core_on_a_lower_level_of_no_later_segment(producer, ordered):
    core, operand, elsewhere = 0, 1, 2
    records = {core: _spec(1, 2), operand: _spec(*producer)}
    assert records_order_operands(records, {core: {operand}}) is ordered
    assert records_order_operands(records, {core: {elsewhere}, operand: ()}), "another segment's value is carried"


class TestRefusals:
    def test_a_built_program_that_reads_a_later_stage_is_refused_before_it_runs(self, monkeypatch):
        from mimarsinan.mapping.packing import hybrid_build_scheduled as builder

        planned = builder.plan_segment_passes

        def reversed_passes(*args, **kwargs):
            plan = planned(*args, **kwargs)
            return dataclasses.replace(plan, pass_lists=plan.pass_lists[::-1])

        platform, program = _case(8)
        require_program_order(build_hybrid_mapping_for_pipeline(program.ir, platform).stages)
        monkeypatch.setattr(builder, "plan_segment_passes", reversed_passes)
        with pytest.raises(StageOrderError, match="no earlier stage produced"):
            build_hybrid_mapping_for_pipeline(program.ir, platform)

    def test_a_shape_only_plan_that_reads_a_later_pass_is_refused(self):
        platform, program = _case(8)
        census = LD.shape_census(network_of(program, OUTPUTS), platform)
        types = core_types_from_declaration(platform["cores"])
        declared = dict(allow_scheduling=True, allow_neuron_splitting=True, max_schedule_passes=4096, runs=census.runs)
        stats, error = compute_mapping_stats(census.softcores, types, census=census.wire_census, **declared)
        assert error is None and stats.schedule_pass_count > 1
        last = max(s.latency_tag for s in census.softcores)
        backwards = [dataclasses.replace(s, segment_id=0, latency_tag=last - s.latency_tag) for s in census.softcores]
        with pytest.raises(StageOrderError, match="which it reads, in pass"):
            compute_mapping_stats(backwards, types, census=census.wire_census, **declared)

    @pytest.mark.parametrize("scheduling", [False, True])
    def test_a_softcore_reading_a_later_segment_is_refused(self, scheduling):
        platform, program = _case(999)
        census = LD.shape_census(network_of(program, OUTPUTS), platform)
        first = next(iter(census.wire_census.pair_wires))[0]
        runs = [1 if i == first else 0 for i in range(len(census.softcores))]
        with pytest.raises(StageOrderError, match="which it reads, in pass 1"):
            compute_mapping_stats(census.softcores, core_types_from_declaration(platform["cores"]), runs=runs,
                                  census=census.wire_census, allow_scheduling=scheduling, allow_neuron_splitting=True)

    def test_a_product_that_runs_before_its_payload_write_is_refused(self):
        def stage(kind, **own):
            return SimpleNamespace(kind=kind, name=kind, input_map=(), output_map=(), **own)

        write = stage("compute", compute_op=SimpleNamespace(id=3, input_sources=()))
        placed = SimpleNamespace(soft_core_placements_per_hard_core=[[{"weight_bank_id": 5}]])
        product, bindings = stage("neural", hard_core_mapping=placed), {5: SimpleNamespace(source_node_id=3)}
        require_program_order([write, product], bindings)
        with pytest.raises(StageOrderError, match=r"operand payload of node\(s\) \[3\]"):
            require_program_order([product, write], bindings)

    def test_each_input_slot_is_ordered_on_its_own(self):
        cores, census = [_spec(0, 0, "producer"), _spec(0, 1, "consumer")], SimpleNamespace(pair_wires={(0, 1): 4})
        require_pass_order(cores, census, np.array([[0, 1], [2, 3]]))
        require_pass_order(cores, census, np.array([[0, -1]]))
        with pytest.raises(StageOrderError, match="'consumer' in pass 1 and 'producer', which it reads, in pass 2"):
            require_pass_order(cores, census, np.array([[0, 1], [2, 1]]))
