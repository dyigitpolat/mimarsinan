"""The shape-only plan of a program with dynamic operand banks is the plan of the program the builder builds.

The vehicle is the operand certificates' attention block (``operand_programs.attention_program``) on cores of 64 x 8,
where the q/k/v layer is three tiles per token (q, k, v) and each product's payload reads one tile kind only. The
payload write of a product runs right after the last node it reads (``mappers/operand/emission.py``), so k's write
runs between the last token's k tile and its v tile, and that v tile is a segment of its own in the built program. A
shape-only walk that keeps the write where it was emitted, after every tile, plans one segment less per block: on
ViT-Lite-7/4 at 29 cores 1,493 passes, 86 of them writing, against 1,500 and 93 built.
"""

from __future__ import annotations

import contextlib
import functools
import io

import pytest
import torch

from mimarsinan.deployment_record.introspection import scaling_ladder as LD
from mimarsinan.mapping.ir import ComputeOp
from mimarsinan.mapping.ir_mapping_class import IRMapping
from mimarsinan.mapping.latency.ir import IRLatency
from mimarsinan.mapping.layout.layout_ir_mapping import LayoutIRMapping
from mimarsinan.mapping.layout.segmentation import NeuralSegment, partition_ir_graph
from mimarsinan.mapping.platform.mapping_structure import ResidencyPlanError
from mimarsinan.mapping.support.residency_rules import ProgramGraph, require_segmentation_parity, spec_runs
from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline
from unit.chip_simulation.value_run.operand_programs import attention_program, image_inputs, operand_platform
from unit.mapping.lanes.lane_planes import builder_plane, candidate_plane, network_of

GEOMETRY = dict(max_axons=64, max_neurons=8, hardware_bias=True, allow_coalescing=True)
CLASSES = 5
#: The declared schedules: every position its own instance, one stored copy per kernel, and pass sharing beside it.
SCHEDULES = {
    "replicated": {},
    "multiplexed": {"position_multiplexing": True},
    "pipelined": {"position_multiplexing": True, "pipelined_multiplexing": True},
}
#: Core budgets as shares of the program's packed tiles F (1: every weight on the chip at once).
BUDGETS = {"full": 1, "half": 2, "eighth": 8}
BLOCKS = [("softmax", 1), ("softmax", 2), ("relu", 1)]


def _platform(count: int, **keys) -> dict:
    platform = operand_platform(cores=[{"max_axons": GEOMETRY["max_axons"], "max_neurons": GEOMETRY["max_neurons"],
                                        "count": int(count), "has_bias": True,
                                        "operand": {"payload_bits": 8, "write_source": "host"}}])
    return {**platform, "weight_bits": 8, "core_semantics": "mvm", "simulation_steps": 1, "allow_coalescing": True,
            "allow_neuron_splitting": True, "allow_scheduling": True, "max_schedule_passes": 4096, **keys}


@functools.lru_cache(maxsize=None)
def _program(attention: str, depth: int):
    with contextlib.redirect_stdout(io.StringIO()):
        program = attention_program(attention, block={"depth": depth}, platform=_platform(4096), geometry=GEOMETRY)
        IRLatency(program.ir).calculate()
    program.model.get_mapper_repr().clear_ir_caches()
    return program


@functools.lru_cache(maxsize=None)
def _tiles(attention: str, depth: int) -> int:
    program, platform = _program(attention, depth), _platform(4096)
    return LD.packed_tiles(LD.shape_census(network_of(program, CLASSES), platform), platform)


def _cells(mapping) -> list:
    """The cells each built pass holds, the operand banks' among them (the candidate plane states one count)."""
    from mimarsinan.deployment_record.build.program_census import mapping_program_passes

    return [int(sum(row.core_cells)) + int(row.producer_cells) for row in mapping_program_passes(mapping).rows]


def _walks(program):
    """(the IR's node ids in program order, the shape-only walk, the IR walk) of the block's mapper graph."""
    rep = program.model.get_mapper_repr()
    ir_walk = IRMapping(q_max=127.0, firing_mode="Default", **GEOMETRY)
    with contextlib.redirect_stdout(io.StringIO()):
        ir = ir_walk.map(rep)
    rep.clear_ir_caches()
    layout = LayoutIRMapping(collect_wire_census=True, **GEOMETRY)
    layout.collect_layout_softcores(rep)
    return ir, layout, ir_walk


@pytest.mark.parametrize("schedule", sorted(SCHEDULES))
@pytest.mark.parametrize("budget", sorted(BUDGETS))
@pytest.mark.parametrize("attention,depth", BLOCKS)
def test_both_planes_state_one_operand_program(attention, depth, budget, schedule):
    program = _program(attention, depth)
    count = -(-_tiles(attention, depth) // BUDGETS[budget])
    platform = _platform(count, **SCHEDULES[schedule])
    candidate, builder = candidate_plane(program, platform, CLASSES), builder_plane(program, platform)
    for key in ("segments", "specs", "passes", "tiles", "written", "carry"):
        assert candidate[key] == builder[key], f"{key}: shape-only {candidate[key]} != built {builder[key]}"
    assert candidate["cells"] == _cells(build_hybrid_mapping_for_pipeline(program.ir, platform))
    if budget == "eighth":
        assert builder["passes"] > builder["segments"]


def test_the_vehicles_payload_write_splits_the_layer_it_reads():
    """The case is not empty: k's write runs before the last token's v tile, which is a segment of its own."""
    segments = [s for s in partition_ir_graph(_program("softmax", 1).ir) if isinstance(s, NeuralSegment)]
    layers = [{n.perceptron_index for n in s.nodes} for s in segments]
    assert any(len(s.nodes) == 1 and layers[k] <= layers[k - 1] for k, s in enumerate(segments) if k)


@pytest.mark.parametrize("attention", ["softmax", "relu"])
def test_every_walk_states_the_program_order_of_the_ir(attention):
    ir, layout, ir_walk = _walks(_program(attention, 2))
    order = [int(n.id) for n in ir.nodes]
    assert order != sorted(order), "a payload write runs before nodes emitted before it"
    assert layout.program_order() == ir_walk.program_order() == order
    specs = {int(n.id): int(n.layout_softcore_index) for n in ir.get_neural_cores()}
    built, walked = ProgramGraph.of_ir(ir, specs), ProgramGraph.of_walk(layout)
    assert (walked.ids, walked.specs) == (built.ids, built.specs)
    assert walked.reference_runs() == built.reference_runs()
    assert walked.depth_segments() == built.depth_segments()
    assert spec_runs(layout) == spec_runs(ir_walk) == built.spec_runs(len(specs))


def test_the_ir_order_runs_every_node_after_the_nodes_it_reads():
    ir, _layout, _ir_walk = _walks(_program("relu", 2))
    seen = set()
    for node in ir.nodes:
        reads = {int(s.node_id) for s in node.input_sources.flatten() if int(s.node_id) >= 0}
        bank = getattr(node, "weight_bank_id", None)
        if bank in ir.dynamic_bank_bindings:
            reads.add(int(ir.dynamic_bank_bindings[bank].source_node_id))
        assert reads <= seen, (node.name, sorted(reads - seen))
        seen.add(int(node.id))
    assert any(isinstance(n, ComputeOp) and n.op_type == "OperandWrite" for n in ir.nodes)


def test_both_planes_refuse_a_residency_plan_whose_segments_change_an_edge():
    """The ReLU form's second product streams from the first inside one run of the built program and across a segment
    boundary in the depth segments: the builder refuses the key by name, and so does the shape-only plane."""
    ir, layout, _ir_walk = _walks(_program("relu", 1))
    specs = {int(n.id): int(n.layout_softcore_index) for n in ir.get_neural_cores()}
    messages = []
    for graph in (ProgramGraph.of_ir(ir, specs), ProgramGraph.of_walk(layout)):
        with pytest.raises(ResidencyPlanError, match="change class") as refusal:
            require_segmentation_parity(graph)
        messages.append(str(refusal.value))
    assert messages[0] == messages[1]


@pytest.mark.parametrize("attention", ["softmax", "relu"])
def test_the_built_program_computes_the_identity_program(attention):
    from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow

    program = _program(attention, 1)
    platform = _platform(-(-_tiles(attention, 1) // 8), **SCHEDULES["pipelined"])
    x = image_inputs(8)
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        want = program.identity()(x)
        built = ValueHybridCoreFlow(build_hybrid_mapping_for_pipeline(program.ir, platform), dtype=torch.float64,
                                    device="cpu")
        got = built(x).reshape(want.shape)
    assert torch.equal(got, want) and float(want.abs().sum()) > 0
