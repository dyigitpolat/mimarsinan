"""Shared kernels in a program with dynamic-weight cores, decided per segment: a segment that holds an operand bank
(its payload is written anew for every input) takes the capacity split, as undeclared, and every other segment holds
one copy of each bank. Attention programs (softmax and ReLU forms, a two-head block) on 64 x 64 cores: outputs equal
the single pass at atol 0, the static check establishes the program, both planes plan the same passes. What a payload
forbids is refused by name: a batch pipeline, and resident copies where operand cores are a pool of their own."""

from __future__ import annotations

import copy

import pytest
import torch

from mimarsinan.certification.program_check.report import FAILED
from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.config_schema.registry.core_type_doors import platform_operand_plan_errors
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.packing.canonical import OPERAND_ROLE, declared_core_roles
from mimarsinan.mapping.platform.mapping_structure import BatchPipelineError, PositionMultiplexingError
from mimarsinan.mapping.support.schedule.pass_planner import plan_program_passes, plan_segment_passes
from mimarsinan.mapping.weight_programming import weight_programming_report

from unit.certification.program_check import programs as P
from unit.certification.program_check import unit_vehicles as UV
from unit.chip_simulation.value_run.operand_programs import image_inputs
from unit.mapping.packing.test_operand_sign_granularity import OPERAND, STATIC, SYNAPSE, _document
from unit.config_schema.test_target_doors import PC, _refused_by_name, _verdicts

from . import vehicles as V

CORE = {"max_axons": 64, "max_neurons": 64, "count": 3, "has_bias": True}
#: One core type that takes both roles (the ViT rows' chip), and operand cores apart from the static ones.
ONE_POOL = [{**CORE, "operand": {"payload_bits": 8}}]
TWO_POOLS = [dict(CORE), {**CORE, "max_axons": 32, "operand": {"payload_bits": 8}}]
FORMS = ("softmax", "relu")
IN_TURN, SHARED_PASSES = {}, {"pipelined_multiplexing": True}


def _ir(form):
    return UV.operand_program(form).ir


def _build(form, cores, shared, **kwargs):
    return V.build(copy.deepcopy(_ir(form)), copy.deepcopy(cores), shared, allow_neuron_splitting=True, **kwargs)


def _value(program, x):
    with torch.no_grad():
        return ValueHybridCoreFlow(program, dtype=torch.float64, device="cpu")(x)


def _operand_banks(stage, program):
    banks = set(program.dynamic_bank_bindings)
    return {int(p["weight_bank_id"]) for core in stage.hard_core_mapping.soft_core_placements_per_hard_core
            for p in core if p.get("weight_bank_id") is not None} & banks


def _by_segment(program):
    out = {}
    for stage in V.neural(program):
        out.setdefault(int(stage.schedule_segment_index), []).append(stage)
    return out


def _shape(stages):
    return [(len(s.hard_core_mapping.cores), sorted(
        (int(p["ir_node_id"]), int(p["axon_offset"]), int(p["neuron_offset"]))
        for core in s.hard_core_mapping.soft_core_placements_per_hard_core for p in core)) for s in stages]


class TestThePlanner:
    def _specs(self):
        static = [LayoutSoftCoreSpec(8, 8, latency_tag=0, segment_id=0, bank_id=1, name=f"s{i}") for i in range(4)]
        operand = [LayoutSoftCoreSpec(8, 8, latency_tag=0, segment_id=1, bank_id=7, core_role=OPERAND_ROLE,
                                      name=f"o{i}") for i in range(3)]
        beside = [LayoutSoftCoreSpec(8, 8, latency_tag=1, segment_id=1, bank_id=8, name=f"b{i}") for i in range(3)]
        return static, operand + beside

    def test_the_static_segment_shares_and_the_operand_segment_plans_as_undeclared(self):
        static, operand = self._specs()
        types = [LayoutHardCoreType(8, 8, 2)]
        plan = plan_program_passes(static + operand, types, max_schedule_passes=64, position_multiplexing=True)
        (_, shared), (_, split) = plan.segments
        assert shared.run_heads == (True, False, False, False)
        undeclared = plan_segment_passes(operand, 2, core_types=types, max_schedule_passes=64)
        assert split == undeclared and split.feasible and split.run_heads is None and not any(split.resident_flags)

    @pytest.mark.parametrize("extra", [IN_TURN, SHARED_PASSES], ids=["in_turn", "shared_passes"])
    def test_a_segment_of_operand_banks_alone_takes_the_capacity_split(self, extra):
        _, operand = self._specs()
        plan = plan_segment_passes(operand[:3], 4, core_types=[LayoutHardCoreType(16, 16, 4)],
                                   position_multiplexing=True, **extra)
        assert plan.feasible and plan.run_heads is None and plan.wavefront is None and not plan.residency_applied

    def test_a_batch_pipeline_is_refused_by_name(self):
        _, operand = self._specs()
        slots = {"position_multiplexing": True, "pipelined_multiplexing": True, "batch_pipeline_slots": 2,
                 "carry_input_slots": 2}
        with pytest.raises(BatchPipelineError, match="operand bank's payload is written anew for every input"):
            plan_segment_passes(operand, 4, core_types=[LayoutHardCoreType(16, 16, 4)], max_schedule_passes=64,
                                producers=[frozenset()] * 6, **slots)


@pytest.mark.parametrize("extra", [IN_TURN, SHARED_PASSES], ids=["in_turn", "shared_passes"])
@pytest.mark.parametrize("cores", [ONE_POOL, TWO_POOLS], ids=["one_pool", "two_pools"])
@pytest.mark.parametrize("form", FORMS)
class TestThePrograms:
    def test_outputs_equal_the_single_pass_and_the_check_establishes_it(self, form, cores, extra):
        program = _build(form, cores, True, **extra)
        x = image_inputs(8)
        assert torch.equal(_value(program, x), _value(UV.operand_program(form).identity_mapping(), x))
        report = P.run(program, _ir(form), UV.value_decl(cores))
        assert report.established("theorem1"), (report.theorem1, report.failures_by_condition())

    def test_each_segment_decides(self, form, cores, extra):
        """An operand segment is the undeclared program's; every other segment loads each of its banks once."""
        declared, undeclared = (_by_segment(_build(form, cores, shared, **(extra if shared else {})))
                                for shared in (True, False))
        assert declared.keys() == undeclared.keys()
        program = _build(form, cores, True, **extra)
        kinds = {segment: any(_operand_banks(s, program) for s in stages) for segment, stages in declared.items()}
        assert set(kinds.values()) == {True, False}
        for segment, operand in kinds.items():
            if operand:
                assert _shape(declared[segment]) == _shape(undeclared[segment])
                assert not any(s.schedule_weights_resident for s in declared[segment])
                continue
            loads = [int(p["weight_bank_id"]) for s in declared[segment] if not s.schedule_weights_resident
                     for core in s.hard_core_mapping.soft_core_placements_per_hard_core for p in core
                     if p.get("weight_bank_id") is not None]
            assert len(loads) == len(set(loads))   # none in the readout's segment, whose one core owns its weights
        assert any(s.schedule_weights_resident for stages in declared.values() for s in stages)

    def test_it_writes_fewer_weights_than_undeclared(self, form, cores, extra):
        declared, undeclared = (weight_programming_report(_build(form, cores, shared, **(extra if shared else {})))
                                for shared in (True, False))
        assert declared.params_programmed < undeclared.params_programmed


def test_both_planes_plan_the_same_passes():
    ir = _ir("softmax")
    specs, runs = list(ir.layout_softcores), V.ir_runs(ir)
    types = [LayoutHardCoreType(int(c["max_axons"]), int(c["max_neurons"]), int(c["count"]), accepted_roles=roles)
             for c, roles in zip(TWO_POOLS, declared_core_roles(TWO_POOLS))]
    plan = plan_program_passes(specs, types, runs=runs, allow_splitting=True, max_schedule_passes=V.PASSES,
                               position_multiplexing=True)
    built = V.neural(_build("softmax", TWO_POOLS, True))
    assert list(plan.resident_flags) == [bool(s.schedule_weights_resident) for s in built]


def test_a_payload_pass_marked_resident_fails_the_check():
    """The fault: a later pass of an operand segment claims the weights of the pass before it."""
    program = _build("relu", ONE_POOL, True)
    stages = next(stages for stages in _by_segment(program).values()
                  if len(stages) > 1 and any(_operand_banks(s, program) for s in stages))
    stages[1].schedule_weights_resident = True
    result = P.run(program, _ir("relu"), UV.value_decl(ONE_POOL)).results["H10"]
    assert result.status == FAILED


class TestTheDoors:
    STATE = {"allow_scheduling": True, "lif_depth_balancing_relays": False}

    def test_the_declaration_admits_both_values(self):
        entry = REGISTRY["position_multiplexing"]
        assert tuple(entry.legal_values({**self.STATE, "cores": [STATIC, OPERAND]})) == (False, True)

    def test_every_door_admits_shared_kernels_beside_operand_cores(self, tmp_path):
        doc = _document([{**STATIC, **SYNAPSE}, OPERAND])
        doc[PC] = {**doc[PC], "allow_scheduling": True, "position_multiplexing": True, "pipelined_multiplexing": True}
        assert _verdicts(doc, tmp_path) == ([], [], None)

    def test_every_door_refuses_a_batch_pipeline_beside_them(self, tmp_path):
        doc = _document([{**STATIC, **SYNAPSE}, OPERAND])
        doc[PC] = {**doc[PC], "allow_scheduling": True, "position_multiplexing": True, "pipelined_multiplexing": True,
                   "batch_pipeline_slots": 2, "carry_input_slots": 2}
        _refused_by_name(doc, tmp_path, "batch_pipeline_slots 2")

    def test_resident_copies_need_one_pool(self):
        copies = {"layer_copies": {"allocation": "resident"}}
        assert platform_operand_plan_errors({"cores": ONE_POOL, **copies}) == []
        (error,) = platform_operand_plan_errors({"cores": TWO_POOLS, **copies})
        assert "operand cores apart from its static cores" in error
        declared = {"pipelined_multiplexing": True, "layer_replication": True, **copies}
        with pytest.raises(PositionMultiplexingError, match="apart from its static cores"):
            _build("relu", [{**c, "count": 200} for c in TWO_POOLS], True, **declared)

    def test_resident_copies_on_one_pool_write_once_and_stay_exact(self):
        chip = [{**ONE_POOL[0], "count": 200}]
        program = _build("relu", chip, True, pipelined_multiplexing=True, layer_replication=True,
                         layer_copies={"allocation": "resident"})
        x = image_inputs(4)
        assert torch.equal(_value(program, x), _value(UV.operand_program("relu").identity_mapping(), x))
