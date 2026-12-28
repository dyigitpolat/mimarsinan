"""[partition] The partition of a program into wavefront groups stated as data (``wavefront_group_ends``): the program's
levels, numbered from 0 segment by segment, after which a group ends. It replaces the planner's closing rule, moves
no value and is refused by name where the planner cannot serve it.

Planner vehicle: 20 x 20 bank instances on 32 x 32 cores (one core per copy, hand-counted). Programs: the lane-fused
residual block at atol 0 on the value executor and its int64 golden, with Theorem 1 established by the static check,
and its two planes, which state one program."""

from __future__ import annotations

import pytest
import torch

from mimarsinan.chip_simulation.value_run.int64_golden import run_golden
from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.config_schema.registry.value_schema import value_errors
from mimarsinan.mapping.layout.layout_types import LayoutSoftCoreSpec
from mimarsinan.mapping.platform.mapping_structure import ChipCapabilities, PositionMultiplexingError
from mimarsinan.mapping.support.plan_declarations import wavefront_group_ends_declaration
from mimarsinan.mapping.support.wavefront_groups import segment_group_ends
from mimarsinan.mapping.support.wavefront_stages import wavefront_head

from unit.certification.program_check import programs as P
from unit.certification.program_check import unit_vehicles as UV
from unit.chip_simulation.value_run.integer_programs import assert_exact, integer_inputs

from . import vehicles as V
from .test_resident_copies import _level, _names, _program, _segment, chain, two_segments

KEY = "wavefront_group_ends"


def long_chain(positions: int = 4, levels: int = 3):
    """One segment of ``levels`` levels, bank q at level q, position p of a level reading position p of the one
    before."""
    specs, reads = [], []
    for q in range(levels):
        specs += _level(q, positions, q)
        reads += [frozenset() if q == 0 else frozenset({(q - 1) * positions + p}) for p in range(positions)]
    return specs, reads


def _groups(plan):
    return [tuple(g.levels) for g in plan.wavefront.groups]


class TestTheDeclaration:
    def test_the_rule_reads_a_list_of_levels(self):
        assert wavefront_group_ends_declaration([0, 3, 7]) == (0, 3, 7) and wavefront_group_ends_declaration([]) == ()

    @pytest.mark.parametrize("value,word", [
        ("0,3", "must be a list"), ({"0": 3}, "must be a list"), (4, "must be a list"), ([0, 0], "increasing order"),
        ([3, 1], "increasing order"), ([-1], "integers >= 0"), ([True], "integers >= 0"), ([1.0], "integers >= 0")])
    def test_a_malformed_declaration_is_refused_by_name(self, value, word):
        with pytest.raises(PositionMultiplexingError, match=word):
            wavefront_group_ends_declaration(value)

    def test_the_registry_schema_judges_the_list(self):
        schema = REGISTRY[KEY].value_schema
        assert not value_errors(schema, [0, 2], KEY) and value_errors(schema, [-1], KEY)
        assert str(REGISTRY[KEY].decision_class) == "cost_only"

    def test_the_capability_serves_it_when_declared_and_needs_the_wavefront(self):
        base = dict(allow_scheduling=True, position_multiplexing=True)
        assert KEY not in ChipCapabilities(pipelined_multiplexing=True, **base).layout_kwargs()
        caps = ChipCapabilities.from_platform_constraints({**base, "pipelined_multiplexing": True, KEY: [1, 4]})
        assert caps.layout_kwargs()[KEY] == (1, 4)
        with pytest.raises(PositionMultiplexingError, match="needs pipelined_multiplexing"):
            ChipCapabilities(wavefront_group_ends=(1,), **base)
        with pytest.raises(PositionMultiplexingError, match="wavefront_group_cores"):
            ChipCapabilities(wavefront_group_ends=(1,), pipelined_multiplexing=True, layer_replication=True,
                             wavefront_group_cores=3, **base)


class TestThePlanner:
    def test_the_closing_rule_s_own_ends_declared_give_its_plan(self):
        specs, reads = long_chain(levels=4)
        rule = _segment(specs, reads, 3, layer_replication=True)
        assert _groups(rule) == [(0, 1, 2), (3,)]
        assert _segment(specs, reads, 3, layer_replication=True, wavefront_group_ends=(2,)) == rule
        assert _segment(specs, reads, 3, layer_replication=True, wavefront_group_ends=(2, 3)) == rule

    def test_a_declared_end_gives_each_group_the_whole_chip(self):
        """Six cores: one group holds copies (4, 2) and takes 3 passes; ended after level 0, bank 0 takes 6 copies
        (8 positions in 2 passes) and bank 1 its 4 (1 pass)."""
        specs, reads = chain()
        plan = _segment(specs, reads, 6, layer_replication=True, wavefront_group_ends=(0,))
        assert _groups(plan) == [(0,), (1,)]
        assert [g.copies for g in plan.wavefront.groups] == [(6,), (4,)]
        assert _names(plan) == [[f"b0p{i}" for i in range(6)], ["b0p6", "b0p7"], [f"b1p{i}" for i in range(4)]]

    def test_no_end_is_one_group_per_segment(self):
        specs, reads = long_chain(levels=3)
        assert _groups(_segment(specs, reads, 3, wavefront_group_ends=())) == [(0, 1, 2)]

    def test_the_ends_number_the_program_s_levels_segment_by_segment(self):
        a, ra = long_chain(levels=2)
        b, rb = long_chain(levels=3)
        specs = a + [LayoutSoftCoreSpec(20, 20, latency_tag=int(s.latency_tag or 0) + 7, segment_id=1,
                                        bank_id=int(s.bank_id or 0) + 5, perceptron_index=int(s.bank_id or 0) + 5,
                                        name=f"s{s.name}") for s in b]
        reads = ra + [frozenset(len(a) + p for p in r) for r in rb]
        assert segment_group_ends((0, 3), [a, b]) == [(0,), (1,)]
        plan = _program(specs, reads, 8, wavefront_group_ends=(0, 3))
        assert [_groups(seg) for _sid, seg in plan.segments] == [[(0,), (1,)], [(7, 8), (9,)]]
        closed = _program(specs, reads, 8, wavefront_group_ends=(0, 1, 3, 4))  # a segment's own end may be named
        assert closed.segments == plan.segments

    def test_the_batch_pipeline_shares_the_declared_groups(self):
        specs, reads = chain()
        plan = _segment(specs, reads, 6, layer_replication=True, wavefront_group_ends=(0,), batch_pipeline_slots=2,
                        carry_input_slots=2)
        assert _groups(plan) == [(0,), (1,)] and len(plan.pass_lists) == 3 + 2  # ceil(16 / 6) and ceil(8 / 4)

    @pytest.mark.parametrize("ends,word", [((4,), "the program has 3"), ((0, 9), "the program has 3")])
    def test_a_level_the_program_does_not_have_is_refused_by_name(self, ends, word):
        specs, reads = long_chain(levels=3)
        with pytest.raises(PositionMultiplexingError, match=word):
            _program(specs, reads, 3, wavefront_group_ends=ends)

    def test_a_group_that_does_not_pack_is_refused_by_name(self):
        specs, reads = long_chain(levels=3)
        with pytest.raises(PositionMultiplexingError, match="does not pack on the cores it may use"):
            _segment(specs, reads, 2, wavefront_group_ends=())

    def test_a_level_that_shares_no_bank_is_a_group_of_its_own(self):
        specs, reads = long_chain(levels=3)
        specs[4:8] = [LayoutSoftCoreSpec(20, 20, latency_tag=1, segment_id=0, name=f"own{i}", perceptron_index=1)
                      for i in range(4)]
        plan = _segment(specs, reads, 6, wavefront_group_ends=(0, 1))
        assert [(g.pipelined, tuple(g.levels)) for g in plan.wavefront.groups] == [
            (True, (0,)), (False, (1,)), (True, (2,))]
        with pytest.raises(PositionMultiplexingError, match="share no bank"):
            _segment(specs, reads, 6, wavefront_group_ends=(1,))

    def test_an_end_inside_a_segment_without_a_wavefront_is_refused_by_name(self):
        specs = [LayoutSoftCoreSpec(20, 20, latency_tag=q, segment_id=0, name=f"own{q}") for q in range(2)]
        reads = [frozenset(), frozenset({0})]
        with pytest.raises(PositionMultiplexingError, match="runs no wavefront group"):
            _segment(specs, reads, 2, wavefront_group_ends=(0,))
        assert _segment(specs, reads, 2, wavefront_group_ends=(1,)) == _segment(specs, reads, 2)

    def test_beside_the_closing_rule_s_bound_it_is_refused_by_name(self):
        specs, reads = chain()
        with pytest.raises(PositionMultiplexingError, match="declare one of them"):
            _segment(specs, reads, 6, layer_replication=True, wavefront_group_cores=2, wavefront_group_ends=(0,))

    def test_undeclared_every_plan_is_the_planner_s(self):
        specs, reads = two_segments()
        assert _program(specs, reads, 6, layer_replication=True) == _program(
            specs, reads, 6, layer_replication=True, wavefront_group_ends=None)


@pytest.fixture(scope="module")
def block():
    """The lane-fused residual block: one segment of five levels and the classifier's."""
    return V.lane_program("block")


class TestTheLaneProgram:
    @pytest.mark.parametrize("ends", [(0, 2), (1,), (0, 1, 2, 3)], ids=["three", "two", "levelwise"])
    @pytest.mark.parametrize("keys", [{}, {"layer_replication": True},
                                      {"layer_replication": True, "batch_pipeline_slots": 2, "carry_input_slots": 2}],
                             ids=["one_copy", "copies", "slots"])
    def test_a_declared_partition_equals_the_identity_and_theorem_1_holds(self, block, keys, ends):
        x = integer_inputs(block, 8)
        want = V.value(block.identity().hybrid_mapping, x)
        hybrid = V.build(block.ir, V.cores(8), True, wavefront_group_ends=ends, **keys)
        assert [len(wavefront_head(s).levels) for s in V.heads(hybrid)] == [
            b - a for a, b in zip((-1,) + ends, ends + (4,))]
        assert_exact(V.value(hybrid, x), want)
        codes, steps = run_golden(hybrid, x)
        assert_exact(torch.as_tensor(codes * steps), want)
        report = P.run(hybrid, block.ir, UV.value_decl(V.cores(8)))
        assert report.established("theorem1"), (report.theorem1, report.failures_by_condition())

    def test_a_head_that_states_another_partition_is_caught(self, block):
        """Seeded fault: a head states a group one pass longer than the passes that run on its layout."""
        hybrid = V.build(block.ir, V.cores(8), True, wavefront_group_ends=(1,))
        head = V.heads(hybrid)[0]
        stated = wavefront_head(head)
        head.schedule_wavefront = type(stated)(stated.levels, stated.passes + 1, stated.layout_cores)
        report = P.run(hybrid, block.ir, UV.value_decl(V.cores(8)))
        assert not report.established("theorem1") and "H10" in report.failures_by_condition()


@pytest.mark.parametrize("keys", [{}, {"layer_replication": True}], ids=["one_copy", "copies"])
def test_both_planes_state_the_declared_partition(keys):
    from unit.mapping.lanes.lane_planes import builder_plane, candidate_plane
    from unit.mapping.lanes.test_lane_shape_walk import FIXTURES, _assert_same, _fixture
    platform, program = _fixture("residual", ("L", "E"), multiplexing=True, axons=256, neurons=64, count=8,
                                 passes=1 << 16, coalescing=True, hardware_bias=True)
    platform.update(pipelined_multiplexing=True, **keys)
    closed = builder_plane(program, platform)
    platform[KEY] = [0]
    candidate, builder = candidate_plane(program, platform, FIXTURES["residual"][2]), builder_plane(program, platform)
    _assert_same(candidate, builder)
    assert builder["passes"] != closed["passes"] or builder["tiles"] != closed["tiles"]
