"""[resident] The layer copies' resident allocation (``layer_copies``): one copies mechanism, two allocations. Under
``group`` (or undeclared) each wavefront group's copies take the chip's free cores with the group alone on it (the
owner's fill rule, a reload per group); under ``resident`` every group's layout, copies included, stays on the chip
together, so the program writes its weights once. A declared allotment (``copies``: per perceptron index, the copies
of each of its banks) replaces the planner's rule in either allocation; under ``resident`` without one the planner's
default (``resident_copies.resident_allotment``) spends the cores left after one copy of every group step by step.

Planner vehicle: 20 x 20 bank instances on 32 x 32 cores, so every copy takes one whole core and the allotments are
hand-counted. Programs: the repository's integer ResNet (W02's vehicle, 160 x 32 cores) at atol 0 on the value
executor and its int64 golden, every core pinned by the fit rule, a group's last pass partial, W15's static check
establishing Theorem 1; and the lane programs, whose two planes state one program of resident copies."""

from __future__ import annotations

from typing import List

import pytest
import torch

from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.platform.mapping_structure import ChipCapabilities, PositionMultiplexingError
from mimarsinan.mapping.support.plan_declarations import layer_copies_declaration
from mimarsinan.mapping.support.resident_copies import greedy_allotment
from mimarsinan.mapping.support.schedule.pass_planner import plan_program_passes, plan_segment_passes
from mimarsinan.mapping.support.wavefront_stages import stage_groups, wavefront_head

from unit.certification.program_check import programs as P
from unit.certification.program_check import unit_vehicles as UV
from unit.chip_simulation.value_run.integer_programs import assert_exact, integer_inputs
from unit.mapping.position_multiplexing import vehicles as W02

from . import vehicles as V

RESIDENT = {"layer_replication": True, "layer_copies": {"allocation": "resident"}}


def _level(bank: int, n: int, level: int, *, segment=0, layer=None) -> List[LayoutSoftCoreSpec]:
    return [LayoutSoftCoreSpec(20, 20, latency_tag=level, segment_id=segment, bank_id=bank, name=f"b{bank}p{i}",
                               perceptron_index=bank if layer is None else layer) for i in range(n)]


def chain():
    """One segment: level 0 (bank 0, 8 positions), level 1 (bank 1, 4 positions, q reads 2q and 2q + 1)."""
    specs = _level(0, 8, 0) + _level(1, 4, 1)
    reads = [frozenset() for _ in range(8)] + [frozenset({2 * q, 2 * q + 1}) for q in range(4)]
    return specs, reads


def two_segments():
    """Segment 0: bank 0 (layer 0, 8 positions); segment 1: bank 1 (layer 1, 4 positions); one level each, so each
    segment is one wavefront group of one key."""
    specs = _level(0, 8, 0, segment=0) + _level(1, 4, 0, segment=1)
    return specs, [frozenset() for _ in specs]


def _cores(count: int):
    return [LayoutHardCoreType(32, 32, count)]


def _segment(specs, reads, count, **kw):
    return plan_segment_passes(specs, count, core_types=_cores(count), max_schedule_passes=64,
                               position_multiplexing=True, pipelined_multiplexing=True, producers=reads, **kw)


def _program(specs, reads, count, **kw):
    return plan_program_passes(specs, _cores(count), max_schedule_passes=64, position_multiplexing=True,
                               pipelined_multiplexing=True, producers=reads, **kw)


def _names(plan):
    return [[s.name for s in chunk] for chunk in plan.pass_lists]


def _loaded(plan) -> int:
    """The cores of the program's loading passes on the 1-core-per-copy vehicle: every group's copies."""
    return sum(sum(g.copies or (1,) * len(g.keys)) for _sid, seg in plan.segments for g in seg.wavefront.groups)


class TestTheDeclaration:
    def test_the_rule_reads_string_indices_and_sorts_them(self):
        assert layer_copies_declaration({"allocation": "resident"}) == {"allocation": "resident", "copies": None}
        assert layer_copies_declaration({"allocation": "group", "copies": {"5": 3, 2: 1}}) == {
            "allocation": "group", "copies": {2: 1, 5: 3}}

    @pytest.mark.parametrize("value,word", [
        ({"copies": {"1": 2}}, "must be a mapping"), ({"allocation": "every"}, "is not one of"),
        ({"allocation": "resident", "copies": [1, 2]}, "must map perceptron indices"),
        ({"allocation": "resident", "copies": {"x": 2}}, "not a perceptron index"),
        ({"allocation": "resident", "copies": {"-1": 2}}, "not a perceptron index"),
        ({"allocation": "resident", "copies": {"3": 0}}, "must be an integer >= 1"),
        ({"allocation": "resident", "copies": {"3": True}}, "must be an integer >= 1"),
        ({"allocation": "resident", "copies": {"3": 2, 3: 1}}, "twice"),
        ({"allocation": "resident", "extra": 1}, "must be a mapping"), ("resident", "must be a mapping")])
    def test_a_malformed_declaration_is_refused_by_name(self, value, word):
        with pytest.raises(PositionMultiplexingError, match=word):
            layer_copies_declaration(value)

    def test_the_capability_needs_layer_replication(self):
        base = dict(allow_scheduling=True, position_multiplexing=True, pipelined_multiplexing=True)
        with pytest.raises(PositionMultiplexingError, match="needs layer_replication"):
            ChipCapabilities(layer_copies={"allocation": "resident"}, **base)
        caps = ChipCapabilities(layer_replication=True, layer_copies={"allocation": "resident"}, **base)
        assert caps.layout_kwargs()["layer_copies"] == {"allocation": "resident"}
        assert "layer_copies" not in ChipCapabilities(layer_replication=True, **base).layout_kwargs()

    def test_the_planner_refuses_an_allotment_without_layer_replication(self):
        specs, reads = chain()
        with pytest.raises(PositionMultiplexingError, match="needs layer_replication"):
            _segment(specs, reads, 6, layer_copies={0: 2})


class TestTheDeclaredAllotment:
    def test_each_key_takes_its_layer_s_copies_and_the_last_pass_is_partial(self):
        """Bank 0 at 3 copies serves 8 positions in passes of 3, 3, 2; bank 1 at its one copy follows each pair."""
        specs, reads = chain()
        plan = _segment(specs, reads, 6, layer_replication=True, layer_copies={0: 3})
        group, = plan.wavefront.groups
        assert group.copies == (3, 1)
        assert _names(plan) == [["b0p0", "b0p1", "b0p2"], ["b0p3", "b0p4", "b0p5", "b1p0"],
                                ["b0p6", "b0p7", "b1p1"], ["b1p2"], ["b1p3"]]

    def test_copies_stop_at_one_per_instance(self):
        specs, reads = chain()
        group, = _segment(specs, reads, 16, layer_replication=True, layer_copies={0: 50, 1: 9}).wavefront.groups
        assert group.copies == (8, 4)

    def test_an_allotment_that_does_not_pack_is_refused_by_name(self):
        specs, reads = chain()
        with pytest.raises(PositionMultiplexingError, match="does not pack on the declared cores"):
            _segment(specs, reads, 6, layer_replication=True, layer_copies={0: 6})

    def test_a_declared_allotment_replaces_the_rule_in_either_allocation(self):
        specs, reads = two_segments()
        for allocation in ("group", "resident"):
            plan = _program(specs, reads, 6, layer_replication=True,
                            layer_copies={"allocation": allocation, "copies": {"0": 2, "1": 4}})
            assert plan.copies == {0: 2, 1: 4}
            assert [g.copies for _s, seg in plan.segments for g in seg.wavefront.groups] == [(2,), (4,)]
            assert plan.total_pass_count == 4 + 1


class TestTheDefaultAllotment:
    def test_the_greedy_rule_by_hand(self):
        """n = (8, 4), one core per copy, budget 4: 8 -> 4 passes (1 core, 4 saved), 4 -> 2 (1 core, 2 saved),
        4 -> 3 (1 core, 1 saved), 3 -> 2 (1 core, 1 saved); then 2 -> 1 costs 4 and 2 -> 1 of layer 1 costs 2."""
        n, t, groups = {0: 8, 1: 4}, {0: 1, 1: 1}, {"a": [0], "b": [1]}
        assert greedy_allotment(n, t, groups, 4) == {0: 4, 1: 2}
        assert greedy_allotment(n, t, groups, 0) == {}
        assert greedy_allotment(n, t, groups, 1) == {0: 2}
        assert greedy_allotment(n, t, groups, 10) == {0: 8, 1: 4}

    def test_a_layer_s_tiles_price_its_steps(self):
        """Layer 1 takes 3 cores a copy: at budget 3 layer 0 gains 4 passes per core and takes the three."""
        assert greedy_allotment({0: 8, 1: 4}, {0: 1, 1: 3}, {"a": [0], "b": [1]}, 3) == {0: 4}

    @pytest.mark.parametrize("count,copies,passes", [(2, None, 12), (3, {0: 2}, 8), (4, {0: 2, 1: 2}, 6),
                                                     (5, {0: 3, 1: 2}, 5), (6, {0: 4, 1: 2}, 4),
                                                     (8, {0: 4, 1: 4}, 3), (12, {0: 8, 1: 4}, 2)])
    def test_the_hand_counted_two_segment_program(self, count, copies, passes):
        """One core per copy: the chip's cores less the two one-copy layouts go to copies, every layout fits side by
        side (the loading passes take at most the chip), and the passes are ceil(8 / r0) + ceil(4 / r1)."""
        specs, reads = two_segments()
        plan = _program(specs, reads, count, **RESIDENT)
        assert (plan.copies or None) == copies
        assert plan.total_pass_count == passes
        assert _loaded(plan) <= count

    def test_a_chip_below_one_copy_of_every_group_is_refused_by_name(self):
        specs, reads = two_segments()
        with pytest.raises(PositionMultiplexingError, match="holds no resident allocation"):
            _program(specs, reads, 1, **RESIDENT)


class TestIdentity:
    def test_undeclared_is_the_merge_branch_s_planner(self):
        specs, reads = chain()
        for kw in ({}, {"layer_replication": True}):
            a = _segment(specs, reads, 6, **kw)
            b = _segment(specs, reads, 6, layer_copies=None, **kw)
            assert a == b

    def test_group_without_an_allotment_is_the_fill_rule_byte_for_byte(self):
        specs, reads = two_segments()
        fill = _program(specs, reads, 6, layer_replication=True)
        group = _program(specs, reads, 6, layer_replication=True, layer_copies={"allocation": "group"})
        assert fill.segments == group.segments and fill.copies is None and group.copies is None
        assert [g.copies for _s, seg in fill.segments for g in seg.wavefront.groups] == [(6,), (4,)]


@pytest.fixture(scope="module")
def resnet():
    return W02.integer_resnet()


def _resnet_cores(count: int):
    return [{"max_axons": 160, "max_neurons": 32, "count": count, "has_bias": True}]


@pytest.fixture(scope="module")
def built(resnet):
    return {count: {name: V.build(resnet.ir, _resnet_cores(count), True, **kw)
                    for name, kw in (("one", {}), ("fill", {"layer_replication": True}), ("resident", RESIDENT))}
            for count in (64, 24, 16)}


def _pinned(hybrid) -> bool:
    return all(getattr(s, "schedule_resident_cores", None) == frozenset(range(len(s.hard_core_mapping.cores)))
               for s in V.neural(hybrid))


def _loading_cores(hybrid) -> int:
    return sum(len(s.hard_core_mapping.cores) for s in V.neural(hybrid) if not s.schedule_weights_resident)


class TestTheIntegerResNet:
    @pytest.mark.parametrize("count", [64, 24, 16])
    def test_resident_copies_equal_the_identity_and_the_golden_at_atol_0(self, resnet, built, count):
        from mimarsinan.chip_simulation.value_run.int64_golden import run_golden as golden
        x = integer_inputs(resnet, 8)
        hybrid = built[count]["resident"]
        want = V.value(resnet.identity().hybrid_mapping, x)
        assert_exact(V.value(hybrid, x), want)
        codes, steps = golden(hybrid, x)
        assert_exact(torch.as_tensor(codes * steps), want)

    @pytest.mark.parametrize("count", [64, 24, 16])
    def test_every_layout_stays_loaded_and_the_passes_fall(self, built, count):
        """The resident program's loading passes fit the chip side by side, so the fit rule pins every core (written
        once); the fill rule's do not; and the copies cut the one-copy program's passes."""
        one, fill, resident = (built[count][k] for k in ("one", "fill", "resident"))
        assert _pinned(resident) and _loading_cores(resident) <= count
        assert not _pinned(fill) and _loading_cores(fill) > count
        assert len(V.neural(resident)) < len(V.neural(one))
        assert len(V.heads(resident)) == len(V.heads(fill)) == len(V.heads(one))

    @pytest.mark.parametrize("count", [24])
    def test_a_group_s_last_pass_is_partial(self, resnet, built, count):
        """Some bank of some wavefront group runs fewer instances in one of its passes than in another (a key whose
        instances its copies do not divide), and the program stays exact (the test above)."""
        hybrid = built[count]["resident"]
        bank = {int(n.id): n.weight_bank_id for n in resnet.ir.get_neural_cores()}
        groups = stage_groups(hybrid.stages)
        per_bank: dict = {}
        for index, stage in enumerate(hybrid.stages):
            if stage.kind != "neural" or groups[index] is None:
                continue
            counts: dict = {}
            for placements in stage.hard_core_mapping.soft_core_placements_per_hard_core:
                for p in placements:
                    b = bank.get(int(p["ir_node_id"]))
                    if b is not None:
                        counts[b] = counts.get(b, 0) + 1
            for b, c in counts.items():
                per_bank.setdefault((groups[index], b), []).append(c)
        assert any(len(c) > 1 and min(c) < max(c) for c in per_bank.values()), per_bank

    @pytest.mark.parametrize("count", [24, 16])
    def test_w15_establishes_theorem_1(self, resnet, built, count):
        report = P.run(built[count]["resident"], resnet.ir, UV.value_decl(_resnet_cores(count)))
        assert report.established("theorem1"), (report.theorem1, report.failures_by_condition())

    def test_the_default_s_allotment_declared_builds_the_same_program(self, resnet, built):
        """The allotment the builder resolves under ``resident``, declared as ``copies`` (the form a search sets),
        builds the same passes and the same layouts."""
        from mimarsinan.mapping.layout.segmentation import partition_ir_graph
        from mimarsinan.mapping.packing.scheduled_plan_inputs import _resolved_keys
        caps = V.capabilities(True, **RESIDENT)
        keys = _resolved_keys(
            partition_ir_graph(resnet.ir), cores_config=_resnet_cores(24), ir_graph=resnet.ir,
            layer_copies=caps.layer_copies, max_schedule_passes=caps.max_schedule_passes,
            allow_coalescing=caps.allow_coalescing, allow_neuron_splitting=caps.allow_neuron_splitting,
            position_multiplexing=True, pipelined_multiplexing=True, multiplexed_layers=None, layer_replication=True,
            wavefront_group_cores=None, batch_pipeline_slots=None, carry_input_slots=None, wavefront_group_ends=None)
        copies = keys[0]["layer_copies"]
        assert all(own == {"layer_copies": copies, "wavefront_group_ends": None, "stationary": None} for own in keys)
        assert copies and all(int(v) > 1 for v in copies.values())
        declared = V.build(resnet.ir, _resnet_cores(24), True, layer_replication=True,
                           layer_copies={"allocation": "resident", "copies": {str(k): v for k, v in copies.items()}})
        default = built[24]["resident"]
        assert len(V.neural(declared)) == len(V.neural(default))
        assert ([wavefront_head(s).layout_cores for s in V.heads(declared)]
                == [wavefront_head(s).layout_cores for s in V.heads(default)])


@pytest.mark.parametrize("count", [8, 16])
def test_both_planes_state_the_resident_program(count):
    """The lane-fused residual program: the candidate plane and the builder state one program of resident copies
    (passes, physical cores and cells per pass, the cores each pass writes per period, the carry census)."""
    from unit.mapping.lanes.lane_planes import builder_plane, candidate_plane
    from unit.mapping.lanes.test_lane_shape_walk import FIXTURES, _assert_same, _fixture
    platform, program = _fixture("residual", ("L", "E"), multiplexing=True, axons=256, neurons=64, count=count,
                                 passes=1 << 16, coalescing=True, hardware_bias=True)
    platform["pipelined_multiplexing"] = True
    platform.update(RESIDENT)
    candidate, builder = candidate_plane(program, platform, FIXTURES["residual"][2]), builder_plane(program, platform)
    _assert_same(candidate, builder)


def test_a_lane_chip_below_one_copy_of_every_group_is_refused_by_name():
    """The residual lane program needs 7 cores for one copy of every group side by side: 3 cores refuse by name."""
    from unit.mapping.lanes.lane_planes import builder_plane
    from unit.mapping.lanes.test_lane_shape_walk import _fixture
    platform, program = _fixture("residual", ("L", "E"), multiplexing=True, axons=256, neurons=64, count=3,
                                 passes=1 << 16, coalescing=True, hardware_bias=True)
    platform["pipelined_multiplexing"] = True
    platform.update(RESIDENT)
    with pytest.raises(PositionMultiplexingError, match="holds no resident allocation"):
        builder_plane(program, platform)
