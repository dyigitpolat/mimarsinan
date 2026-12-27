"""[partition] Layers that stay on fixed cores over every wavefront group and every batch (``layer_copies`` with
``stationary``): their copies are written once, every other layer's groups run in turn on the cores left.

Planner vehicle: 20 x 20 bank instances on 32 x 32 cores (one core per copy, hand-counted). Programs: the lane-fused
residual block at atol 0 on the value executor and its int64 golden, with Theorem 1 established and its period writes
hand-counted, and its two planes, which state one program. The static check's pinned fit reads every pass once any pass states a pin."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch

from mimarsinan.chip_simulation.value_run.int64_golden import run_golden
from mimarsinan.deployment_record.build.program_census import mapping_program_passes, record_program_passes
from mimarsinan.deployment_record.build.write_census import period_census
from mimarsinan.deployment_record.design_point.pricing import executed_record
from mimarsinan.deployment_record.quantities.planes.loads import record_load_inputs
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.platform.mapping_structure import (
    ChipCapabilities, PoolAdmissionError, PositionMultiplexingError)
from mimarsinan.mapping.support.period_census import SCHEDULE_RESIDENT_CORES
from mimarsinan.mapping.support.plan_declarations import layer_copies_declaration, stationary_layers
from mimarsinan.mapping.support.stationary_cores import (
    check_stationary_fit, reserve_stationary, stationary_pins)

from unit.certification.program_check import programs as P
from unit.certification.program_check import unit_vehicles as UV
from unit.chip_simulation.value_run.integer_programs import assert_exact, integer_inputs

from . import vehicles as V
from .test_resident_copies import _level, _program

CORE = (32, 32)


def three_segments():
    """Segments 0, 1 and 2 of one level each: banks 0 (8 positions), 1 (8) and 2 (4)."""
    specs = _level(0, 8, 0, segment=0) + _level(1, 8, 0, segment=1) + _level(2, 4, 0, segment=2)
    return specs, [frozenset() for _ in specs]


def _copies(copies, stationary):
    return {"layer_replication": True,
            "layer_copies": {"allocation": "group", "copies": copies, "stationary": stationary}}


class TestTheDeclaration:
    def test_the_rule_reads_the_layers(self):
        value = {"allocation": "group", "copies": {"1": 2}, "stationary": [4, 1]}
        assert layer_copies_declaration(value) == {"allocation": "group", "copies": {1: 2}, "stationary": (1, 4)}
        assert stationary_layers(value) == (1, 4) and stationary_layers({"allocation": "resident"}) == ()

    @pytest.mark.parametrize("value,word", [
        ({"allocation": "resident", "copies": {}, "stationary": [1]}, "allocation 'group'"),
        ({"allocation": "group", "stationary": [1]}, "copies stated"),
        ({"allocation": "group", "copies": {}, "stationary": [1, 1]}, "names a layer twice"),
        ({"allocation": "group", "copies": {}, "stationary": "1"}, "must be a list"),
        ({"allocation": "group", "copies": {}, "stationary": [-1]}, "integers >= 0")])
    def test_a_malformed_declaration_is_refused_by_name(self, value, word):
        with pytest.raises(PositionMultiplexingError, match=word):
            layer_copies_declaration(value)

    def test_the_capability_judges_it(self):
        base = dict(allow_scheduling=True, position_multiplexing=True, pipelined_multiplexing=True)
        with pytest.raises(PositionMultiplexingError, match="copies stated"):
            ChipCapabilities(layer_replication=True, layer_copies={"allocation": "group", "stationary": [1]}, **base)


class TestThePlanner:
    def test_the_other_groups_plan_on_the_cores_left(self):
        """Six cores, layer 2 stationary at 2 copies: segments 0 and 1 run on 4 cores each (2 passes), segment 2 on
        its own 2 (2 passes); the program loads 10 cores on a chip of 6."""
        specs, reads = three_segments()
        plan = _program(specs, reads, 6, **_copies({0: 4, 1: 4, 2: 2}, [2]))
        assert [g.copies for _s, seg in plan.segments for g in seg.wavefront.groups] == [(4,), (4,), (2,)]
        assert plan.total_pass_count == 6

    def test_a_group_above_the_cores_left_is_refused_by_name(self):
        specs, reads = three_segments()
        with pytest.raises(PositionMultiplexingError, match="the stationary layers leave it"):
            _program(specs, reads, 6, **_copies({0: 5, 1: 4, 2: 2}, [2]))

    def test_the_closing_rule_reads_the_cores_left(self):
        """One segment of three levels on 4 cores: one group of the three banks at one copy; with bank 2 stationary
        at 2 copies the first two levels keep 2 cores and still share a group with it."""
        specs = [s for q in range(3) for s in _level(q, 4, q)]
        reads = [frozenset() if i < 4 else frozenset({i - 4}) for i in range(12)]
        groups = lambda copies, layers: [tuple(g.levels) for _s, seg in _program(  # noqa: E731
            specs, reads, 4, **_copies(copies, layers)).segments for g in seg.wavefront.groups]
        assert groups({}, [2]) == [(0, 1, 2)] and groups({2: 2}, [2]) == [(0, 1, 2)]
        assert groups({2: 3}, [2]) == [(0,), (1, 2)]

    def test_stationary_layers_above_the_chip_are_refused_by_name(self):
        specs, reads = three_segments()
        with pytest.raises(PositionMultiplexingError, match="above the declared"):
            _program(specs, reads, 6, **_copies({0: 4, 1: 4, 2: 2}, [0, 1]))

    def test_no_core_left_is_refused_by_name(self):
        specs, reads = three_segments()
        with pytest.raises(PositionMultiplexingError, match="hold every declared core"):
            _program(specs, reads, 6, **_copies({0: 6}, [0]))

    def test_a_layer_the_program_does_not_have_is_refused_by_name(self):
        specs, reads = three_segments()
        with pytest.raises(PositionMultiplexingError, match="does not have"):
            _program(specs, reads, 6, **_copies({}, [9]))

    def test_an_operand_layer_is_refused_by_name(self):
        spec = LayoutSoftCoreSpec(20, 20, latency_tag=0, segment_id=0, bank_id=3, perceptron_index=3,
                                  core_role="operand")
        with pytest.raises(PositionMultiplexingError, match="written anew for every input"):
            reserve_stationary([3], {}, [([spec], None)], [LayoutHardCoreType(32, 32, 4)], allow_coalescing=False,
                               allow_splitting=False)

    def test_a_layer_outside_the_wavefront_that_loads_twice_is_refused_by_name(self):
        """Six owned cores of one layer do not fit 4 cores at once, so they cannot stay; on 8 cores they load once and
        stay, and the free segment runs on the 2 cores left."""
        own = [LayoutSoftCoreSpec(20, 20, latency_tag=0, segment_id=1, name=f"own{i}", perceptron_index=9)
               for i in range(6)]
        specs = _level(0, 8, 0, segment=0) + own
        reads = [frozenset() for _ in specs]
        with pytest.raises(PositionMultiplexingError, match="do not pack on the declared cores"):
            _program(specs, reads, 4, **_copies({}, [9]))
        plan = _program(specs, reads, 8, **_copies({0: 2}, [9]))
        assert [len(chunk) for chunk in plan.pass_lists] == [2, 2, 2, 2, 6]

    def test_a_reload_outside_the_wavefront_over_a_stationary_layer_is_refused_by_name(self):
        """A segment of two owned layers on 6 cores: layer 9 (4 cores) stays, layer 8 (4 cores) needs a second load
        that would be written over it."""
        specs = [LayoutSoftCoreSpec(20, 20, latency_tag=0, segment_id=0, name=f"own{q}{i}", perceptron_index=q)
                 for q in (8, 9) for i in range(4)] + _level(0, 8, 0, segment=1)
        with pytest.raises(PositionMultiplexingError, match="outside every wavefront group and load 2 times"):
            _program(specs, [frozenset() for _ in specs], 6, **_copies({}, [9]))


class TestThePins:
    def test_a_core_of_two_layers_is_pinned_only_where_both_stay(self):
        assert stationary_pins([[1], [1, 2], [3], []], [1, 2], "a pass") == frozenset({0, 1})
        with pytest.raises(PositionMultiplexingError, match="beside another layer"):
            stationary_pins([[1, 3]], [1], "a pass")

    def test_a_loading_pass_over_a_stationary_core_is_refused_by_name(self):
        tiles = [[(CORE,)] * 4, [(CORE,)] * 2, [(CORE,)] * 3]
        pins = [frozenset(), frozenset(), frozenset({0, 1})]
        chip = [LayoutHardCoreType(32, 32, 6)]
        check_stationary_fit(tiles, [False, True, False], pins, chip)
        with pytest.raises(PoolAdmissionError):
            check_stationary_fit(tiles, [False, True, False], pins, [LayoutHardCoreType(32, 32, 5)])


COUNT = 9
KEPT = 2
ENDS = (0, 2)


@pytest.fixture(scope="module")
def block():
    """The lane-fused residual block: one segment of five levels (layers 0, 1, 2, then 3 beside 5, then 4)."""
    return V.lane_program("block")


@pytest.fixture(scope="module")
def built(block):
    """The block on 9 cores in three groups of 1, 2 and 8 cores; layer 2 stationary at 3 copies (one core), the
    others reloaded."""
    build = lambda **kw: V.build(block.ir, V.cores(COUNT), True, wavefront_group_ends=ENDS, **kw)  # noqa: E731
    copies = {"0": 8, "1": 3, str(KEPT): 3, "3": 16}
    keys = _copies(copies, [KEPT])
    return {"stationary": build(**keys), "slots": build(**keys, batch_pipeline_slots=2, carry_input_slots=2),
            "reload": build(layer_replication=True, layer_copies={"allocation": "group", "copies": copies})}


def _census(hybrid):
    return period_census(mapping_program_passes(hybrid), weight_bits=4, capacity={(256, 64): COUNT}).census


def _written(hybrid) -> int:
    return sum(p.written_cells_backing_store for p in _census(hybrid).passes)


def _layers(stage) -> list:
    return [{p["perceptron_index"] for p in ps} for ps in stage.hard_core_mapping.soft_core_placements_per_hard_core]


def _loading(hybrid) -> list:
    return [s for s in V.neural(hybrid) if not s.schedule_weights_resident]


class TestTheLaneProgram:
    @pytest.mark.parametrize("name", ["stationary", "slots"])
    def test_the_outputs_equal_the_identity_and_the_golden_at_atol_0(self, block, built, name):
        x = integer_inputs(block, 8)
        want = V.value(block.identity().hybrid_mapping, x)
        assert_exact(V.value(built[name], x), want)
        codes, steps = run_golden(built[name], x)
        assert_exact(torch.as_tensor(codes * steps), want)

    @pytest.mark.parametrize("name", ["stationary", "slots"])
    def test_the_static_check_establishes_theorem_1(self, block, built, name):
        report = P.run(built[name], block.ir, UV.value_decl(V.cores(COUNT)))
        assert report.established("theorem1"), (report.theorem1, report.failures_by_condition())
        assert "pinned cores" in report.results["H10"].note

    @pytest.mark.parametrize("name", ["stationary", "slots"])
    def test_every_pass_pins_the_stationary_layer_s_cores_and_no_other(self, built, name):
        seen = 0
        for stage in V.neural(built[name]):
            pins = getattr(stage, SCHEDULE_RESIDENT_CORES)
            for core, layers in enumerate(_layers(stage)):
                assert not layers or (core in pins) == (layers == {KEPT})
                seen += layers == {KEPT}
        assert seen > 1

    def test_the_period_writes_drop_by_the_stationary_layer_s_cells(self, built):
        """Three copies of 72 x 8 cells stay on one core, whose written rectangle is 216 x 24: every period writes
        5,184 cells less, in as many passes."""
        assert [len(s.hard_core_mapping.cores) for s in _loading(built["stationary"])] == [1, 2, 8, 1]
        assert _written(built["reload"]) - _written(built["stationary"]) == (3 * 72) * (3 * 8)
        assert len(V.neural(built["reload"])) == len(V.neural(built["stationary"]))

    @pytest.mark.parametrize("name", ["stationary", "slots"])
    def test_the_sealed_record_writes_the_stationary_cores_once(self, built, name):
        """The record states the pins, every period after the first load leaves them unwritten whatever the batch, and
        without the pins the same record would write their 2,592 bytes (216 x 24 cells of 4 bits) every period."""
        platform = {"cores": V.cores(COUNT), "core_semantics": "mvm", "activation_bits": 4, "weight_bits": 4}
        record = executed_record(built[name], platform, weight_bits=4, label="stationary")
        rows = record_program_passes(record)
        census = period_census(rows, weight_bits=4, capacity={(256, 64): COUNT}).census
        assert [p.payload_bytes for p in census.passes] == [p.payload_bytes for p in _census(built[name]).passes]
        pinned = [s for s in record.schedule.segments() if s.programming != "resident" and s.resident_core_indices]
        assert [len(s.resident_core_indices) for s in pinned] == [1]
        every = replace(rows, rows=tuple(replace(row, marks=frozenset()) for row in rows.rows))
        reloaded = period_census(every, weight_bits=4, capacity={(256, 64): COUNT}).census
        assert sum(p.payload_bytes for p in reloaded.passes) - sum(p.payload_bytes for p in census.passes) == 2592

    @pytest.mark.parametrize("name", ["stationary", "slots", "reload"])
    def test_the_first_load_writes_the_loading_passes_alone(self, built, name):
        """From an empty chip every core is written by the pass that loads it: the stationary layer's too, and none by
        the later passes, which run on loaded cores. The build's rows and the sealed record's state one load."""
        platform = {"cores": V.cores(COUNT), "core_semantics": "mvm", "activation_bits": 4, "weight_bits": 4}
        record = executed_record(built[name], platform, weight_bits=4, label=name)
        loading = [s for s in record.schedule.segments() if s.programming != "resident"]
        want = sum(core.params_bytes for s in loading for core in s.cores)
        period = sum(p.payload_bytes for p in _census(built[name]).passes)
        assert want - period == (0 if name == "reload" else 2592)
        for rows in (record_program_passes(record), mapping_program_passes(built[name])):
            census = period_census(rows, weight_bits=4, capacity={(256, 64): COUNT}, every_core=True).census
            assert sum(p.payload_bytes for p in census.passes) == want
            assert sum(not p.resident for p in census.passes) == len(loading) < len(census.passes)
            assert "on the cores an earlier pass loaded" in census.label
        load = record_load_inputs(record).first
        assert sum(p.payload_bytes for p in load.writes.census.census.passes) == want

    def test_a_pass_without_a_pin_statement_is_still_judged_beside_the_pins(self, block, built):
        """Seeded fault: on a chip of 8 cores the group of 8 is written over the stationary core and states no pin of
        its own. The check read only the passes that state pins before."""
        hybrid = copy.deepcopy(built["stationary"])
        for stage in V.neural(hybrid):
            if not getattr(stage, SCHEDULE_RESIDENT_CORES):
                delattr(stage, SCHEDULE_RESIDENT_CORES)
        report = P.run(hybrid, block.ir, UV.value_decl(V.cores(COUNT - 1)))
        assert "H10" in report.failures_by_condition() and not report.established("theorem1")
        assert [v.rule for v in report.results["H10"].violations] == ["pinned_slot_overwritten"]

    def test_other_weights_on_a_stationary_core_in_a_later_pass_are_caught(self, block, built):
        hybrid = copy.deepcopy(built["stationary"])
        later = next(s for s in V.neural(hybrid) if s.schedule_weights_resident and getattr(s, SCHEDULE_RESIDENT_CORES))
        core = later.hard_core_mapping.cores[min(getattr(later, SCHEDULE_RESIDENT_CORES))]
        grid = core.get_core_matrix().copy()
        grid[0, 0] += 1
        core.core_matrix, core.matrix_placements = grid, []
        report = P.run(hybrid, block.ir, UV.value_decl(V.cores(COUNT)))
        assert "H10" in report.failures_by_condition()


@pytest.mark.parametrize("slots", [{}, {"batch_pipeline_slots": 3, "carry_input_slots": 4}], ids=["one", "slots"])
def test_both_planes_state_the_stationary_program(slots):
    from unit.mapping.lanes.lane_planes import builder_plane, candidate_plane
    from unit.mapping.lanes.test_lane_shape_walk import FIXTURES, _assert_same, _fixture
    platform, program = _fixture("residual", ("L", "E"), multiplexing=True, axons=256, neurons=64, count=5,
                                 passes=1 << 16, coalescing=True, hardware_bias=True)
    platform.update(pipelined_multiplexing=True, **_copies({}, [0]), **slots)
    candidate, builder = candidate_plane(program, platform, FIXTURES["residual"][2]), builder_plane(program, platform)
    _assert_same(candidate, builder)
    platform["layer_copies"] = {"allocation": "group", "copies": {}}
    reload_ = builder_plane(program, platform)
    assert sum(map(len, builder["written"])) < sum(map(len, reload_["written"]))
