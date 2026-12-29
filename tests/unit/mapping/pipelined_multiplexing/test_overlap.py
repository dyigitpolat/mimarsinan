"""Weight writes and transfers of carried values beside the computation (``write_bytes_beside_pass``,
``transfer_bytes_beside_pass``, ``mapping/support/overlap``).

A plan writes the next load's weights, and the present load's that are not needed yet, into cores that compute nothing in
a barrier interval, and it moves the values that cross loads in the interval before their first read and after they are
made. One rule plans the schedule on the candidate plane and on the built program, so both state the same writes and the
same bytes per interval; an interval costs the longer of its passes and of its writes and transfers. A batch run on one
set of cores, one buffer and one store gives the value executor's outputs and uses what the estimate states. Undeclared,
every program, record and price is the one without the keys."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import mimarsinan.certification.randomized.cost_draws as cd
from mimarsinan.chip_simulation.value_run.batch_chip import BatchRunError, Cells
from mimarsinan.chip_simulation.value_run.batch_execution import run_batch
from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.config_schema.registry.decision_classes import COST_ONLY
from mimarsinan.config_schema.registry.types import FieldType
from mimarsinan.deployment_record.build.pass_carry import candidate_carry_census
from mimarsinan.deployment_record.build.program_census import mapping_program_passes
from mimarsinan.deployment_record.build.program_census.overlap_schedule import overlap_schedule, state_overlap
from mimarsinan.deployment_record.cost.absolute.walls.overlap_walls import price_overlap
from mimarsinan.deployment_record.cost.absolute.writes import WriteInputs, price_write_inputs
from mimarsinan.deployment_record.design_point.pricing import executed_record
from mimarsinan.deployment_record.quantities.value_domain import onchip_carry
from mimarsinan.deployment_record.quantities.write_law import plane_writes, record_write_census
from mimarsinan.deployment_record.schema import ScheduleRecord
from mimarsinan.deployment_record.schema.provenance import Band
from mimarsinan.mapping.platform.mapping_structure import ChipCapabilities
from mimarsinan.mapping.support.group_carry import interval_transfers, spans_beside
from mimarsinan.mapping.support.overlap import (
    SCHEDULE_OVERLAP, Interval, Load, OverlapBudget, OverlapError, OverlapSchedule, Tile, Write, moved_alone,
    moved_beside, overlap_budget, plan_overlap, stated_overlap)
from mimarsinan.mapping.support.schedule.pass_carry import PEAK_BESIDE
from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline

from unit.chip_simulation.value_run.integer_programs import assert_exact, integer_inputs
from unit.deployment_record.test_store_devices import _physics as store_physics
from unit.mapping.lanes.lane_planes import STEPS, TRANSFER

from . import vehicles as V
from .test_planes import _ladder_noc, _pipelined
from .test_shared_barriers import COPIES, PIPE, _record, _slots

WRITE, MOVE = "write_bytes_beside_pass", "transfer_bytes_beside_pass"
NEEDS = {"group_serves_batch": True, "products_per_barrier": 3}
PLATFORM = {**PIPE, **NEEDS, "cores": V.cores(3), "weight_bits": 4, "activation_bits": 4, "inference_batch_K": 6}


def _budget(write=64, move=None, runs=2, cores=3, **kwargs):
    return OverlapBudget(write, move, runs, cores, 32, 4, 4, **kwargs)


class TestTheKeys:
    @pytest.mark.parametrize("key", [WRITE, MOVE])
    def test_each_is_a_cost_only_platform_key_without_a_default(self, key):
        from mimarsinan.config_schema.defaults import CONFIG_KEYS_SET, DEFAULT_PLATFORM_CONSTRAINTS

        entry = REGISTRY[key]
        assert str(entry.decision_class) == COST_ONLY and entry.type is FieldType.INT and entry.bounds == (1, None)
        assert (entry.section, entry.group, entry.passthrough) == ("platform_constraints", "mapping_strategy", True)
        assert entry.relevant.evaluate(PLATFORM) and not entry.relevant.evaluate(PIPE)
        assert key not in DEFAULT_PLATFORM_CONSTRAINTS and key in CONFIG_KEYS_SET
        assert key in cd.DEFERRED and cd.DEFERRED_REASONS[key]

    @pytest.mark.parametrize("key", [WRITE, MOVE])
    @pytest.mark.parametrize("change, why", [
        ({}, None), ({"group_serves_batch": None}, "needs group_serves_batch"),
        ({"products_per_barrier": None}, "needs products_per_barrier"),
        ({"products_per_barrier": 1}, "needs products_per_barrier"),
        ({**COPIES, "layer_copies": {"allocation": "group", "copies": {0: 1}, "stationary": [0]}}, "kept core")])
    def test_the_capability_needs_a_load_per_batch_and_shared_barriers(self, key, change, why):
        declared = {**PIPE, **NEEDS, **change, key: 64}
        if why is None:
            caps = ChipCapabilities(**declared)
            assert getattr(caps, key) == 64 and key not in caps.layout_kwargs()
            return
        with pytest.raises(OverlapError, match=why):
            ChipCapabilities(**declared)

    @pytest.mark.parametrize("value", [0, -1, True, 2.5, "64"])
    def test_a_value_that_is_no_count_of_bytes_is_refused(self, value):
        with pytest.raises(OverlapError, match="must be an integer >= 1"):
            ChipCapabilities(**PIPE, **NEEDS, **{WRITE: value})

    @pytest.mark.parametrize("change, why", [
        ({"inference_batch_K": None}, "no inference_batch_K"), ({"activation_bits": None}, "no activation_bits"),
        ({"weight_bits": None}, "no weight_bits"), ({"write_overlap": {"mode": "overlapped"}}, "declare one of them"),
        ({"cores": V.cores(3) + V.cores(2, axons=64)}, "one type")])
    def test_the_schedule_needs_a_batch_and_the_sizes_of_what_it_moves(self, change, why):
        with pytest.raises(OverlapError, match=why):
            overlap_budget({**PLATFORM, WRITE: 64, MOVE: 64, **change})

    def test_the_budget_reads_the_platform(self):
        assert overlap_budget(PLATFORM) is None
        budget = overlap_budget({**PLATFORM, WRITE: 64, **_slots(3), "carry_buffer_bytes": 100})
        assert budget == OverlapBudget(64, None, 2, 3, 32, 4, 4, 100)


class TestTheSchedule:
    """Three cores, two runs. Load 0 holds two tiles of 64 bytes, one from the first interval on, one in the second
    interval alone; load 1 holds one tile of 96 bytes and one of 32."""

    LOADS = (Load((Interval(1),) * 3, (Tile(64, 0, 2), Tile(64, 1, 1))),
             Load((Interval(1),) * 2, (Tile(96, 0, 1), Tile(32, 1, 1))))

    def test_the_hand_made_schedule(self):
        """Tile 1 of load 0 is written beside the first pass. The free core takes load 1's first tile in the next two
        intervals, and the core of tile 1 takes its second one after its last product of the last run."""
        cells, writes = plan_overlap(self.LOADS, _budget())
        assert cells == ((0, 1), (2, 1))
        assert writes == (Write(0, 0, 64, 0, 0, 0, False), Write(0, 1, 64, 0, 0, 0, True), Write(1, 0, 64, 0, 0, 1, True),
                          Write(1, 0, 32, 0, 0, 2, True), Write(1, 1, 32, 0, 1, 2, True))

    def test_what_does_not_fit_is_written_alone_before_the_tile_computes(self):
        _cells, writes = plan_overlap(self.LOADS, _budget(write=8, runs=1))
        assert [w for w in writes if not w.beside] == [
            Write(0, 0, 64, 0, 0, 0, False), Write(0, 1, 64, 0, 0, 1, False), Write(1, 0, 96, 1, 0, 0, False),
            Write(1, 1, 32, 1, 0, 1, False)]          # a pass has room for 8 bytes, and a core row holds 32

    def test_the_transfers_of_an_interval_take_their_share_of_its_time(self):
        """32 moved bytes at 64 beside a pass leave half of the pass: 32 bytes of weights."""
        budget = _budget(move=64)
        assert [budget.room(1, moved) for moved in (0, 32, 64, 100)] == [64, 32, 0, 0]
        loads = (Load((Interval(1), Interval(1, 32), Interval(1)), self.LOADS[0].tiles), self.LOADS[1])
        first = [w for w in plan_overlap(loads, budget)[1] if (w.at_load, w.run, w.interval) == (0, 0, 0) and w.beside]
        assert first == [Write(0, 1, 32, 0, 0, 0, True)]

    def test_nothing_is_planned_where_no_load_is_written_again(self):
        kept = tuple(Load(load.intervals, tuple(t._replace(size=0) for t in load.tiles)) for load in self.LOADS)
        assert plan_overlap(kept, _budget()) == ((), ()) == plan_overlap(self.LOADS, _budget(write=None, move=8))

    def test_a_load_above_the_chip_is_refused(self):
        with pytest.raises(OverlapError, match="2 tiles and the chip 1 cores"):
            plan_overlap(self.LOADS, _budget(cores=1))

    def test_the_values_of_neighbouring_runs_move_beside_the_first_and_the_last_interval(self):
        load = (Interval(1, 5, 1), Interval(1, 7, 2), Interval(1, 0, 3))
        assert [[moved_beside(load, 2, run, e) for e in range(3)] for run in range(2)] == [[7, 1, 7], [10, 1, 2]]
        total = 2 * sum(i.into + i.out for i in load)
        assert moved_alone(load) == 8 and total == 8 + sum(moved_beside(load, 2, r, e) for r in range(2) for e in range(3))


class TestTheBuffer:
    """A value of width 10 made at pass 1 of group 0 and read at passes 3 and 5 of group 3 and at pass 6 of group 6."""

    READS = ((7, 10, 1, False, ((3, 3, 5), (6, 6, 6))),)
    GROUPS, INTERVALS = (0, 0, 0, 3, 3, 3, 6), (0, 1, 2, 3, 4, 5, 6)

    def test_a_value_takes_room_one_interval_longer_at_each_end(self):
        assert spans_beside(self.READS, self.GROUPS, self.INTERVALS) == [
            (10, 1, 2), (10, 3, 5), (10, 6, 6)]       # the first interval of its group reads it: it enters in the last

    def test_the_ends_of_a_run_meet_the_neighbouring_runs(self):
        made_last = ((7, 10, 2, False, ((3, 3, 4),)),)
        assert spans_beside(made_last, self.GROUPS, self.INTERVALS) == [(10, 2, 2), (10, 0, 0), (10, 3, 4), (10, 5, 5)]

    def test_the_transfers_of_each_interval(self):
        assert interval_transfers(self.READS, self.GROUPS, self.INTERVALS) == (
            (0, 0), (0, 10), (0, 0), (10, 0), (0, 0), (0, 0), (10, 0))
        assert interval_transfers(self.READS, self.GROUPS, None) is None
        outside = ((7, 10, 1, False, ((None, 6, 6),)),)          # a pass outside every group reads it
        assert interval_transfers(outside, (0, 0, 0, 3, 3, 3, None), self.INTERVALS) is None


class TestThePrice:
    """Passes of 64 time units, one unit per written byte and two per moved byte; the batch holds two inferences."""

    CENSUS = SimpleNamespace(passes=[SimpleNamespace(payload_bytes=n) for n in (128, 0, 0, 128, 0)])

    def _price(self, budget, loads=TestTheSchedule.LOADS, size=1.0):
        cells, writes = plan_overlap(loads, budget)
        schedule = OverlapSchedule(budget, tuple(load.intervals for load in loads), cells, writes)
        band = lambda v: Band(v, v, v, "t")
        chip = SimpleNamespace(backing_store=SimpleNamespace(store="chip", beside_link=False), has=lambda key: True,
                               band=lambda key: band(2.0))
        return price_overlap(schedule, self.CENSUS, [band(size * p.payload_bytes) for p in self.CENSUS.passes],
                             [band(64.0)] * 5, chip, 2)

    def test_writes_that_fit_beside_the_passes_cost_nothing(self):
        price = self._price(_budget())
        assert price.writes.nominal == 64 / 2 and price.transfers is None    # the first tile of the batch alone

    def test_a_slower_port_than_the_budget_assumes_makes_its_intervals_longer(self):
        """At two units per byte an interval of 64 bytes takes 128, 64 beyond its pass: two such intervals."""
        assert self._price(_budget(), size=2.0).writes.nominal == (128 + 2 * 64) / 2

    def test_a_transfer_beyond_its_interval_is_the_transfers_own_time(self):
        loads = (Load((Interval(1), Interval(1, 50), Interval(1)), TestTheSchedule.LOADS[0].tiles),
                 TestTheSchedule.LOADS[1])
        price = self._price(_budget(move=50), loads)
        assert price.transfers.nominal == 2 * (100 - 64) / 2     # 50 bytes at two units, once in each run


KEYS = {WRITE: 64, MOVE: 9}


def _planes(d, b, **keys):
    platform, program = _pipelined("residual", "groups", "copies")
    platform.update({"products_per_barrier": d, "unshared_layers_share_passes": True, "group_serves_batch": True,
                     "inference_batch_K": 12, "activation_bits": 4, **keys}, **_slots(b))
    scheduled, specs = _ladder_noc(program, platform, 10)
    return platform, scheduled, specs, build_hybrid_mapping_for_pipeline(program.ir, platform)


class TestBothPlanes:
    @pytest.mark.parametrize("b", [None, 3])
    @pytest.mark.parametrize("d, keys", [(2, KEYS), (5, KEYS), (5, {WRITE: 4096, MOVE: 4096}), (5, {WRITE: 40}),
                                         (5, {MOVE: 7})])
    def test_they_plan_one_schedule(self, d, b, keys):
        platform, scheduled, specs, mapping = _planes(d, b, **keys)
        planned, stated = overlap_schedule(scheduled.facts.passes, platform), stated_overlap(mapping)
        assert (planned.loads, planned.cells, planned.writes) == (stated.loads, stated.cells, stated.writes)
        assert any(w.beside for w in stated.writes) == (WRITE in keys)
        assert scheduled.facts.passes.transfers == mapping_program_passes(mapping).transfers
        record = _record(mapping)
        assert ScheduleRecord.from_dict(json.loads(json.dumps(record.to_dict()))) == record
        assert (record.overlap.loads, record.overlap.writes) == (planned.loads, planned.writes)
        census = candidate_carry_census(specs, scheduled.noc, timesteps=STEPS, pass_transfer=TRANSFER)
        peaks = [g.onchip_peak_beside_elements for g in record.wavefronts]
        assert peaks == [None] * len(peaks) if MOVE not in keys else max(peaks) == census[PEAK_BESIDE]
        assert census[PEAK_BESIDE] >= census["onchip_peak_live_elements"]

    def test_the_buffer_refuses_by_the_peak_beside_the_computation(self):
        platform, scheduled, specs, _mapping = _planes(5, 3, **KEYS)
        census = candidate_carry_census(specs, scheduled.noc, timesteps=STEPS, pass_transfer=TRANSFER)
        need = (census[PEAK_BESIDE] + 1) // 2
        chip = {**platform, "core_semantics": "mvm"}
        assert onchip_carry(census, {**chip, "carry_buffer_bytes": need})[1] is None
        assert "does not fit" in onchip_carry(census, {**chip, "carry_buffer_bytes": need - 1})[1]
        alone = {k: v for k, v in chip.items() if k != MOVE}
        assert onchip_carry(census, {**alone, "carry_buffer_bytes": need - 1})[1] is None

    @pytest.mark.parametrize("keys", [KEYS, {WRITE: 512, MOVE: 512}, {WRITE: 512}, {MOVE: 512}])
    def test_the_built_program_s_record_is_priced_as_the_plan(self, keys):
        """The exposed times of the plan and of the sealed program are one (the plan counts no connectivity entries, so
        both are read without them), and below those of the same program that writes and moves its values alone."""
        platform, scheduled, _specs, mapping = _planes(5, 3, **keys, core_semantics="mvm")
        chip = store_physics(count=1)
        planned = plane_writes(scheduled.facts.passes, platform, weight_bits=4, timesteps=1, label="candidate")
        sealed = record_write_census(executed_record(mapping, platform, weight_bits=4, label="built"))
        passes = tuple(replace(p, connectivity_entries=None) for p in sealed.census.census.passes)
        sealed = replace(sealed, census=replace(sealed.census, census=replace(sealed.census.census, passes=passes)))
        plan, built = (price_write_inputs(WriteInputs.of(writes), chip) for writes in (planned, sealed))
        assert not plan.refusals and (plan.exposed, plan.transfers) == (built.exposed, built.transfers)
        alone = price_write_inputs(replace(WriteInputs.of(planned), overlap=None), chip)
        assert plan.exposed.nominal < alone.exposed.nominal if WRITE in keys else plan.exposed == alone.exposed
        assert (plan.transfers is not None) == (MOVE in keys) and plan.energy == alone.energy
        if MOVE in keys:
            moved = 4 * sum(i.into + i.out for load in planned.overlap.loads for i in load)
            assert plan.transfers.nominal < moved * chip.band("t_store_per_byte").nominal / 12

    def test_a_program_that_assumes_another_budget_is_refused(self):
        platform, _scheduled, _specs, mapping = _planes(5, 3, **KEYS)
        with pytest.raises(OverlapError, match="states an overlap schedule for"):
            overlap_schedule(mapping_program_passes(mapping), {**platform, WRITE: 65})

    def test_undeclared_no_program_or_record_states_a_schedule(self):
        _platform, _scheduled, _specs, mapping = _planes(5, 3)
        assert not hasattr(mapping, SCHEDULE_OVERLAP)
        record = _record(mapping).to_dict()
        assert "overlap" not in record and all("onchip_peak_beside_elements" not in g for g in record["wavefronts"])


@pytest.fixture(scope="module")
def block():
    return V.lane_program("block")


def _built(block, count, b, batch=6, **keys):
    declared = {**COPIES, **NEEDS, "unshared_layers_share_passes": True, **_slots(b)}
    program = V.build(block.ir, V.cores(count), True, **declared)
    return state_overlap(program, {**PLATFORM, **declared, "cores": V.cores(count), "inference_batch_K": batch, **keys})


class TestTheBatch:
    @pytest.mark.parametrize("b", [None, 3])
    @pytest.mark.parametrize("count", [3, 5, 8])
    @pytest.mark.parametrize("keys", [{}, KEYS, {WRITE: 512}, {MOVE: 50}, {WRITE: 512, MOVE: 200}],
                             ids=["alone", "little", "writes", "transfers", "both"])
    def test_a_batch_on_one_chip_gives_the_outputs_of_the_value_executor(self, block, count, b, keys):
        program = _built(block, count, b, **keys)
        x = integer_inputs(block, 6)
        got, run = run_batch(program, x)
        assert_exact(got, V.value(block.identity().hybrid_mapping, x))
        stated = stated_overlap(program)
        assert run.intervals_over_budget == 0 and run.runs == (6 if b is None else 2)
        if stated is None:
            return
        passes = mapping_program_passes(program)
        assert (run.values_in, run.values_out) == tuple(run.runs * sum(n) for n in zip(*passes.transfers))
        assert run.bytes_beside == sum(w.size for w in stated.writes if w.beside)
        assert run.bytes_beside + run.bytes_alone == (0 if not stated.writes else sum(
            row.core_bytes(i, 4) for row in passes.rows if not row.resident for i in range(len(row.core_cells))))
        if MOVE in keys:
            record = _record(program)
            assert run.peak_values == max(g.onchip_peak_beside_elements for g in record.wavefronts)

    def test_a_batch_of_another_size_than_the_schedule_s_is_refused(self, block):
        with pytest.raises(BatchRunError, match="no batch of this program"):
            run_batch(_built(block, 3, 3, **KEYS), integer_inputs(block, 3))

    def test_a_program_that_fits_at_once_moves_and_writes_nothing(self, block):
        program = _built(block, 200, 3, **KEYS)
        stated = stated_overlap(program)
        assert stated is None or (stated.writes, stated.transfers) == ((), ())
        x = integer_inputs(block, 6)
        if stated is not None:
            assert_exact(run_batch(program, x)[0], V.value(block.identity().hybrid_mapping, x))
        assert torch.equal(V.value(program, x), V.value(block.identity().hybrid_mapping, x))


def test_the_cells_of_a_core():
    """A product finds a whole tile, never a part of one, and a cell that is being written holds no weight."""
    cells, old, new = Cells(), np.ones((4, 2)), np.full((4, 2), 2.0)
    cells.write(0, (0, 0), old, 4, 4)
    cells.settle()
    cells.compute(0, (0, 0), old, "a pass")
    cells.write(0, (1, 0), new, 2, 4)
    for weights, tile in ((old, (0, 0)), (new, (1, 0))):
        with pytest.raises(BatchRunError, match="a pass computes on core 0"):
            cells.compute(0, tile, weights, "a pass")
    with pytest.raises(BatchRunError, match="in one interval"):  # the order of an interval's work is open
        cells.write(0, (2, 0), old, 4, 4)
    cells.settle()
    cells.write(0, (1, 0), new, 2, 4)
    with pytest.raises(BatchRunError):                       # the write lasts until its interval ends
        cells.compute(0, (1, 0), new, "a pass")
    cells.settle()
    cells.compute(0, (1, 0), new, "a pass")
    cells.compute(3, (1, 1), np.empty((0, 2)), "a pass")     # a pool lane's core holds operand rows and no weight
    cells.write(1, (0, 1), old, 2, 4)
    cells.settle()
    cells.write(1, (1, 1), new[:1], 1, 1)                    # another tile between the two parts of the first
    cells.settle()
    cells.write(1, (0, 1), old, 2, 4)
    cells.settle()
    with pytest.raises(BatchRunError, match="do not hold tile 1 of load 0"):
        cells.compute(1, (0, 1), old, "a pass")


def test_the_wear_of_a_core_is_read_off_the_cores_that_the_schedule_names():
    platform, scheduled, _specs, _mapping = _planes(5, 3, **KEYS)
    writes = plane_writes(scheduled.facts.passes, platform, weight_bits=4, timesteps=STEPS, label="candidate")
    counts = writes.overlap.core_writes()
    assert sum(counts) == sum(map(len, writes.overlap.cells)) and writes.census.slot_writes[0].writes == counts
    assert writes.census.most_written_core == max(counts)
