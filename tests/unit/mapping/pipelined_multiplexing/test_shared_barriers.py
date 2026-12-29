"""Shared barriers (``products_per_barrier`` D, ``mapping/support/barrier_intervals.py``): up to D products per core run
between two barriers. A plan states per pass the number of its barrier interval; no pass of an interval reads a value
that a pass of it produces, none but its first writes weights, and no core computes more than D products in it. Both
planes state one barrier count (one between any two intervals of a segment) and one live carry, which holds a value from
the interval that produces it until the interval that reads it last ends. Undeclared, or 1, every plan, program and price
is the planner's without the key. The outputs are the identity program's at atol 0 on the value executor, the int64
golden and the LIF and TTFS executors.

Hand counts on the copies' chain (20 x 20 instances, one per 32 x 32 core): level 0 holds 8 instances, level 1 holds 4,
instance q of level 1 reads the instances 2q and 2q + 1 of level 0."""

from __future__ import annotations

import inspect
import random

import pytest
import torch

import mimarsinan.certification.randomized.cost_draws as cd
from mimarsinan.chip_simulation.value_run.int64_golden import run_golden
from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.config_schema.registry.decision_classes import COST_ONLY
from mimarsinan.config_schema.registry.types import FieldType
from mimarsinan.deployment_record.build.from_mapping import schedule_record_from_mapping
from mimarsinan.deployment_record.build.pass_carry import candidate_carry_census
from mimarsinan.deployment_record.build.program_census import mapping_program_passes
from mimarsinan.deployment_record.schema import ScheduleRecord
from mimarsinan.deployment_record.quantities.batch_rounds import SPAN_SYNCS, evaluated_tiles, input_span
from mimarsinan.mapping.layout.layout_plan import LayoutPlan, build_layout_plan
from mimarsinan.mapping.layout.layout_types import LayoutSoftCoreSpec
from mimarsinan.mapping.noc import collect_noc_fragments
from mimarsinan.mapping.platform.mapping_structure import ChipCapabilities, PositionMultiplexingError
from mimarsinan.mapping.support.barrier_intervals import (
    SCHEDULE_BARRIER_INTERVAL, barrier_interval, interval_barriers, pass_intervals, position_intervals,
    program_intervals, stage_pass_census)
from mimarsinan.mapping.support.schedule.pass_carry import carry_census_from_spans
from mimarsinan.mapping.support.schedule.pass_planner import plan_program_passes, plan_segment_passes
from mimarsinan.mapping.verification.layout_verification_scheduling import compute_mapping_stats
from mimarsinan.mapping.verification.verifier import verify_hardware_config

from unit.chip_simulation.value_run.integer_programs import assert_exact, integer_inputs
from unit.mapping.lanes.lane_planes import STEPS, TRANSFER
from unit.mapping.position_multiplexing import vehicles as W02
from unit.mapping.position_multiplexing.test_programs import _ttfs_flow

from . import vehicles as V
from .test_batch_pipeline_programs import _check_flow
from .test_layer_copies_planner import _cores, _level, _names, _plan, chain
from .test_layer_copies_programs import LIF_COPY_CORES
from .test_planes import _ladder_noc, _pipelined

KEY = "products_per_barrier"
PIPE = {"allow_scheduling": True, "position_multiplexing": True, "pipelined_multiplexing": True}
COPIES = {"layer_replication": True}


def _slots(b):
    return {} if b is None else {"batch_pipeline_slots": b, "carry_input_slots": b}


class TestTheKey:
    def test_it_is_a_cost_only_platform_key_of_the_mapping_strategy(self):
        entry = REGISTRY[KEY]
        assert str(entry.decision_class) == COST_ONLY
        assert (entry.section, entry.group, entry.passthrough) == ("platform_constraints", "mapping_strategy", True)
        assert entry.type is FieldType.INT and entry.bounds == (1, None)
        assert entry.relevant.evaluate(PIPE) and not entry.relevant.evaluate({**PIPE, "pipelined_multiplexing": False})

    def test_it_has_no_default_and_is_deferred_by_name_in_the_cost_draws(self):
        from mimarsinan.config_schema.defaults import CONFIG_KEYS_SET, DEFAULT_PLATFORM_CONSTRAINTS

        assert KEY not in DEFAULT_PLATFORM_CONSTRAINTS and KEY in CONFIG_KEYS_SET
        assert KEY in cd.DEFERRED and cd.DEFERRED_REASONS[KEY]

    def test_the_capability_reads_and_forwards_it(self):
        caps = ChipCapabilities.from_platform_constraints({**PIPE, KEY: 4})
        assert caps.products_per_barrier == 4 and caps.layout_kwargs()[KEY] == 4
        assert KEY not in ChipCapabilities.from_platform_constraints(PIPE).layout_kwargs()

    @pytest.mark.parametrize("value", [0, -1, True, 2.0, "2"])
    def test_a_malformed_value_is_refused_by_name(self, value):
        with pytest.raises(PositionMultiplexingError, match="products_per_barrier must be an integer >= 1"):
            ChipCapabilities(**PIPE, products_per_barrier=value)

    def test_it_needs_the_wavefront_groups(self):
        with pytest.raises(PositionMultiplexingError, match="products_per_barrier.*needs pipelined_multiplexing"):
            ChipCapabilities(allow_scheduling=True, position_multiplexing=True, products_per_barrier=2)
        specs, reads = chain()
        with pytest.raises(PositionMultiplexingError, match="needs pipelined_multiplexing"):
            plan_segment_passes(specs, 6, core_types=_cores(6), position_multiplexing=True, producers=reads,
                                products_per_barrier=2)

    @pytest.mark.parametrize("entry", [plan_segment_passes, plan_program_passes, collect_noc_fragments,
                                       compute_mapping_stats, verify_hardware_config, build_layout_plan])
    def test_every_entry_of_the_one_planner_takes_it(self, entry):
        assert inspect.signature(entry).parameters[KEY].default is None

    def test_the_preview_without_a_wire_census_refuses_it(self):
        specs, _reads = chain()
        with pytest.raises(PositionMultiplexingError):
            verify_hardware_config(specs, [{"max_axons": 32, "max_neurons": 32, "count": 6}], allow_scheduling=True,
                                   position_multiplexing=True, products_per_barrier=2)


class TestThePlanner:
    def test_the_hand_counted_chain_at_two_products_per_barrier(self):
        """Six cores hold four copies of level 0 and two of level 1. Interval 0 runs the eight instances of level 0 in
        two passes, interval 1 the four of level 1 in two: four passes and one barrier, where the wavefront without
        shared barriers takes three passes and two barriers."""
        specs, reads = chain()
        plan = _plan(specs, reads, 6, layer_replication=True, products_per_barrier=2)
        assert _names(plan) == [["b0p0", "b0p1", "b0p2", "b0p3"], ["b0p4", "b0p5", "b0p6", "b0p7"],
                                ["b1p0", "b1p1"], ["b1p2", "b1p3"]]
        assert plan.intervals == (0, 0, 1, 1) and plan.barrier_count == 1
        assert plan.run_heads == (True, False, False, False)
        assert _plan(specs, reads, 6, layer_replication=True).barrier_count == 2

    def test_levels_still_share_intervals(self):
        """One copy per bank on two cores, D = 4: interval 0 holds b0p0..3, interval 1 b0p4..7 beside b1p0 and b1p1,
        interval 2 b1p2 and b1p3: ten passes, two barriers."""
        specs, reads = chain()
        plan = _plan(specs, reads, 2, products_per_barrier=4)
        assert plan.intervals == (0,) * 4 + (1,) * 4 + (2,) * 2
        assert _names(plan)[4] == ["b0p4", "b1p0"] and _names(plan)[8:] == [["b1p2"], ["b1p3"]]

    @pytest.mark.parametrize("value", [None, 1])
    @pytest.mark.parametrize("b", [None, 3])
    def test_undeclared_or_one_is_the_planner_without_the_key(self, value, b):
        specs, reads = chain(levels=3)
        base = _plan(specs, reads, 6, layer_replication=True, **_slots(b))
        plan = _plan(specs, reads, 6, layer_replication=True, products_per_barrier=value, **_slots(b))
        assert plan == base and plan.intervals is None and plan.barrier_count == plan.pass_count - 1

    def test_the_turns_of_a_pass_outside_the_wavefront_share_barriers(self):
        """An owned level after the wavefront serves its three inputs in three passes under one load: at D = 2 the
        first two share an interval, the third has its own."""
        specs = _level(0, 2, 0) + [LayoutSoftCoreSpec(20, 20, latency_tag=1, segment_id=0, name="own")]
        reads = [frozenset(), frozenset(), frozenset({0, 1})]
        plan = _plan(specs, reads, 4, products_per_barrier=2, **_slots(3))
        assert _names(plan)[-3:] == [["own"]] * 3
        first = plan.intervals[-3]
        assert plan.intervals[-3:] == (first, first, first + 1)

    def test_a_segment_outside_every_wavefront_shares_barriers_between_independent_passes(self):
        """Six owned cores of one level on two cores run in three loads, so each pass writes and has its interval;
        three inputs in turn under one load share theirs."""
        own = [LayoutSoftCoreSpec(20, 20, latency_tag=0, segment_id=0, name=f"own{i}") for i in range(6)]
        loads = _plan(own, [frozenset()] * 6, 2, products_per_barrier=4)
        assert loads.intervals == (0, 1, 2)
        assert _plan(own[:2], [frozenset()] * 2, 2, products_per_barrier=4, **_slots(3)).intervals == (0, 0, 0)

    def test_the_program_numbers_its_intervals_over_the_segments(self):
        specs, reads = chain()
        specs = specs + _level(3, 4, 0, segment=1)
        reads = reads + [frozenset()] * 4
        plan = plan_program_passes(specs, _cores(6), max_schedule_passes=64, position_multiplexing=True,
                                   pipelined_multiplexing=True, producers=reads, products_per_barrier=2,
                                   layer_replication=True)
        assert [seg.intervals for _s, seg in plan.segments] == [(0, 0, 1, 1), (0,)]
        assert plan.pass_intervals == (0, 0, 1, 1, 2) and plan.sync_count == 1

    def test_a_coalescing_group_runs_in_one_pass(self):
        """Fragments of one wide fan-in (two banks, one group per position) stay together at every D."""
        specs = [LayoutSoftCoreSpec(20, 20, latency_tag=0, segment_id=0, bank_id=q % 2, coalescing_group_id=q // 2,
                                    name=f"g{q // 2}f{q % 2}") for q in range(10)]
        for d in (2, 3, 7):
            plan = _plan(specs, [frozenset()] * 10, 2, products_per_barrier=d)
            assert all({n[:2] for n in names} == {names[0][:2]} and len(names) == 2 for names in _names(plan))
            assert plan.intervals == tuple(q // d for q in range(5))


def _random_program(rng):
    """A random layered program: per level a bank of instances, each reading instances of earlier levels."""
    specs, reads = [], []
    for level in range(rng.randint(2, 5)):
        before = len(specs)
        for i in range(rng.randint(1, 9)):
            specs.append(LayoutSoftCoreSpec(20, 20, latency_tag=level, segment_id=0, bank_id=level, name=f"l{level}i{i}"))
            reads.append(frozenset(rng.sample(range(before), min(before, rng.randint(1, 4)))) if before else frozenset())
    return specs, reads


@pytest.mark.parametrize("seed", range(60))
def test_every_random_plan_keeps_its_intervals_independent(seed):
    rng = random.Random(seed)
    specs, reads = _random_program(rng)
    d, b = rng.randint(2, 9), rng.choice([None, 2, 5])
    levels = len({s.latency_tag for s in specs})
    plan = _plan(specs, reads, rng.randint(levels, 3 * levels), passes=1 << 12, products_per_barrier=d,
                 layer_replication=rng.random() < 0.7, **_slots(b))
    wave = plan.wavefront
    index = {id(s): i for i, s in enumerate(specs)}
    at, products = {}, {}
    for q, chunk in enumerate(plan.pass_lists):
        slots = wave.entry_slots[q] if wave.entry_slots is not None else (0,) * len(chunk)
        copies = wave.entry_copies[q] if wave.entry_copies is not None else tuple(
            0 if wave.copy_of is None else wave.copy_of[index[id(s)]] for s in chunk)
        for spec, slot, copy in zip(chunk, slots, copies):
            at[(slot, index[id(spec)])] = q
            products.setdefault((spec.bank_id, copy, q), 0)
            products[(spec.bank_id, copy, q)] += 1
    assert set(products.values()) == {1}                                         # one product per core and pass
    assert len(at) == len(specs) * (b or 1)
    for (slot, i), q in at.items():
        assert all(plan.intervals[at[(slot, p)]] < plan.intervals[q] for p in reads[i])   # every read crosses a barrier
    sizes = [plan.intervals.count(e) for e in range(plan.intervals[-1] + 1)]
    assert list(plan.intervals) == sorted(plan.intervals) and all(1 <= n <= d for n in sizes)
    assert all(not head or q == 0 or plan.intervals[q] != plan.intervals[q - 1] for q, head in enumerate(plan.run_heads))
    assert plan.barrier_count <= _plan(specs, reads, len(specs), passes=1 << 12, **_slots(b)).barrier_count


class TestTheIntervalRules:
    def test_a_pass_joins_unless_it_writes_reads_or_is_one_too_many(self):
        reads = [frozenset(), frozenset(), frozenset({1}), frozenset(), frozenset()]
        entries = [[(0, 0)], [(0, 1)], [(0, 2)], [(0, 3)], [(0, 4)]]
        assert pass_intervals(entries, [True, False, False, False, False], reads, 2) == [0, 0, 1, 1, 2]
        assert pass_intervals(entries, [True, False, False, True, False], reads, 9, first=5) == [5, 5, 6, 7, 7]

    def test_another_input_s_value_is_no_read(self):
        assert pass_intervals([[(0, 0)], [(1, 1)]], [True, False], [frozenset(), frozenset({0})], 4) == [0, 0]

    def test_the_barriers_are_counted_between_intervals(self):
        assert interval_barriers([(0, 0, 0), (0, 1, 0), (0, 2, 1), (1, 0, 0)]) == 1
        assert interval_barriers([(0, q, None) for q in range(4)]) == 3
        assert program_intervals([(2, None), (3, (0, 0, 1))]) == (0, 1, 2, 2, 3)
        assert program_intervals([(2, None), (3, None)]) is None


class TestTheLiveCarry:
    """Two values of one group: 100 elements made in pass 0 and read in pass 2, 60 made in pass 1 and read in pass 3."""

    SPANS = ((1, 100, 0, 2), (2, 60, 1, 3))

    def _peak(self, intervals):
        census = carry_census_from_spans(self.SPANS, boundary_count=4, timesteps=1, transfer="collapse",
                                         groups=(0,) * 4, own_reads=self.SPANS, intervals=intervals)
        return census["onchip_peak_live_elements"], census["peak_live_bytes"]

    def test_with_a_barrier_after_every_pass_a_value_is_live_over_the_boundaries_between_its_passes(self):
        assert self._peak(None) == (160, 160)

    def test_a_value_stays_until_the_interval_that_reads_it_ends(self):
        """One pass per interval: the 100 stay through pass 2, where the 60 are held too; the 60 stay through pass 3."""
        assert self._peak((0, 1, 2, 3)) == (160, 160)
        spans = ((1, 100, 0, 1), (2, 60, 1, 2))      # the 60 are made in the pass that reads the 100
        census = lambda i: carry_census_from_spans(  # noqa: E731
            spans, boundary_count=3, timesteps=1, transfer="collapse", groups=(0,) * 3, own_reads=spans, intervals=i)
        assert census(None)["onchip_peak_live_elements"] == 100
        assert census((0, 1, 2))["onchip_peak_live_elements"] == 160

    def test_the_crossings_do_not_depend_on_the_barriers(self):
        census = [carry_census_from_spans(self.SPANS, boundary_count=4, timesteps=1, transfer="collapse",
                                          groups=(0,) * 4, own_reads=self.SPANS, intervals=i)
                  for i in (None, (0, 0, 1, 1))]
        kept = [{k: v for k, v in c.items() if "peak" not in k} for c in census]
        assert kept[0] == kept[1]


def _record(mapping):
    return schedule_record_from_mapping(mapping, weight_bits=4, params_reloaded=0, timesteps=STEPS,
                                        pass_transfer=TRANSFER)


class TestBothPlanes:
    @pytest.mark.parametrize("b", [None, 3])
    @pytest.mark.parametrize("d", [2, 5])
    @pytest.mark.parametrize("copies", ["", "copies"])
    @pytest.mark.parametrize("geometry", ["together", "groups"])
    def test_they_state_one_schedule_and_one_live_carry(self, geometry, copies, d, b):
        from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline

        platform, program = _pipelined("residual", geometry, copies)
        platform.update({KEY: d}, **_slots(b))
        scheduled, specs = _ladder_noc(program, platform, 10)
        mapping = build_hybrid_mapping_for_pipeline(program.ir, platform)
        candidate = candidate_carry_census(specs, scheduled.noc, timesteps=STEPS, pass_transfer=TRANSFER)
        record = _record(mapping)
        passes, barriers = scheduled.noc.schedule_census
        assert (record.pass_count, record.sync_count) == (passes, barriers) and barriers < passes - 1
        stats = LayoutPlan.from_hybrid_mapping(mapping).stats
        assert (stats.schedule_pass_count, stats.schedule_sync_count) == (passes, barriers)
        assert record.carry.peak_live_bytes == candidate["peak_live_bytes"]
        assert max(g.onchip_peak_live_elements for g in record.wavefronts) == candidate["onchip_peak_live_elements"]
        built, planned = mapping_program_passes(mapping).rows, scheduled.facts.passes.rows
        if b is not None:
            spans = [input_span(rows, lambda _row: 1, evaluated_tiles)[0][SPAN_SYNCS].value for rows in (built, planned)]
            assert spans[0] == spans[1] < passes - 1
        assert ScheduleRecord.from_dict(record.to_dict()) == record
        assert {s.barrier_interval for s in record.segments()} == {
            barrier_interval(s) for s in mapping.stages if s.kind == "neural"}

    def test_without_the_key_no_stage_and_no_record_states_an_interval(self):
        program = V.build(V.lane_program("block").ir, V.cores(8), True, **COPIES)
        assert not any(hasattr(s, SCHEDULE_BARRIER_INTERVAL) for s in program.stages)
        assert position_intervals(program.stages, range(len(program.stages))) is None
        assert all("barrier_interval" not in s for s in _record(program).to_dict()["stages"])
        passes, barriers = stage_pass_census(V.neural(program))
        assert barriers == passes - len({s.schedule_segment_index for s in V.neural(program)})


class TestExactness:
    @pytest.fixture(scope="class")
    def block(self):
        return V.lane_program("block")

    @pytest.mark.parametrize("b", [None, 3])
    @pytest.mark.parametrize("copies", [{}, COPIES], ids=["one_copy", "copies"])
    @pytest.mark.parametrize("d", [2, 7])
    @pytest.mark.parametrize("count", [8, 3])
    def test_a_value_program_equals_the_identity_program_and_the_golden(self, block, count, d, copies, b):
        program = V.build(block.ir, V.cores(count), True, products_per_barrier=d, **copies, **_slots(b))
        passes, barriers = stage_pass_census(V.neural(program))
        assert barriers < passes - 1
        x = integer_inputs(block, 5)
        want = V.value(block.identity().hybrid_mapping, x)
        assert_exact(V.value(program, x), want)
        codes, steps = run_golden(program, x)
        assert_exact(torch.as_tensor(codes * steps), want)

    @pytest.mark.parametrize("variant", ["streamed_lif", "synchronized", "cascaded"])
    @pytest.mark.parametrize("b", [None, 2])
    def test_a_spiking_chain_equals_the_identity_program(self, variant, b):
        ir = W02.lif_ir(W02.lif_conv_chain(widths=(6, 20)), 64, 16)
        flow = W02.lif_flow if variant == "streamed_lif" else (lambda hybrid: _ttfs_flow(hybrid, variant))
        programs = {(d, b or 1): V.build(ir, LIF_COPY_CORES, True, allow_coalescing=False, products_per_barrier=d,
                                         **COPIES, **_slots(b)) for d in (2, 5)}
        assert all(barrier_interval(s) is not None for p in programs.values() for s in V.neural(p))
        _check_flow(flow, ir, programs)
