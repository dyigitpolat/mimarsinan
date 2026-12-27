"""The partition planners behind one interface, on random small programs: the exact plan equals the best of every
partition by brute force and is never slower than any other planner; the plan with stationary layers equals the best
over every partition, copies and set of kept layers, and is never slower than the exact plan; and the toolchain plans
the passes and writes the bytes that each plan states."""

from __future__ import annotations

import itertools
import math

import pytest

from mimarsinan.deployment_record.build.write_census import period_census
from mimarsinan.deployment_record.platform_physics import get_platform_physics
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.noc import collect_noc_fragments
from mimarsinan.mapping.support.schedule.pass_planner import plan_program_passes
from mimarsinan.search.problems.joint.candidate_fragments import StageSemantics, candidate_program_facts
from mimarsinan.search.problems.partition import PLANNERS, ChipCores, PartitionError, PartitionProblem, PlanTimes
from mimarsinan.search.problems.partition.genetic import GeneticSearch

from .vehicles import AXONS, NEURONS, chip, problem

EPS = 1e-9


def _solvable(seeds, counts, **kwargs):
    """The random problems of ``seeds`` whose program fits ``counts`` cores level by level."""
    out = []
    for seed, count in itertools.product(seeds, counts):
        made = problem(seed, count, **kwargs)
        try:
            PLANNERS["layerwise"](made)
        except PartitionError:
            continue
        out.append(pytest.param(seed, count, id=f"{seed}-{count}"))
    return out


SMALL = _solvable(range(24), (6, 10, 18))


def _partitions(levels: int):
    for inner in itertools.product((False, True), repeat=levels - 1):
        yield [0] + [i + 1 for i, cut in enumerate(inner) if cut] + [levels]


def _options(made: PartitionProblem, unit: int, first: int, end: int):
    span = made.spans.span(unit, first, end)
    if span is None:
        return None
    for option in range(len(span.copies)):
        made.spans.settle(span, option)
    return span


class TestTheExactPlan:
    @pytest.mark.parametrize("seed,count", SMALL)
    def test_it_is_the_best_of_every_partition(self, seed, count):
        """Brute force: every partition, every option of each group, reloaded or (all layouts on the chip) resident."""
        made = problem(seed, count)
        per_unit = []
        for u, unit in enumerate(made.spans.units):
            if unit.wave is None:
                (tiles, size), ran = made.chip.load(unit.specs), unit.owned_passes(count)
                per_unit.append([[(tiles, size, ran[0] * made.times.per_pass)]])
                continue
            choices = []
            for cuts in _partitions(len(unit.levels)):
                spans = [_options(made, u, a, b) for a, b in zip(cuts, cuts[1:])]
                if all(s is not None for s in spans):
                    choices.append([[(int(s.total_tiles[o]), float(s.size[o].sum()), s.passes[o] * made.times.per_pass)
                                     for o in range(len(s.copies))] for s in spans])
            per_unit.append([list(pick) for groups in choices for pick in itertools.product(
                *([min(g, key=lambda x: x[1] * made.times.write_per_byte + x[2])] for g in groups))]
                + [("all", groups) for groups in choices])
        reloaded = sum(min(sum(size * made.times.write_per_byte + ran for _t, size, ran in pick)
                           for pick in unit if not isinstance(pick, tuple)) for unit in per_unit)
        resident = _least_resident(per_unit, count)
        assert PLANNERS["exact"](made).time_ns_per_run == pytest.approx(min(reloaded, resident), rel=EPS)

    @pytest.mark.parametrize("inputs", [1, 4])
    @pytest.mark.parametrize("seed,count", _solvable(range(24, 60), (8, 14, 40)))
    def test_no_planner_is_faster(self, seed, count, inputs):
        """The property the comparison rests on: at the same cut positions, copies rule and times, exact <= every
        other planner, and with stationary layers <= exact."""
        made = problem(seed, count, inputs, per_pass=60.0 + 37 * (seed % 7), crossing=0.5 * (seed % 3))
        time = {name: plan(made).time_ns_per_run for name, plan in PLANNERS.items()}
        assert all(time["exact"] <= t * (1 + EPS) for name, t in time.items() if name != "stationary"), time
        assert time["stationary"] <= time["exact"] * (1 + EPS), time


def _least_resident(per_unit, count: int) -> float:
    """The least passes time of layouts that fit ``count`` cores side by side (a knapsack over the units)."""
    best = {0: 0.0}
    for unit in per_unit:
        fronts = [pick for pick in unit if isinstance(pick, tuple)] or [("all", [unit[0]])]
        now: dict = {}
        for _all, groups in fronts:
            held = dict(best)
            for group in groups:
                held = _merge((t + x[0], ran + x[2]) for t, ran in held.items() for x in group if t + x[0] <= count)
            for t, ran in held.items():
                now[t] = min(now.get(t, math.inf), ran)
        best = now
    return min(best.values(), default=math.inf)


def _merge(pairs) -> dict:
    out: dict = {}
    for t, ran in pairs:
        out[t] = min(out.get(t, math.inf), ran)
    return out


class TestTheStationaryPlan:
    @pytest.mark.parametrize("seed,count", _solvable(range(60, 90), (7, 12), segments=1, levels=3))
    def test_it_is_the_best_of_every_partition_and_kept_set(self, seed, count):
        made = problem(seed, count, segments=1, levels=3)
        times, best = made.times, PLANNERS["exact"](made).time_ns_per_run
        groups_of = []
        for u, unit in enumerate(made.spans.units):
            if unit.wave is None:
                tiles, size = made.chip.load(unit.specs)
                groups_of.append([[[(tiles, size, 0, 0), (tiles, 0.0, tiles, 1)]]])
                continue
            choices = []
            for cuts in _partitions(len(unit.levels)):
                spans = [_options(made, u, a, b) for a, b in zip(cuts, cuts[1:])]
                if all(s is not None for s in spans):
                    choices.append([[_kept(s, o, stay) for o in range(len(s.copies)) for stay in itertools.product(
                        (False, True), repeat=len(s.layers))] for s in spans])
            groups_of.append(choices)
        for partition in itertools.product(*groups_of):
            groups = [g for unit in partition for g in unit]
            for pick in itertools.product(*groups):
                held = sum(x[2] for x in pick)
                cost = 0.0
                for x, unit in zip(pick, [u for u, part in enumerate(partition) for _ in part]):
                    owned = made.spans.units[unit] if made.spans.units[unit].wave is None else None
                    room = count - held + x[2]
                    ran = (x[3], 1) if owned is None else owned.owned_passes(room) if room > 0 else None
                    if ran is None or (owned is None and x[0] > room) or (x[2] and ran[1] > 1):
                        cost = math.inf  # a wavefront group needs its layout at once, an owned unit may take passes
                        break
                    cost += x[1] * times.write_per_byte + ran[0] * times.per_pass
                best = min(best, cost)
        assert PLANNERS["stationary"](made).time_ns_per_run == pytest.approx(best, rel=EPS)

    def test_a_layer_that_no_allotment_names_is_reloaded(self):
        """A key without a perceptron index holds one copy and is never kept on its own."""
        specs = [LayoutSoftCoreSpec(20, 16, latency_tag=q, segment_id=0, bank_id=q, name=f"b{q}p{p}",
                                    perceptron_index=None if q else 0) for q in range(2) for p in range(4)]
        reads = [frozenset()] * 4 + [frozenset({p}) for p in range(4)]
        made = PartitionProblem(specs, reads, chip(3), PlanTimes(100.0, 1.0))
        plan = PLANNERS["stationary"](made)
        assert None not in plan.stationary and all(None not in g.copies for g in plan.groups)


def _kept(span, option: int, stay) -> tuple:
    tiles = int(span.total_tiles[option])
    held = sum(int(span.tiles[option, k]) for k, s in enumerate(stay) if s)
    size = float(sum(span.size[option, k] for k, s in enumerate(stay) if not s))
    return tiles, size, held, int(span.passes[option])


def _planned(made: PartitionProblem, plan, count: int):
    """The candidate plane's program of a plan's declaration: its fragments and its period census."""
    from types import SimpleNamespace
    reads, runs, specs = made.producers, made.runs, list(made.softcores)
    census = SimpleNamespace(pair_wires={(p, c): int(specs[p].output_count) for c, ps in enumerate(reads)
                                         for p in sorted(ps)}, spec_runs=tuple(runs))
    keys = dict(position_multiplexing=True, pipelined_multiplexing=True, **plan.declaration())
    if made.inputs > 1:
        keys.update(batch_pipeline_slots=made.inputs, carry_input_slots=made.inputs)
    cores = [LayoutHardCoreType(AXONS, NEURONS, count)]
    program = plan_program_passes(specs, cores, allow_coalescing=True, allow_splitting=True,
                                  max_schedule_passes=1 << 20, runs=runs, producers=reads, **keys)
    noc = collect_noc_fragments(softcores=specs, core_types=cores, census=census, allow_scheduling=True,
                                allow_neuron_splitting=True, allow_coalescing=True, max_schedule_passes=1 << 20,
                                runs=runs, **keys)
    facts = candidate_program_facts(specs, noc, StageSemantics(), timesteps=1, weight_bits=4, pass_transfer="collapse")
    return program, period_census(facts.passes, weight_bits=4, capacity={(AXONS, NEURONS): count}).census


class TestTheToolchainBuildsWhatThePlanStates:
    @pytest.mark.parametrize("name", list(PLANNERS))
    @pytest.mark.parametrize("inputs", [1, 3])
    @pytest.mark.parametrize("seed,count", _solvable(range(90, 104), (9, 16)))
    def test_the_passes_and_the_period_writes_agree(self, seed, count, inputs, name):
        made = problem(seed, count, inputs, per_pass=120.0)
        plan = PLANNERS[name](made)
        program, census = _planned(made, plan, count)
        assert program.total_pass_count == plan.passes
        assert sum(p.payload_bytes for p in census.passes) == pytest.approx(plan.written_bytes)


class TestTheGeneticSearch:
    def test_a_seed_gives_one_plan_and_the_fittest_never_gets_worse(self):
        made = problem(31, 14, 2)
        runs = [GeneticSearch(made.spans, made.cuts(), seed=5) for _ in range(2)]
        assert runs[0].run() == runs[1].run()
        assert len(runs[0].history) == 30 and runs[0].history == sorted(runs[0].history, reverse=True)

    def test_it_keeps_the_paper_s_parameters(self):
        made = problem(31, 14)
        search = GeneticSearch(made.spans, made.cuts())
        assert (search.population, search.generations, search.selected) == (100, 30, 20)

    def test_patience_stops_a_search_that_no_longer_improves(self):
        made = problem(31, 14)
        search = GeneticSearch(made.spans, made.cuts(), patience=3)
        search.run()
        assert len(search.history) < 30

    @pytest.mark.parametrize("seed", range(6))
    def test_every_partition_covers_the_units_with_valid_groups(self, seed):
        made = problem(24 + seed, 14)
        cuts = GeneticSearch(made.spans, made.cuts(), seed=seed).run()
        for unit, levels in made.cuts():
            assert cuts[unit][0] == 0 and cuts[unit][-1] == levels
            assert all(made.spans.span(unit, a, b) is not None for a, b in zip(cuts[unit], cuts[unit][1:]))


class TestTheChipSTimes:
    def test_they_are_the_declared_constants(self):
        times = PlanTimes.of(get_platform_physics("study_compass"))
        assert times.write_per_byte == pytest.approx(8 / 91 / 0.256) and times.crossing_per_value == 0.0
        assert times.per_pass == pytest.approx(8 / 91e6 * 1e9 + 465.0)
        assert PlanTimes.of(get_platform_physics("study_compass"), steps_per_pass=3).per_pass == pytest.approx(
            3 * 8 / 91e6 * 1e9 + 465.0)

    @pytest.mark.parametrize("name", ["neurram", "hermes_64", "sram_cim_macro"])
    def test_a_chip_that_programs_by_the_unit_is_refused_by_name(self, name):
        with pytest.raises(PartitionError, match="declares no t_program_per_byte"):
            PlanTimes.of(get_platform_physics(name))


class TestTheProblem:
    def test_the_crossing_price_counts_values_that_later_groups_read(self):
        """Two levels of four 16-wide instances, each read by the next level: cut between them, 64 values leave the
        chip and come back at 0.5 ns each way; together, none does."""
        specs = [LayoutSoftCoreSpec(20, 16, latency_tag=q, segment_id=0, bank_id=q, perceptron_index=q)
                 for q in range(2) for _ in range(4)]
        reads = [frozenset()] * 4 + [frozenset({p}) for p in range(4)]
        made = PartitionProblem(specs, reads, chip(4), PlanTimes(0.0, 1.0, 0.5), inputs=3)
        assert [g.crossing for g in made.plan_of({0: [0, 1, 2]}).groups] == [2 * 64 * 3 * 0.5, 0.0]
        assert [g.crossing for g in made.plan_of({0: [0, 2]}).groups] == [0.0]

    def test_a_chip_of_two_core_types_is_refused_by_name(self):
        with pytest.raises(PartitionError, match="2 core types"):
            ChipCores.of([LayoutHardCoreType(32, 16, 4), LayoutHardCoreType(64, 16, 4)], weight_bits=4)

    def test_a_layer_of_two_levels_is_refused_by_name(self):
        specs = [LayoutSoftCoreSpec(8, 8, latency_tag=q, segment_id=0, bank_id=0, perceptron_index=0) for q in (0, 1)]
        with pytest.raises(PartitionError, match="runs in two levels"):
            PartitionProblem(specs, [frozenset(), frozenset({0})], chip(4), PlanTimes(1.0, 1.0))

    def test_a_program_no_partition_fits_is_refused_by_name(self):
        specs = [LayoutSoftCoreSpec(200, 16, latency_tag=0, segment_id=0, bank_id=0, perceptron_index=0)
                 for _ in range(3)]
        made = PartitionProblem(specs, [frozenset()] * 3, chip(4), PlanTimes(1.0, 1.0))
        with pytest.raises(PartitionError, match="no partition of the program"):
            PLANNERS["exact"](made)
        with pytest.raises(PartitionError, match="do not fit the chip together"):
            PLANNERS["layerwise"](made)

    def test_a_planner_that_drops_the_writes_is_caught(self):
        """Seeded fault: the exact program on a time model that forgets the written bytes picks a plan that the
        true times price above the exact one."""
        made, blind = problem(27, 14, per_pass=5.0), problem(27, 14, per_pass=5.0)
        object.__setattr__(blind.times, "write_per_byte", 0.0)
        wrong = PLANNERS["exact"](blind)
        cuts = {u: sorted({g.first for g in wrong.groups if g.unit == u} | {n}) for u, n in blind.cuts()}
        assert made.plan_of(cuts).time_ns_per_run >= PLANNERS["exact"](made).time_ns_per_run
        assert wrong.time_ns_per_run < PLANNERS["exact"](made).time_ns_per_run
