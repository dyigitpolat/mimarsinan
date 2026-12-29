"""The static check on programs that state an overlap schedule (``mapping/support/overlap``): weight writes and transfers
of carried values beside the computation. The estimate takes an interval as the longer of its computation and of the
writes and transfers assigned to it, so the check establishes what makes that program equal to the one that writes each
load before its first pass: each tile is written in full on a core of its own, after all writes and products of the
core's earlier tiles and before the interval of the tile's first product (H10), each value that crosses loads leaves the
buffer after the interval that makes it and enters, after that, before the first that reads it (H9), and the bytes beside an interval and in
the buffer are those that the estimate assumes. Each rule is bitten by a fault planted in a built program, with and
without overlapping inputs, and the batch executor stops on the faults that change what a product reads."""

from __future__ import annotations

import copy
import functools
import random
from dataclasses import replace

import pytest

from mimarsinan.chip_simulation.value_run.batch_chip import BatchRunError
from mimarsinan.chip_simulation.value_run.batch_execution import run_batch
from mimarsinan.certification.program_check.check.overlap import _core_order
from mimarsinan.certification.program_check.forms import base
from mimarsinan.certification.program_check.report import ESTABLISHED, ConditionResult
from mimarsinan.deployment_record.build.program_census.overlap_schedule import state_overlap
from mimarsinan.mapping.support.batch_order import SCHEDULE_BATCH_LOAD
from mimarsinan.mapping.support.overlap import (
    SCHEDULE_OVERLAP, Interval, Load, OverlapBudget, Tile, Transfer, Write, plan_overlap, stated_overlap)
from mimarsinan.mapping.support.wavefront_stages import (
    SCHEDULE_DARK_CORES, SCHEDULE_WAVEFRONT, dark_cores, wavefront_head)

from unit.certification.program_check.test_barrier_interval_forms import SLOTS, _block, _check, _failed
from unit.chip_simulation.value_run.integer_programs import integer_inputs
from unit.mapping.pipelined_multiplexing import vehicles as V

BATCH = 6
BOTH = pytest.mark.parametrize("b", [None, 3])


@functools.lru_cache(maxsize=None)
def _built(count: int, b, write=512, transfer=200):
    return state_overlap(V.build(_block().ir, V.cores(count), True, **_keys(b)), _platform(count, b, write, transfer))


def _keys(b):
    return dict(layer_replication=True, products_per_barrier=3, group_serves_batch=True,
                unshared_layers_share_passes=True, **SLOTS[b])


def _platform(count: int, b, write, transfer):
    beside = {k: v for k, v in (("write_bytes_beside_pass", write), ("transfer_bytes_beside_pass", transfer)) if v}
    return {**_keys(b), **beside, "cores": V.cores(count), "weight_bits": 4, "activation_bits": 4,
            "inference_batch_K": BATCH, "carry_buffer_bytes": 1 << 16}


def _with(program, **changes):
    """A copy of ``program`` that states its schedule with ``changes``."""
    bad = copy.deepcopy(program)
    setattr(bad, SCHEDULE_OVERLAP, replace(stated_overlap(program), **changes))
    return bad


def _stops(program):
    with pytest.raises(BatchRunError):
        run_batch(program, integer_inputs(_block(), BATCH))


def test_the_program_field_is_registered_with_its_readers():
    assert base.PROGRAM[SCHEDULE_OVERLAP] == ("H9", "H10")


@BOTH
@pytest.mark.parametrize("count, write, transfer", [(3, 512, 200), (3, 512, None), (3, None, 200), (8, 64, 9)])
def test_a_program_that_writes_and_moves_beside_its_computation_is_established(count, b, write, transfer):
    program = _built(count, b, write, transfer)
    stated = stated_overlap(program)
    assert any(w.beside for w in stated.writes) == (write is not None)
    assert bool(stated.transfers) == (transfer is not None and count == 3)
    report = _check(program, count)
    assert report.established("theorem1"), (report.theorem1, report.failures_by_condition())


def _tiles_of(program, load):
    """Per tile of ``load``, its first and last interval of a run, read off the program as a test oracle."""
    from mimarsinan.certification.program_check.check.overlap import _loads

    return _loads(V.neural(program), 4)[0][load].computes


@BOTH
def test_a_core_written_in_an_interval_in_which_it_computes(b):
    """The next load's weights go into a core whose present tile still serves its last run."""
    program = _built(3, b)
    stated = stated_overlap(program)
    at = next(i for i, w in enumerate(stated.writes) if w.beside and w.load == w.at_load + 1)
    w = stated.writes[at]
    core = stated.cells[w.load][w.tile]
    last = _tiles_of(program, w.at_load)[stated.cells[w.at_load].index(core)][1]
    bad = _with(program, writes=(*stated.writes[:at], w._replace(run=stated.budget.runs - 1, interval=last),
                                 *stated.writes[at + 1:]))
    _failed(_check(bad, 3), "H10", "write_on_a_computing_core")
    _stops(bad)


@BOTH
def test_a_core_written_before_the_last_run_has_used_it(b):
    """The core has served its last product of the first run, and the second run still needs its weights."""
    program = _built(3, b)
    stated = stated_overlap(program)
    at = next(i for i, w in enumerate(stated.writes) if w.beside and w.load == w.at_load + 1)
    bad = _with(program, writes=(*stated.writes[:at], stated.writes[at]._replace(run=0), *stated.writes[at + 1:]))
    _failed(_check(bad, 3), "H10", "write_on_a_computing_core")
    _stops(bad)


@functools.lru_cache(maxsize=None)
def _with_an_idle_core(b, load: int):
    """The program of three cores on a chip of four: ``load`` writes one more core, whose weights no pass uses."""
    program = copy.deepcopy(_built(3, b))
    delattr(program, SCHEDULE_OVERLAP)
    head = [s for s in V.neural(program) if not s.schedule_weights_resident][load]
    mapping = head.hard_core_mapping
    mapping.cores.append(copy.deepcopy(mapping.cores[0]))
    mapping.soft_core_placements_per_hard_core.append([])
    count = len(mapping.cores)
    setattr(head, SCHEDULE_DARK_CORES, tuple(sorted(dark_cores(head) | {count - 1})))
    if wavefront_head(head) is not None:
        setattr(head, SCHEDULE_WAVEFRONT, replace(wavefront_head(head), layout_cores=count))
    return state_overlap(program, _platform(4, b, 8192, 200))


def _rewritten(program, cells, *own):
    """``program`` with ``cells`` and with the writes ``own`` in place of the planned ones of the same tiles."""
    tiles = {(w.load, w.tile) for w in own}
    return _with(program, cells=cells, writes=(*(w for w in stated_overlap(program).writes if (w.load, w.tile) not in tiles),
                                               *own))


def _size(program, load, tile):
    return sum(w.size for w in stated_overlap(program).writes if (w.load, w.tile) == (load, tile))


@BOTH
@pytest.mark.parametrize("order", ["before", "after", "between", "beside one interval", "alone before one interval"])
def test_an_earlier_load_s_write_that_does_not_end_before_the_later_load_s(b, order):
    """Load 1 writes a core whose weights no pass uses, and load 2 takes the same core. Nothing but the order of the two
    writes says which weights the core holds: a write after the later load's, or in the same interval, leaves load 2
    with the wrong ones. In their order, the same two writes are established."""
    program = _with_an_idle_core(b, 1)
    stated, last = stated_overlap(program), stated_overlap(program).budget.runs - 1
    assert _check(program, 4).established("theorem1")
    idle, size = _size(program, 1, 3), _size(program, 2, 0)
    cells = (*stated.cells[:2], (stated.cells[1][3],))
    own = {"before": (Write(1, 3, idle, 1, 0, 0, True), Write(2, 0, size, 1, last, 1, True)),
           "after": (Write(2, 0, size, 1, last, 1, True), Write(1, 3, idle, 2, 0, 0, False)),
           "between": (Write(2, 0, 32, 1, last, 1, True), Write(1, 3, idle, 1, last, 2, True),
                       Write(2, 0, size - 32, 1, last, 3, True)),
           "beside one interval": (Write(1, 3, idle, 1, last, 1, True), Write(2, 0, size, 1, last, 1, True)),
           "alone before one interval": (Write(1, 3, idle, 2, 0, 0, False), Write(2, 0, size, 2, 0, 0, False))}[order]
    changed = _rewritten(program, cells, *own)
    if order == "before":
        assert _check(changed, 4).established("theorem1")
        run_batch(changed, integer_inputs(_block(), BATCH))
        return
    _failed(_check(changed, 4), "H10", "write_order")
    _stops(changed)


@BOTH
def test_the_next_load_s_idle_core_that_takes_the_place_of_weights_before_their_first_product(b):
    """Load 1's tile is written while load 0 computes, then load 2's idle weights go into its core before it computes."""
    program = _with_an_idle_core(b, 2)
    cells = stated_overlap(program).cells
    tile = cells[1].index(3)                                                       # the core that load 0 leaves free
    bad = _rewritten(program, (*cells[:2], (0, 3)), Write(1, tile, _size(program, 1, tile), 0, 0, 0, True),
                     Write(2, 1, _size(program, 2, 1), 1, 0, 0, False), Write(2, 0, _size(program, 2, 0), 2, 0, 0, False))
    _failed(_check(bad, 4), "H10", "write_on_a_computing_core")
    _stops(bad)


def test_every_planned_schedule_keeps_the_order_on_each_core():
    """Random loads, tiles without a product among them, on random chips: the planner's writes never cross."""
    rng = random.Random(30)
    for _case in range(150):
        cores, loads = rng.randint(2, 7), []
        for _load in range(rng.randint(2, 5)):
            count = rng.randint(1, 6)
            tiles = [Tile(32 * rng.randint(1, 6), *sorted(rng.choices(range(count), k=2))) for _ in range(
                rng.randint(1, cores))]
            idle = [rng.random() < 0.3 for _ in tiles]
            loads.append((Load(tuple(Interval(rng.randint(1, 3)) for _ in range(count)), tuple(
                t._replace(first=count - 1, last=count - 1) if off else t for t, off in zip(tiles, idle))), idle))
        runs = rng.randint(1, 3)
        cells, writes = plan_overlap([load for load, _idle in loads], OverlapBudget(
            rng.choice((32, 96, 512)), None, runs, cores, 32, 4))
        start, result = [0], ConditionResult("H10", ESTABLISHED)
        for load, _idle in loads:
            start.append(start[-1] + runs * len(load.intervals))
        times = {}
        for w in writes:
            at = 2 * (start[w.at_load] + w.run * len(loads[w.at_load][0].intervals) + w.interval) + int(w.beside)
            low, high = times.get((w.load, w.tile), (at, at))
            times[w.load, w.tile] = (min(low, at), max(high, at))
        _core_order(cells, times, {
            (n, t): (2 * (start[n] + tile.first) + 1, 2 * (start[n + 1] - len(load.intervals) + tile.last) + 1)
            for n, (load, idle) in enumerate(loads) for t, tile in enumerate(load.tiles) if not idle[t]}, result)
        assert result.checked == sum(map(len, cells)) and not result.found, [v.text() for v in result.violations]


@BOTH
def test_a_write_that_runs_beside_the_first_product_of_its_tile(b):
    program = _built(3, b)
    stated = stated_overlap(program)
    at = next(i for i, w in enumerate(stated.writes) if not w.beside)
    bad = _with(program, writes=(*stated.writes[:at], stated.writes[at]._replace(beside=True), *stated.writes[at + 1:]))
    _failed(_check(bad, 3), "H10", "read_during_write")
    _stops(bad)


@BOTH
def test_a_tile_that_is_not_written_in_full(b):
    program = _built(3, b)
    stated = stated_overlap(program)
    bad = _with(program, writes=stated.writes[:-1])
    _failed(_check(bad, 3), "H10", "write_incomplete")
    _stops(bad)
    short = _with(program, writes=(*stated.writes[:-1], stated.writes[-1]._replace(size=stated.writes[-1].size - 1)))
    _failed(_check(short, 3), "H10", "write_incomplete")


@BOTH
def test_two_tiles_of_a_load_on_one_core(b):
    program = _built(3, b)
    cells = stated_overlap(program).cells
    bad = _with(program, cells=(cells[0], (cells[1][0], cells[1][0], *cells[1][2:]), *cells[2:]))
    _failed(_check(bad, 3), "H10", "one_core_per_tile")
    _stops(bad)


def test_a_core_that_the_chip_does_not_have():
    program = _built(3, None)
    cells = stated_overlap(program).cells
    _failed(_check(_with(program, cells=((99, *cells[0][1:]), *cells[1:])), 3), "H10", "one_core_per_tile")


@BOTH
@pytest.mark.parametrize("change", [{"tile": 99}, {"run": 99}, {"interval": 999}, {"at_load": -1}, {"size": 0}])
def test_a_write_outside_the_batch(b, change):
    program = _built(3, b)
    writes = stated_overlap(program).writes
    _failed(_check(_with(program, writes=(writes[0]._replace(**change), *writes[1:])), 3), "H10", "write_place")


def test_writes_that_the_budget_does_not_have():
    program = _built(3, None)
    budget = replace(stated_overlap(program).budget, write_bytes=None)
    _failed(_check(_with(program, budget=budget), 3), "H10", "write_place")


@BOTH
def test_more_bytes_than_an_interval_has_room_for(b):
    """The writes of a later interval join an earlier one that is full: every core is still free there."""
    program = _built(8, b, 64, 9)
    stated = stated_overlap(program)
    at = next(i for i, (v, w) in enumerate(zip(stated.writes, stated.writes[1:]))
              if v.beside and w.beside and v[:2] == w[:2] and v[3:] != w[3:]) + 1
    to = stated.writes[at - 1]
    bad = _with(program, writes=(*stated.writes[:at], stated.writes[at]._replace(
        at_load=to.at_load, run=to.run, interval=to.interval), *stated.writes[at + 1:]))
    _failed(_check(bad, 8), "H10", "write_over_budget")
    assert run_batch(bad, integer_inputs(_block(), BATCH))[1].intervals_over_budget == 1


@BOTH
def test_a_schedule_on_a_program_that_states_no_loads(b):
    bad = copy.deepcopy(_built(3, b))
    delattr(V.neural(bad)[-1], SCHEDULE_BATCH_LOAD)
    _failed(_check(bad, 3), "H10", "overlap_without_loads")


@BOTH
@pytest.mark.parametrize("change", [{"passes": 1}, {"into": 1}, {"out": 1}])
def test_an_estimate_of_other_intervals(b, change):
    program = _built(3, b)
    loads = stated_overlap(program).loads
    at = next(e for e, i in enumerate(loads[1]) if i.passes > 1 and i.into and i.out == 0) if "out" in change else 0
    field, step = next(iter(change.items()))
    other = loads[1][at]._replace(**{field: getattr(loads[1][at], field) + step})
    bad = _with(program, loads=(loads[0], (*loads[1][:at], other, *loads[1][at + 1:]), *loads[2:]))
    _failed(_check(bad, 3), "H9", "overlap_estimate")


def _transfer(program, into):
    transfers = stated_overlap(program).transfers
    return transfers, next(i for i, t in reversed(list(enumerate(transfers))) if t.into == into)


@BOTH
def test_a_value_that_enters_in_the_interval_that_reads_it(b):
    program = _built(3, b)
    transfers, at = _transfer(program, True)
    late = transfers[at]._replace(interval=transfers[at].interval + 1)
    bad = _with(program, transfers=(*transfers[:at], late, *transfers[at + 1:]))
    _failed(_check(bad, 3), "H9", "value_not_in_buffer")
    _stops(bad)


@BOTH
def test_a_value_that_never_enters(b):
    program = _built(3, b)
    transfers, at = _transfer(program, True)
    _failed(_check(_with(program, transfers=transfers[:at] + transfers[at + 1:]), 3), "H9", "value_not_in_buffer")


@BOTH
@pytest.mark.parametrize("back", [2, 3, 50])
def test_a_value_that_enters_before_it_has_left(b, back):
    """A value leaves by the end of the load that makes it, and it may enter from the start of the load that reads it on:
    -1 is alone before the load, or the last interval of the run before. Any earlier interval is rejected, whatever its
    number, so no accepted schedule moves a value in before it has left."""
    program = _built(3, b)
    stated = stated_overlap(program)
    for t in stated.transfers:
        made = next(x for x in stated.transfers if not x.into and (x.slot, x.node) == (t.slot, t.node))
        assert not t.into or (made.load < t.load and made.interval <= len(stated.loads[made.load]) and t.interval >= -1)
    transfers, at = _transfer(program, True)
    bad = _with(program, transfers=(*transfers[:at], transfers[at]._replace(interval=-back), *transfers[at + 1:]))
    _failed(_check(bad, 3), "H9", "value_not_in_buffer")
    _stops(bad)


@BOTH
def test_a_value_that_leaves_after_its_load_or_twice(b):
    program = _built(3, b)
    transfers, at = _transfer(program, False)
    end = len(stated_overlap(program).loads[transfers[at].load])
    for later in (end + 1, end + 40):
        bad = _with(program, transfers=(*transfers[:at], transfers[at]._replace(interval=later), *transfers[at + 1:]))
        _failed(_check(bad, 3), "H9", "value_leaves_too_early")
        _stops(bad)
    twice = _with(program, transfers=(*transfers, transfers[at]._replace(interval=end + 1)))
    _failed(_check(twice, 3), "H9", "value_leaves_too_early")
    into, at = _transfer(program, True)
    _failed(_check(_with(program, transfers=(*into, into[at])), 3), "H9", "value_not_in_buffer")


@BOTH
def test_a_value_that_leaves_in_the_interval_that_makes_it(b):
    program = _built(3, b)
    transfers, at = _transfer(program, False)
    early = transfers[at]._replace(interval=transfers[at].interval - 1)
    bad = _with(program, transfers=(*transfers[:at], early, *transfers[at + 1:]))
    _failed(_check(bad, 3), "H9", "value_leaves_too_early")
    _stops(bad)


@BOTH
def test_a_transfer_of_a_value_that_does_not_cross(b):
    program = _built(3, b)
    transfers = stated_overlap(program).transfers
    _failed(_check(_with(program, transfers=(*transfers, Transfer(0, 10 ** 6, 4, 1, 0, True))), 3), "H9",
            "unknown_transfer")
    other = transfers[0]._replace(values=transfers[0].values + 1)
    _failed(_check(_with(program, transfers=(other, *transfers[1:])), 3), "H9", "unknown_transfer")


@BOTH
def test_more_values_than_the_buffer_holds(b):
    """The buffer that holds the peak passes, one byte less fails."""
    program = _built(3, b)
    stated = stated_overlap(program)
    peak = run_batch(program, integer_inputs(_block(), BATCH))[1].peak_values
    need = stated.budget.value_size(peak)
    fits = _with(program, budget=replace(stated.budget, buffer_bytes=need))
    assert _check(fits, 3).established("theorem1")
    _failed(_check(_with(program, budget=replace(stated.budget, buffer_bytes=need - 1)), 3), "H9", "buffer_exceeded")
