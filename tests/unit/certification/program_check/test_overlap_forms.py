"""The static check on programs that state an overlap schedule (``mapping/support/overlap``): weight writes and transfers
of carried values beside the computation. The estimate takes an interval as the longer of its computation and of the
writes and transfers assigned to it, so the check establishes what makes that program equal to the one that writes each
load before its first pass: each tile is written in full on a core of its own, after the core's last product with its
earlier weights and before the interval of the tile's first product (H10), each value that crosses loads leaves the buffer
after the interval that makes it and enters before the first that reads it (H9), and the bytes beside an interval and in
the buffer are those that the estimate assumes. Each rule is bitten by a fault planted in a built program, with and
without overlapping inputs, and the batch executor stops on the faults that change what a product reads."""

from __future__ import annotations

import copy
import functools
from dataclasses import replace

import pytest

from mimarsinan.chip_simulation.value_run.batch_chip import BatchRunError
from mimarsinan.chip_simulation.value_run.batch_execution import run_batch
from mimarsinan.certification.program_check.forms import base
from mimarsinan.deployment_record.build.program_census.overlap_schedule import state_overlap
from mimarsinan.mapping.support.batch_order import SCHEDULE_BATCH_LOAD
from mimarsinan.mapping.support.overlap import SCHEDULE_OVERLAP, Transfer, stated_overlap

from unit.certification.program_check.test_barrier_interval_forms import SLOTS, _block, _check, _failed
from unit.chip_simulation.value_run.integer_programs import integer_inputs
from unit.mapping.pipelined_multiplexing import vehicles as V

BATCH = 6
BOTH = pytest.mark.parametrize("b", [None, 3])


@functools.lru_cache(maxsize=None)
def _built(count: int, b, write=512, transfer=200):
    keys = dict(layer_replication=True, products_per_barrier=3, group_serves_batch=True,
                unshared_layers_share_passes=True, **SLOTS[b])
    program = V.build(_block().ir, V.cores(count), True, **keys)
    beside = {k: v for k, v in (("write_bytes_beside_pass", write), ("transfer_bytes_beside_pass", transfer)) if v}
    return state_overlap(program, {**keys, **beside, "cores": V.cores(count), "weight_bits": 4, "activation_bits": 4,
                                   "inference_batch_K": BATCH, "carry_buffer_bytes": 1 << 16})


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
