"""The static check on programs whose passes share barriers (``products_per_barrier``): the estimate counts the barriers
between intervals, so the check establishes what it assumes. No pass reads a node that a pass of its own interval
produces (H9 ``read_inside_interval``), only the first pass of an interval writes weights (H10
``write_inside_interval``), and an interval is a run of its segment's passes that every one of them states (H10
``barrier_order``). Each rule is bitten by a fault planted in a built program, with and without the batch pipeline."""

from __future__ import annotations

import copy
import functools

import pytest

from mimarsinan.certification.program_check import CheckDeclaration
from mimarsinan.certification.program_check.forms import base
from mimarsinan.certification.program_check.report import FAILED
from mimarsinan.mapping.support.barrier_intervals import SCHEDULE_BARRIER_INTERVAL, barrier_interval
from mimarsinan.mapping.support.schedule.pass_cut import COLLAPSE, VERBATIM

from unit.certification.program_check import programs as P
from unit.certification.program_check import unit_vehicles as UV
from unit.certification.program_check.test_slot_forms import _lif_chain
from unit.mapping.pipelined_multiplexing import vehicles as V
from unit.mapping.pipelined_multiplexing.test_layer_copies_programs import LIF_COPY_CORES
from unit.mapping.position_multiplexing import vehicles as W02

SLOTS = {None: {}, 3: {"batch_pipeline_slots": 3, "carry_input_slots": 3}}


@functools.lru_cache(maxsize=None)
def _block():
    return V.lane_program("block")


@functools.lru_cache(maxsize=None)
def _built(count: int, d: int, b):
    return V.build(_block().ir, V.cores(count), True, layer_replication=True, products_per_barrier=d, **SLOTS[b])


def _check(program, count: int):
    return P.run(program, _block().ir, UV.value_decl(V.cores(count)))


def _failed(report, condition: str, rule: str) -> None:
    result = report.results[condition]
    assert result.status == FAILED, (result.status, result.note)
    assert rule in {v.rule for v in result.violations}, [v.text() for v in result.violations]
    assert report.theorem1.startswith("failed") and condition in report.theorem1, report.theorem1


def test_the_stage_field_is_registered_with_its_readers():
    assert base.STAGE[SCHEDULE_BARRIER_INTERVAL] == ("H9", "H10")


@pytest.mark.parametrize("b", [None, 3])
@pytest.mark.parametrize("d", [2, 6])
@pytest.mark.parametrize("count", [8, 3])
def test_a_value_program_that_shares_barriers_is_established(count, d, b):
    program = _built(count, d, b)
    assert all(barrier_interval(s) is not None for s in V.neural(program))
    report = _check(program, count)
    assert report.established("theorem1"), (report.theorem1, report.failures_by_condition())
    assert "behind another's barrier" in report.results["H10"].note


@pytest.mark.parametrize("semantics", ["streamed_lif", "synchronized_ttfs", "cascaded_ttfs"])
def test_a_spiking_chain_that_shares_barriers_is_established(semantics):
    program = V.build(_lif_chain(), LIF_COPY_CORES, True, allow_coalescing=False, layer_replication=True,
                      products_per_barrier=3)
    decl = CheckDeclaration(semantics=semantics, window=W02.T,
                            pass_transfer=VERBATIM if semantics == "streamed_lif" else COLLAPSE,
                            core_types=tuple(dict(c) for c in LIF_COPY_CORES))
    report = P.run(program, _lif_chain(), decl)
    assert report.established("theorem1"), (report.theorem1, report.failures_by_condition())


def _without_a_barrier(program, reads: bool):
    """``program`` with one barrier taken out: the passes from an interval's first pass on state one number less. With
    ``reads`` the interval reads the one before it on the same load, else its first pass writes weights."""
    bad = copy.deepcopy(program)
    neural = V.neural(bad)
    for index, stage in enumerate(neural[1:], start=1):
        before = neural[index - 1]
        same = stage.schedule_segment_index == before.schedule_segment_index
        if not same or barrier_interval(stage) == barrier_interval(before):
            continue
        if bool(stage.schedule_weights_resident) is not reads:
            continue
        for later in neural[index:]:
            if later.schedule_segment_index == stage.schedule_segment_index:
                setattr(later, SCHEDULE_BARRIER_INTERVAL, barrier_interval(later) - 1)
        return bad
    raise AssertionError("the program holds no such barrier")


@pytest.mark.parametrize("b", [None, 3])
def test_a_pass_that_reads_a_value_of_its_own_interval(b):
    _failed(_check(_without_a_barrier(_built(8, 2, b), reads=True), 8), "H9", "read_inside_interval")


@pytest.mark.parametrize("b", [None, 3])
def test_a_pass_that_writes_weights_inside_an_interval(b):
    _failed(_check(_without_a_barrier(_built(3, 2, b), reads=False), 3), "H10", "write_inside_interval")


def test_a_resident_pass_of_an_interval_marked_as_a_load():
    bad = copy.deepcopy(_built(8, 6, None))
    neural = V.neural(bad)
    stage = next(s for a, s in zip(neural, neural[1:]) if barrier_interval(a) == barrier_interval(s)
                 and a.schedule_segment_index == s.schedule_segment_index)
    stage.schedule_weights_resident = False
    _failed(_check(bad, 8), "H10", "write_inside_interval")


@pytest.mark.parametrize("value", [None, 0], ids=["unstated", "an earlier interval again"])
def test_a_pass_whose_interval_is_no_run_of_passes(value):
    bad = copy.deepcopy(_built(8, 2, None))
    last = [s for s in V.neural(bad) if barrier_interval(s) > 1][-1]
    setattr(last, SCHEDULE_BARRIER_INTERVAL, value)
    _failed(_check(bad, 8), "H10", "barrier_order")


def test_two_stages_of_one_pass_that_state_different_intervals():
    bad = copy.deepcopy(_built(8, 2, 3))
    neural = V.neural(bad)
    stage = next(s for a, s in zip(neural, neural[1:]) if a.schedule_pass_index == s.schedule_pass_index
                 and a.schedule_segment_index == s.schedule_segment_index)
    setattr(stage, SCHEDULE_BARRIER_INTERVAL, barrier_interval(stage) + 1)
    _failed(_check(bad, 8), "H10", "barrier_order")
