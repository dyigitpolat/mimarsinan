"""The static check on programs whose loads each serve the whole batch (``group_serves_batch``): the estimate spreads a
load over the batch, so the check establishes what that order needs. A load is a run of passes that starts with a write
and numbers follow the passes (H10 ``load_order``), no other stage of it writes, so the next load starts after the last
input of the batch has used the one before it (H10 ``write_inside_load``), and no stage reads a value that its group
keeps in the shared buffer from before the other runs of the batch (H9 ``read_across_runs``). Each rule is bitten by a
fault planted in a built program, with and without the batch pipeline."""

from __future__ import annotations

import copy
import functools

import pytest

from mimarsinan.certification.program_check.forms import base
from mimarsinan.mapping.support.batch_order import SCHEDULE_BATCH_LOAD, batch_load
from mimarsinan.mapping.support.wavefront_stages import stage_groups

from unit.certification.program_check.test_barrier_interval_forms import SLOTS, _block, _check, _failed
from unit.mapping.pipelined_multiplexing import vehicles as V


@functools.lru_cache(maxsize=None)
def _built(count: int, b, d: int = 3):
    return V.build(_block().ir, V.cores(count), True, layer_replication=True, products_per_barrier=d,
                   group_serves_batch=True, unshared_layers_share_passes=True, **SLOTS[b])


def _state(stages, step: int):
    for stage in stages:
        setattr(stage, SCHEDULE_BATCH_LOAD, batch_load(stage) + step)


def test_the_stage_field_is_registered_with_its_readers():
    assert base.STAGE[SCHEDULE_BATCH_LOAD] == ("H9", "H10")


@pytest.mark.parametrize("b", [None, 3])
@pytest.mark.parametrize("count", [8, 3])
def test_a_program_whose_loads_serve_the_batch_is_established(count, b):
    program = _built(count, b)
    assert all(batch_load(s) is not None for s in V.neural(program))
    report = _check(program, count)
    assert report.established("theorem1"), (report.theorem1, report.failures_by_condition())


@pytest.mark.parametrize("b", [None, 3])
def test_a_load_that_starts_before_the_last_run_has_used_the_one_before_it(b):
    """Two loads in one turn: the second run computes the first load's passes on the second load's weights."""
    bad = copy.deepcopy(_built(3, b))
    neural = V.neural(bad)
    second = next(i for i, s in enumerate(neural) if batch_load(s) == 1)
    _state(neural[second:], -1)
    _failed(_check(bad, 3), "H10", "write_inside_load")


def test_a_resident_stage_of_a_load_that_writes():
    bad = copy.deepcopy(_built(3, None))
    stage = next(s for s in V.neural(bad) if s.schedule_weights_resident)
    stage.schedule_weights_resident = False
    _failed(_check(bad, 3), "H10", "write_inside_load")


def _split(program):
    """The last stages of the first group in a turn of their own: the other runs come between them and the values that
    the buffer holds for them."""
    bad = copy.deepcopy(program)
    groups = stage_groups(bad.stages)
    group = [i for i, s in enumerate(bad.stages) if s.kind == "neural" and groups[i] == groups[0]]
    made = {}
    for i in group:
        if any(made.get(int(s.node_id), i) < i for s in bad.stages[i].input_map) and i > group[0]:
            cut = i
        made.update({int(s.node_id): i for s in bad.stages[i].output_map})
    _state([s for i, s in enumerate(bad.stages) if s.kind == "neural" and i >= cut], 1)
    return bad


@pytest.mark.parametrize("b", [None, 3])
def test_a_stage_that_reads_the_buffer_after_the_other_runs(b):
    _failed(_check(_split(_built(8, b)), 8), "H9", "read_across_runs")


@pytest.mark.parametrize("b", [None, 3])
def test_a_load_that_starts_without_a_write(b):
    _failed(_check(_split(_built(8, b)), 8), "H10", "load_order")


@pytest.mark.parametrize("value", [None, 0, 9], ids=["unstated", "an earlier load again", "a load too many"])
def test_a_stage_outside_the_order_of_the_loads(value):
    bad = copy.deepcopy(_built(3, None))
    setattr(V.neural(bad)[-1], SCHEDULE_BATCH_LOAD, value)
    _failed(_check(bad, 3), "H10", "load_order")
