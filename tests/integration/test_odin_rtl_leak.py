"""The stock ODIN core with its leak enabled, against the golden model at every cycle.

A two-core network runs on the vendored RTL with the constant-step leak in every neuron word. The leak is one
time-reference event per step, behind the step's events, and it reaches a core only once that core's window has
started. Each of the two rules has a seeded fault here.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from integration.odin_rtl_harness import (
    ODIN_LAW,
    compare_cycle_counts,
    export_of,
    hard_core,
    mapping_of,
    require_simulator,
    timed,
    traces_for,
)

from mimarsinan.chip_simulation.membrane_leak import STEP_LEAK
from mimarsinan.chip_simulation.odin_rtl import cosim
from mimarsinan.chip_simulation.odin_rtl.stimulus import OP_AER, OP_TAG, Op, all_neuron_tref_event
from mimarsinan.code_generation.cpp_chip_model import SpikeSource
from mimarsinan.mapping.export.odin.layout import unpack_neuron_word
from mimarsinan.mapping.latency.chip import ChipLatency

pytestmark = [pytest.mark.slow, pytest.mark.integration]

AXONS, NEURONS, S = 12, 10, 5
LEAK_STEP = 3
LEAKING_LAW = replace(ODIN_LAW, membrane_leak=STEP_LEAK, membrane_leak_amount=LEAK_STEP)
#: Below every threshold, and above the leak: a neuron starts with charge that an early leak would take.
MEMBRANE_INIT = 9


def _mapping():
    rng = np.random.default_rng(11)
    producer = hard_core(
        rng.integers(-4, 8, size=(AXONS + 1, NEURONS)).astype(np.float64), threshold=17.0,
        sources=[SpikeSource(-2, i, is_input=True) for i in range(AXONS)] + [SpikeSource(-3, 0, is_always_on=True)])
    consumer = hard_core(
        rng.integers(-3, 8, size=(NEURONS, NEURONS)).astype(np.float64), threshold=23.0,
        sources=[SpikeSource(0, i) for i in range(NEURONS)])
    mapping = mapping_of([producer, consumer], [SpikeSource(1, i) for i in range(NEURONS)])
    return mapping, ChipLatency(mapping).calculate()


def _rasters():
    rng = np.random.default_rng(5)
    first = rng.integers(0, 2, size=(S, AXONS)).tolist()
    return [first, [list(row) for row in first], rng.integers(0, 2, size=(S, AXONS)).tolist()]


def _cosim(mapping, export, samples, label):
    with timed(label):
        return cosim.run_cosim(export, [list(sample.per_cycle) for sample in samples],
                         latencies=samples[0].trace.latencies)


@pytest.fixture(scope="module")
def leaking():
    require_simulator()
    mapping, chip_latency = _mapping()
    export = export_of(mapping, membrane_init=MEMBRANE_INIT, soma_law=LEAKING_LAW)
    samples = traces_for(mapping, _rasters(), simulation_length=S, membrane_init=MEMBRANE_INIT,
                         chip_latency=chip_latency, soma_law=LEAKING_LAW)
    return mapping, chip_latency, export, samples, _cosim(mapping, export, samples, "leak cosim")


def test_every_neuron_word_carries_the_leak(leaking):
    _m, _l, export, _s, _r = leaking
    for image in export.cores:
        words = [unpack_neuron_word(word) for word in image.neuron_words[:NEURONS]]
        assert {(w["leak_en"], w["leak_str"]) for w in words} == {(1, LEAK_STEP)}


def test_the_rtl_agrees_with_the_golden_model_at_every_cycle(leaking):
    _m, _l, _e, samples, result = leaking
    assert compare_cycle_counts(result, samples) == []
    assert result.capture.events


def test_the_leak_moves_counts_of_this_network(leaking):
    mapping, chip_latency, _e, samples, _r = leaking
    kept = traces_for(mapping, _rasters(), simulation_length=S, membrane_init=MEMBRANE_INIT,
                      chip_latency=chip_latency)
    assert any(a.trace.window_counts() != b.trace.window_counts() for a, b in zip(kept, samples))


def _is_time_reference(op):
    return op.code == OP_AER and op.args[1] == all_neuron_tref_event()


def _ahead_of_the_events(ops):
    """Each step's time references sent ahead of its events, as a leak before the comparison would run."""
    out, step = [], None
    for op in ops:
        if op.code == OP_TAG:
            step = len(out) + 1
        if _is_time_reference(op):
            out.insert(step, op)
        else:
            out.append(op)
    return out


def _before_the_window(ops):
    """The time reference of the first cycle sent to the second core too, whose window starts one cycle later."""
    first = next(i for i, op in enumerate(ops) if _is_time_reference(op))
    assert ops[first].args[0] == 0 and not _is_time_reference(ops[first + 1])
    return ops[:first + 1] + [Op(OP_AER, (1, all_neuron_tref_event()))] + ops[first + 1:]


@pytest.mark.parametrize("fault", [_ahead_of_the_events, _before_the_window])
def test_a_time_reference_out_of_place_is_caught(leaking, monkeypatch, fault):
    mapping, _l, export, samples, _r = leaking
    build = cosim.build_cosim_ops

    def faulty(*args, **kwargs):
        plan = build(*args, **kwargs)
        ops = tuple(fault(list(plan.ops)))
        assert ops != plan.ops
        return replace(plan, ops=ops)

    monkeypatch.setattr(cosim, "build_cosim_ops", faulty)
    result = _cosim(mapping, export, samples, f"leak cosim, {fault.__name__}")
    differences = compare_cycle_counts(result, samples)
    print(f"[odin-rtl] {fault.__name__}: {len(differences)} (sample, cycle, core) rows differ")
    assert differences
