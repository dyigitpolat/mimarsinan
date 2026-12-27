"""The leak in an ODIN export: the neuron words, the program's order of events, the manifest, and what is refused."""

from __future__ import annotations

from dataclasses import replace

import pytest

from integration.odin_rtl_harness import ODIN_LAW, export_of, hard_core, mapping_of, traces_for
from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK, STEP_LEAK
from mimarsinan.chip_simulation.odin_rtl.cosim import build_cosim_ops
from mimarsinan.chip_simulation.odin_rtl.stimulus import OP_AER, OP_TAG, OP_WAIT, all_neuron_tref_event
from mimarsinan.code_generation.cpp_chip_model import SpikeSource
from mimarsinan.mapping.export.odin.feasibility import KEY_LEAK, OdinFeasibilityError
from mimarsinan.mapping.export.odin.layout import unpack_neuron_word
from mimarsinan.mapping.export.odin.program import STAGE_BARRIER, STAGE_INJECT, STAGE_TREF, emit_program
from mimarsinan.mapping.export.odin_gen.spec import CoreSpec, CoreSpecError, require_generatable
from mimarsinan.mapping.latency.chip import ChipLatency

LEAKING = replace(ODIN_LAW, membrane_leak=STEP_LEAK, membrane_leak_amount=5)


def _mapping():
    producer = hard_core([[3, -2], [4, 6]], threshold=9.0,
                         sources=[SpikeSource(-2, i, is_input=True) for i in range(2)])
    consumer = hard_core([[5], [2]], threshold=6.0, sources=[SpikeSource(0, i) for i in range(2)])
    mapping = mapping_of([producer, consumer], [SpikeSource(1, 0)])
    ChipLatency(mapping).calculate()
    return mapping


def test_the_words_of_the_used_neurons_carry_it_and_the_manifest_names_it():
    export = export_of(_mapping(), soma_law=LEAKING)
    words = [unpack_neuron_word(word) for word in export.cores[0].neuron_words]
    assert [(w["leak_en"], w["leak_str"], w["neur_disable"]) for w in words[:3]] == [(1, 5, 0), (1, 5, 0), (0, 0, 1)]
    assert export.manifest["soma_law"]["membrane_leak"] == STEP_LEAK
    assert export.manifest["soma_law"]["membrane_leak_amount"] == 5


def test_an_export_without_a_leak_names_none():
    export = export_of(_mapping())
    assert all(unpack_neuron_word(w)["leak_en"] == 0 for c in export.cores for w in c.neuron_words)
    assert "membrane_leak" not in export.manifest["soma_law"]
    assert "leaks" not in str(emit_program(export.program))


def test_the_program_drains_the_step_before_it_leaks():
    def order(export):
        return [s["kind"] for s in export.program.stages if s["kind"] in (STAGE_INJECT, STAGE_TREF, STAGE_BARRIER)]

    assert order(export_of(_mapping())) == [STAGE_INJECT, STAGE_INJECT, STAGE_TREF, STAGE_BARRIER]
    assert order(export_of(_mapping(), soma_law=LEAKING)) == [
        STAGE_INJECT, STAGE_INJECT, STAGE_BARRIER, STAGE_TREF, STAGE_BARRIER]


def _time_references(law):
    """Per cycle, the cores a time reference reaches, and whether a wait comes between it and the step's events."""
    mapping = _mapping()
    sample = traces_for(mapping, [[[1, 1], [1, 0], [0, 1]]], simulation_length=3, soma_law=law)[0]
    ops = build_cosim_ops(export_of(mapping, soma_law=law), [list(sample.per_cycle)],
                          latencies=sample.trace.latencies).ops
    cycles, drained = [], True
    for op in ops:
        if op.code == OP_TAG:
            cycles.append([[], True])
        elif cycles and op.code == OP_WAIT:
            drained = True
        elif cycles and op.code == OP_AER and op.args[1] == all_neuron_tref_event():
            cycles[-1][0].append(op.args[0])
            cycles[-1][1] &= drained
        elif cycles and op.code == OP_AER:
            drained = False
    return cycles


def test_a_leak_reaches_a_core_only_once_its_window_has_started():
    leaking, plain = _time_references(LEAKING), _time_references(ODIN_LAW)
    assert [cores for cores, _ in plain] == [[0, 1]] * 4
    assert [cores for cores, _ in leaking] == [[0]] + [[0, 1]] * 3
    assert all(drained for _, drained in leaking) and not all(drained for _, drained in plain)


@pytest.mark.parametrize("form,amount", [(SHIFT_LEAK, 2), (STEP_LEAK, 128)])
def test_a_leak_the_neuron_word_cannot_hold_is_refused_by_key(form, amount):
    with pytest.raises(OdinFeasibilityError, match="constant step of at most 127") as refused:
        export_of(_mapping(), soma_law=replace(ODIN_LAW, membrane_leak=form, membrane_leak_amount=amount))
    assert refused.value.key == KEY_LEAK


def test_a_generated_core_refuses_a_leak():
    spec = CoreSpec.project({"max_axons": 16, "max_neurons": 16, "count": 1, "has_bias": False}, soma_law=LEAKING,
                            weight_bits=4, weight_sign_granularity="per_synapse")
    with pytest.raises(CoreSpecError, match="membrane_leak"):
        require_generatable(spec)
