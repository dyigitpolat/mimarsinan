"""One weight copy for a token-wise linear layer whose fan-in is wider than a core (four layers over nine tokens on
32-row cores): with a shared kernel each layer loads once, whatever the core count, and the outputs equal the single
pass and the network at atol 0. Without the declaration every plan stays exact. A cell altered in a shared copy
changes the outputs of every token that reads it."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
from mimarsinan.mapping.weight_programming import weight_programming_report

from unit.chip_simulation.value_run.integer_programs import assert_exact, build_integer_program, integer_inputs

from . import vehicles as V

TOKENS, WIDTHS = 9, (40, 96, 40, 100, 12)
TILES = 3 + 2 + 4 + 1   # each layer's output tiles of at most 32 neurons


@pytest.fixture(scope="module")
def program():
    torch.manual_seed(5)
    layers = [m for a, b in zip(WIDTHS, WIDTHS[1:]) for m in (nn.Linear(a, b), nn.ReLU())][:-1]
    return build_integer_program(nn.Sequential(*layers), (TOKENS, WIDTHS[0]), num_classes=WIDTHS[-1], max_axons=32,
                                 max_neurons=32, allow_coalescing=True, hardware_bias=True)


@pytest.fixture(scope="module")
def reference(program):
    x = integer_inputs(program, 8)
    return x, _value(program.identity().hybrid_mapping, x)


def _value(hybrid, x):
    with torch.no_grad():
        return ValueHybridCoreFlow(hybrid, dtype=torch.float64, device="cpu")(x.double())


def _build(program, count, shared, **kwargs):
    cores = [{"max_axons": 32, "max_neurons": 32, "count": count, "has_bias": True}]
    return V.build(copy.deepcopy(program.ir), cores, shared, allow_coalescing=True, allow_neuron_splitting=True, **kwargs)


def _writing(hybrid):
    return sum(not s.schedule_weights_resident for s in V.neural(hybrid))


def test_every_tile_is_one_bank_read_by_every_token(program):
    cores = list(program.ir.get_neural_cores())
    assert len(program.ir.weight_banks) == TILES and len(cores) == TILES * TOKENS
    assert all(c.weight_bank_id is not None for c in cores)
    assert max(c.get_input_count() for c in cores) == 100 > 32


@pytest.mark.parametrize("pipelined", [None, True], ids=["in_turn", "shared_passes"])
@pytest.mark.parametrize("count", [16, 24, 200])
def test_one_copy_loads_each_layer_once_and_is_exact(program, reference, count, pipelined):
    x, want = reference
    hybrid = _build(program, count, True, pipelined_multiplexing=pipelined)
    report = weight_programming_report(hybrid)
    assert report.params_programmed == report.params_unique
    assert _writing(hybrid) == len(WIDTHS) - 1 and len(V.neural(hybrid)) == TOKENS * (len(WIDTHS) - 1)
    assert_exact(_value(hybrid, x), want)


@pytest.mark.parametrize("count", [16, 24, 200])
def test_undeclared_the_planner_stays_exact(program, reference, count):
    x, want = reference
    assert_exact(_value(_build(program, count, False), x), want)


def test_the_network_itself_gives_the_reference(program, reference):
    x, want = reference
    with torch.no_grad():
        assert_exact(program.nf()(x.double()).reshape(want.shape), want)


def test_both_planes_plan_the_same_passes(program):
    cores = [{"max_axons": 32, "max_neurons": 32, "count": 24, "has_bias": True}]
    flags = {"allow_coalescing": True, "allow_neuron_splitting": True}
    for shared in (False, True):
        frag = V.fragments(program.ir, cores, shared, **flags)
        built = V.neural(_build(program, 24, shared))
        assert [bool(p.resident) for p in frag.pass_programs] == [bool(s.schedule_weights_resident) for s in built]


def test_a_changed_cell_of_the_shared_copy_changes_the_outputs(program, reference):
    x, want = reference
    hybrid = _build(program, 24, True)
    head = V.neural(hybrid)[-TOKENS]   # the last layer's one load, on which all nine tokens run
    assert not head.schedule_weights_resident
    core = head.hard_core_mapping.cores[0]
    placement = copy.copy(core.matrix_placements[0])
    placement.source = placement.source.copy()
    placement.source[:, 0] += 3
    core.matrix_placements[0] = placement
    got = _value(hybrid, x)
    assert (got != want).reshape(len(x), TOKENS, -1).any(dim=0).any(dim=1).all()
