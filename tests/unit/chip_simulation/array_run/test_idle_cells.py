"""Tiles read together on one core: the rows of each cross the columns of the others over unused cells. Both readings
of those cells are available, and a plan with one tile per core has none."""

from __future__ import annotations

import pytest
import torch

from mimarsinan.chip_simulation.array_run import ArrayExecutor, ArrayProgramError, flatten_program, tiles_read_together
from mimarsinan.mapping.platform.cell_error import declared_cell_error

from . import programs as P
from unit.mapping.pipelined_multiplexing import vehicles as V

LAW = declared_cell_error({"cell_error": {"description": "neurram"}})


@pytest.fixture(scope="module")
def network():
    return P.network()


@pytest.fixture(scope="module")
def plans(network):
    return {"shared cores": P.plan(network, "unrolled, one pass"),
            "one tile per core": V.build(network.ir, V.cores(4096, neurons=8), None, position_multiplexing=None,
                                         allow_scheduling=False)}


def test_the_plans_share_cores_as_named(plans):
    shared, alone = (tiles_read_together(flatten_program(plans[k])) for k in ("shared cores", "one tile per core"))
    assert shared.cores > 0 and shared.most_tiles > 1
    assert (alone.cores, alone.most_tiles) == (0, 1)


def test_both_readings(network, plans):
    x = P.inputs(network, 3)
    for name, equal in (("shared cores", False), ("one tile per core", True)):
        excluded, counted = (P.outputs(plans[name], x, error=LAW, idle_cells=k) for k in ("excluded", "counted"))
        assert torch.equal(excluded, counted) == equal, name


def test_idle_cells_of_an_ideal_array_add_nothing(network, plans):
    x = P.inputs(network, 3)
    assert torch.equal(P.outputs(plans["shared cores"], x, idle_cells="counted"), V.value(plans["shared cores"], x))


def test_readings_that_hold_no_meaning_are_refused(network, plans):
    plan = plans["shared cores"]
    with pytest.raises(ArrayProgramError, match="idle cells are one of"):
        ArrayExecutor(plan, device="cpu", idle_cells="ignored")
    with pytest.raises(ArrayProgramError, match="reads part of a core at a time"):
        ArrayExecutor(plan, device="cpu", idle_cells="counted", rows_per_conversion=64)
    executor = ArrayExecutor(plan, device="cpu", error=LAW, idle_cells="counted", draws="kernel")
    with pytest.raises(ArrayProgramError, match="belong to no kernel"):
        executor.run(P.inputs(network, 1))
