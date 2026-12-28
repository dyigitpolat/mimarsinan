"""How an input on a grid with an offset reaches the cells. A signed drive applies the code minus the grid's zero code, so
a write error multiplies the value alone; the code drive applies the unsigned code, so an error also multiplies the
offset. The digital side adds the zero code's share from the stored codes, and ideal arrays cannot tell the two apart."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mimarsinan.chip_simulation.array_run import ArrayExecutor, ArrayProgramError, Converter, flatten_program
from mimarsinan.chip_simulation.array_run.draws import WriteErrors
from mimarsinan.mapping.platform.cell_error import declared_cell_error

from . import programs as P
from unit.mapping.pipelined_multiplexing import vehicles as V

CHIPS = {name: declared_cell_error({"cell_error": {"description": name}}) for name in ("neurram", "hermes_64")}
LAW = CHIPS["neurram"]
#: Value 0 on a whole code, and between two codes as a trained input range leaves it.
WHOLE, BETWEEN = 9.0, 9.54
FIRST = ("layer", 0)


@pytest.fixture(scope="module", params=(WHOLE, BETWEEN))
def signed(request, tmp_path_factory):
    return P.signed_network(tmp_path_factory.mktemp("state"), request.param)


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    return P.signed_network(tmp_path_factory.mktemp("state"), WHOLE)


def _others(mapping) -> frozenset:
    return frozenset(t.layer for t in flatten_program(mapping).tiles) - {FIRST}


@pytest.mark.parametrize("name", sorted(P.PLANS))
def test_on_ideal_arrays_both_drives_equal_the_value_executor(signed, name):
    mapping, x = P.plan(signed, name), P.inputs(signed)
    assert flatten_program(mapping).reads_offset_inputs()
    want = V.value(mapping, x)
    for drive in ("signed", "code"):
        assert torch.equal(P.outputs(mapping, x, input_drive=drive), want), drive


@pytest.mark.parametrize("chip", sorted(CHIPS))
@pytest.mark.parametrize("name, idle", [("one copy, few cores", "excluded"), ("unrolled, one pass", "counted")])
def test_the_error_does_not_multiply_the_offset(whole, chip, name, idle):
    """An image of zeros drives no row of the first layer: its error adds nothing. By their codes, the rows drive the
    offset into every erroneous cell."""
    mapping = P.plan(whole, name)
    x = torch.zeros((2, 3, 8, 8), dtype=torch.float64)
    want, run = V.value(mapping, x), dict(error=CHIPS[chip], exact_layers=_others(mapping), idle_cells=idle)
    assert torch.equal(P.outputs(mapping, x, **run), want)
    assert not torch.equal(P.outputs(mapping, x, **run, input_drive="code"), want)
    ones = P.inputs(whole, 2)
    assert not torch.equal(P.outputs(mapping, ones, **run), V.value(mapping, ones))


@pytest.mark.parametrize("drive", ("signed", "code"))
def test_a_disturbed_sum_is_the_one_the_drive_states(signed, drive, monkeypatch):
    """The first layer's sums computed again read by read, straight from the definition: the error of a cell times the
    driven integer, one rounding per core, the zero code's share from the stored codes, then the stamped law."""
    from mimarsinan.chip_simulation.array_run.array_executor import _SlotRun

    held, outputs = [], _SlotRun._outputs
    monkeypatch.setattr(_SlotRun, "_outputs", lambda self, codes, *a: held.append(codes.clone()) or outputs(self, codes, *a))
    executor = ArrayExecutor(P.plan(signed, "one copy, few cores"), device="cpu", error=LAW, input_drive=drive)
    executor.run(P.inputs(signed, 3), deployment=5)
    program, codes = executor.programs[0], held[0].numpy()
    errors, seen = WriteErrors(program, LAW, device=torch.device("cpu")), 0
    away = lambda v: np.sign(v) * np.floor(np.abs(v) + 0.5)  # noqa: E731
    for read in program.reads:
        tile = program.tiles[read.tile]
        if tile.layer != FIRST:
            continue
        stored = program.blocks[tile.block].astype(np.float64)
        error = errors.of_tile(read.tile, torch.as_tensor(program.blocks[tile.block]), deployment=5, batch=0).numpy()
        step, offset = program.columns.grid_of(read.inputs)
        zero = np.array([0.0 if c == 0 or drive == "code" else float(round(o / s))
                         for c, s, o in zip(read.inputs, step, offset)])
        sums = away((codes[read.inputs].T - zero) @ (stored + error)) + zero @ stored
        out = np.clip(away((sums * read.law.m0 + read.law.bias) / 2.0 ** read.law.shift), read.law.lo, read.law.hi)
        assert np.array_equal(codes[read.outputs: read.outputs + len(tile.columns)].T, out)
        seen += 1
    assert seen


def test_equal_draws_give_equal_outputs_on_plans_with_equal_copies(signed):
    x = P.inputs(signed, 3)
    few, piped = (P.outputs(P.plan(signed, name), x, error=LAW, draws="kernel", deployment=2)
                  for name in ("one copy, few cores", "one copy, pipelined"))
    assert torch.equal(few, piped)


def test_a_network_without_an_offset_grid_ignores_the_drive():
    network = P.network()
    mapping, x = P.plan(network, "one copy, few cores"), P.inputs(network, 2)
    assert not flatten_program(mapping).reads_offset_inputs()
    assert torch.equal(P.outputs(mapping, x, error=LAW), P.outputs(mapping, x, error=LAW, input_drive="code"))


class TestTheDeclaration:
    def test_a_chip_declares_its_drive_and_the_executor_may_take_the_other(self, whole):
        mapping, x = P.plan(whole, "one copy, few cores"), P.inputs(whole, 2)
        assert [ArrayExecutor(mapping, device="cpu", error=law).input_drive for law in CHIPS.values()] == ["signed"] * 2
        assert ArrayExecutor(mapping, device="cpu").input_drive == "code"
        declared, signed, code = (P.outputs(mapping, x, error=LAW, input_drive=d) for d in (None, "signed", "code"))
        assert torch.equal(declared, signed) and not torch.equal(declared, code)

    def test_an_unknown_drive_is_refused(self, whole):
        with pytest.raises(ArrayProgramError, match="inputs are driven by one of"):
            ArrayExecutor(P.plan(whole, "one copy, few cores"), device="cpu", input_drive="ternary")

    def test_a_converter_serves_the_drive_it_was_calibrated_on(self, whole):
        mapping, x = P.plan(whole, "one copy, few cores"), P.inputs(whole, 4)
        ranges = {d: ArrayExecutor(mapping, device="cpu", input_drive=d).calibrate(x) for d in ("signed", "code")}
        assert ranges["signed"].largest[FIRST].max() < ranges["code"].largest[FIRST].max()
        ArrayExecutor(mapping, device="cpu", error=LAW, converter=Converter(6, ranges["signed"]))
        with pytest.raises(ArrayProgramError, match="calibrated on inputs driven by 'code'"):
            ArrayExecutor(mapping, device="cpu", error=LAW, converter=Converter(6, ranges["code"]))

    def test_a_law_with_a_narrower_converter_keeps_the_code_drive(self, tmp_path):
        """Its converter reads the sum of the codes, which a signed drive does not form."""
        network = P.signed_network(tmp_path, WHOLE, adc_bits=6)
        mapping, x = P.plan(network, "unrolled, one pass"), P.inputs(network, 2)
        assert torch.equal(P.outputs(mapping, x), V.value(mapping, x))
        with pytest.raises(ArrayProgramError, match="signed inputs would hand it another sum"):
            ArrayExecutor(mapping, device="cpu", input_drive="signed")
