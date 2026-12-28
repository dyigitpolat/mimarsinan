"""A draw belongs to a write: a tile that stays on the chip over many passes keeps one draw, and a batch draws again
exactly what it writes again."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mimarsinan.chip_simulation.array_run import ArrayExecutor, Converter, flatten_program
from mimarsinan.chip_simulation.array_run.draws import WriteErrors
from mimarsinan.mapping.platform.cell_error import declared_cell_error

from . import programs as P

LAW = declared_cell_error({"cell_error": {"description": "neurram", "curve": "one_day"}})
AGED = declared_cell_error({"cell_error": {"description": "neurram", "curve": "one_day", "rewritten_curve": "fresh"}})
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def network():
    return P.network()


@pytest.fixture(scope="module")
def plans(network):
    return {name: P.plan(network, name) for name in P.PLANS}


@pytest.mark.parametrize("name", sorted(set(P.PLANS) - {"batch pipeline"}))
def test_one_batch_draws_every_written_tile_once(network, plans, name):
    """The written regions counted from the packed program alone, whatever the number of passes that read them."""
    executor = ArrayExecutor(plans[name], device="cpu", error=LAW)
    kernels, own = executor.programs[0].drawn_tiles()
    executor.run(P.inputs(network, 2))
    assert executor.drawn_writes == kernels + own and kernels == len(P.bank_regions(plans[name]))
    reads = len(executor.programs[0].reads)
    if name.startswith("one copy"):
        assert reads > 20 * (kernels + own) and executor.programs[0].passes >= 1


def test_a_batch_draws_again_what_it_writes_again(network, plans):
    x = P.inputs(network, 4)
    for name, loads in (("one copy, pipelined", 2), ("unrolled, one pass", 1)):
        executor = ArrayExecutor(plans[name], device="cpu", error=LAW)
        assert bool(executor.programs[0].writing_passes) == (loads == 2)
        executor.run(x, batch=2)
        assert executor.drawn_writes == loads * sum(executor.programs[0].drawn_tiles())


def test_the_load_index_keys_the_draw_of_a_rewritten_tile_only(network, plans):
    """Equal images in two batches: a stationary program repeats its outputs, a rewriting one does not."""
    x = P.inputs(network, 2)
    twice = torch.cat([x, x])
    for name, repeats in (("unrolled, one pass", True), ("one copy, pipelined", False)):
        out = P.outputs(plans[name], twice, error=LAW, batch=2)
        assert torch.equal(out[:2], out[2:]) == repeats


def test_deployments_differ_and_a_deployment_repeats_whatever_the_chunk(network, plans):
    x, plan = P.inputs(network, 4), plans["one copy, pipelined"]
    first = P.outputs(plan, x, error=LAW, deployment=1)
    assert torch.equal(first, P.outputs(plan, x, error=LAW, deployment=1, chunk=1))
    assert not torch.equal(first, P.outputs(plan, x, error=LAW, deployment=2))
    assert not torch.equal(first, P.outputs(plan, x))


def test_one_key_gives_one_error_on_every_device(plans, monkeypatch):
    """The draw is made on the CPU and then moved: a device's own generator would give other errors for the same key."""
    program, own, drawn = flatten_program(plans["one copy, pipelined"]), torch.randn, []
    monkeypatch.setattr(torch, "randn", lambda *a, **k: drawn.append(own(*a, **k)) or drawn[-1])
    for device in (CPU, torch.device("meta")):  # a device without a generator of its own
        moved = WriteErrors(program, LAW, device=device)._normal((40, 9), "write", 1, 0, (0, 0, 0, 0))
        assert moved.device.type == device.type
    assert drawn[1].device == CPU and torch.equal(drawn[0], drawn[1])


def test_the_drawn_errors_have_the_stated_std_on_the_dyadic_grid(plans):
    program = flatten_program(plans["one copy, pipelined"])
    index = int(np.argmax([program.blocks[t.block].size for t in program.tiles]))
    codes = torch.as_tensor(program.blocks[program.tiles[index].block])
    errors = WriteErrors(program, LAW, device=CPU, fraction_bits=6)
    drawn = [errors.of_tile(index, codes, deployment=k, batch=0) for k in range(200)]
    drawn = torch.stack([d for d in drawn if d is not None])
    assert torch.equal(drawn * 64, torch.round(drawn * 64))
    std = LAW.std_of_codes(np.asarray(codes), program.layer_max[program.tiles[index].layer], rewritten=False)
    ratio = drawn.std(dim=0).numpy() / std
    assert abs(float(ratio.mean()) - 1) < 0.01 and abs(float(drawn.mean() / std.mean())) < 0.01


def test_rewritten_tiles_take_the_rewritten_curve(network, plans):
    x = P.inputs(network, 2)
    for name, same in (("unrolled, one pass", True), ("one copy, pipelined", False)):
        assert torch.equal(P.outputs(plans[name], x, error=LAW), P.outputs(plans[name], x, error=AGED)) == same


def test_exact_layers_hold_no_error_and_convert_exactly(network, plans):
    plan, x = plans["one copy, pipelined"], P.inputs(network, 2)
    layers = {t.layer for t in flatten_program(plan).tiles}
    want, converter = P.outputs(plan, x), Converter(2, ArrayExecutor(plan, device="cpu").calibrate(x))
    assert torch.equal(P.outputs(plan, x, error=LAW, converter=converter, exact_layers=layers), want)
    assert not torch.equal(P.outputs(plan, x, converter=converter), want)
