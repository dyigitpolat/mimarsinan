"""Coupled runs across plans: equal errors per kernel cell give equal outputs exactly where the plans share written
copies and conversion groups alike, and any other pair is refused by name."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mimarsinan.chip_simulation.array_run import (
    ArrayExecutor, Converter, PlanComparisonError, flatten_program, require_comparable, sharing_relation,
    written_copies,
)
from mimarsinan.chip_simulation.array_run.draws import WriteErrors
from mimarsinan.mapping.platform.cell_error import declared_cell_error

from . import programs as P
from unit.mapping.pipelined_multiplexing import vehicles as V

LAW = declared_cell_error({"cell_error": {"description": "hermes_64"}})
ONE_COPY = ("one copy, few cores", "one copy, pipelined", "one copy, loaded once")
UNROLLED = ("unrolled, one pass", "unrolled, many passes")


@pytest.fixture(scope="module")
def network():
    return P.network()


@pytest.fixture(scope="module")
def plans(network):
    built = {name: P.plan(network, name) for name in P.PLANS if name != "batch pipeline"}
    built["one copy, narrow cores"] = V.build(network.ir, V.cores(6, neurons=8), True)
    built["one copy, short cores"] = V.build(network.ir, V.cores(12, axons=64), True)
    return built


@pytest.fixture(scope="module")
def programs(plans):
    return {name: flatten_program(plan) for name, plan in plans.items()}


def _coupled(plan, x, **kwargs):
    return P.outputs(plan, x, error=LAW, draws="kernel", **kwargs)


@pytest.mark.parametrize("group", [ONE_COPY + ("one copy, narrow cores",), UNROLLED])
def test_plans_that_share_copies_alike_give_equal_outputs(network, plans, programs, group):
    x = P.inputs(network)
    want = _coupled(plans[group[0]], x, deployment=3)
    assert not torch.equal(want, P.outputs(plans[group[0]], x))
    passes = set()
    for name in group:
        require_comparable(programs[group[0]], programs[name])
        assert torch.equal(_coupled(plans[name], x, deployment=3), want), name
        passes.add(programs[name].passes)
    assert len(passes) > 1


def test_the_input_slots_of_a_batch_pipeline_read_the_same_writes(network, plans, programs):
    """Two inputs per run: each slot's program shares copies as the one-input plan, and the errors are one load's."""
    first, x = "one copy, pipelined", P.inputs(network, 5)
    executor = ArrayExecutor(P.plan(network, "batch pipeline"), device="cpu", error=LAW, draws="kernel")
    assert len(executor.programs) == 2
    for program in executor.programs:
        require_comparable(programs[first], program)
    assert torch.equal(executor.run(x), _coupled(plans[first], x))
    assert executor.drawn_writes == sum(executor.programs[0].drawn_tiles())


@pytest.mark.parametrize("other", UNROLLED + ("layer copies",))
def test_plans_with_other_written_copies_are_refused(network, plans, programs, other):
    first = programs["one copy, pipelined"]
    with pytest.raises(PlanComparisonError, match="share written copies differently"):
        require_comparable(first, programs[other])
    x = P.inputs(network)
    assert not torch.equal(_coupled(plans["one copy, pipelined"], x), _coupled(plans[other], x))


def test_the_written_copies_of_each_kind_of_plan(programs):
    def copies(name):
        return set(written_copies(sharing_relation(programs[name])[0]).values())

    assert copies("one copy, pipelined") == {(1, 1)}
    assert max(high for _, high in copies("layer copies")) > 1
    positions = {layer: len(np.unique([r for t in programs["unrolled, one pass"].tiles if t.layer == layer
                                       for r in t.readers])) for layer in programs["unrolled, one pass"].layer_max}
    relation = sharing_relation(programs["unrolled, one pass"])[0]
    assert {layer: s.copies[1] for layer, s in relation.items()} == positions


def test_cores_of_other_rows_regroup_the_conversions(network, plans, programs):
    """Cores of 64 and of 256 rows with a 4-bit converter: refused as they are, comparable and bit-equal once both
    convert 64 rows at a time."""
    first, short = "one copy, pipelined", "one copy, short cores"
    x, images = P.inputs(network), P.inputs(network, 16)

    def run(name, rows):
        ranges = ArrayExecutor(plans[name], device="cpu", rows_per_conversion=rows).calibrate(images)
        return _coupled(plans[name], x, converter=Converter(4, ranges))

    with pytest.raises(PlanComparisonError, match="into conversions differently"):
        require_comparable(programs[first], programs[short])
    assert not torch.equal(run(first, None), run(short, None))
    require_comparable(programs[first], programs[short], rows_per_conversion=64)
    assert torch.equal(run(first, 64), run(short, 64))


def test_a_layer_only_one_plan_stores_must_be_exact(programs):
    first, second = programs["one copy, pipelined"], programs["one copy, few cores"]
    layer = first.tiles[-1].layer
    lone = flatten_like(second, layer)
    with pytest.raises(PlanComparisonError, match="only one of the two plans stores"):
        require_comparable(first, lone)
    require_comparable(first, lone, exact_layers=frozenset({layer}))


def flatten_like(program, dropped):
    """``program`` without the tiles of one layer."""
    import dataclasses

    return dataclasses.replace(program, tiles=[t for t in program.tiles if t.layer != dropped],
                               layer_shape={k: v for k, v in program.layer_shape.items() if k != dropped})


class TestSeededFaults:
    """Each fault breaks the equality of the coupled run that the correct executor keeps."""

    @pytest.fixture()
    def pair(self, network, plans):
        x = P.inputs(network)
        return lambda: torch.equal(_coupled(plans["one copy, pipelined"], x), _coupled(plans["one copy, narrow cores"], x))

    def test_no_fault(self, pair):
        assert pair()

    def test_a_draw_keyed_by_the_tile_and_not_by_the_kernel_cell(self, pair, monkeypatch):
        monkeypatch.setattr(WriteErrors, "of_tile", _keyed_by_tile)
        assert not pair()

    def test_a_partial_sum_rounded_after_the_split_fan_in_is_added(self, network, plans, monkeypatch):
        """One converter for a split fan-in, the fault of the earlier probe: the partial sums are added unrounded."""
        from mimarsinan.chip_simulation.array_run import array_executor as A

        plan, x = plans["one copy, pipelined"], P.inputs(network)
        want = _coupled(plan, x)
        monkeypatch.setattr(A, "round_half_away", lambda v: v)
        assert not torch.equal(_coupled(plan, x), want)


def _keyed_by_tile(self, index, codes, *, deployment, batch):
    std = self._std_table(self.program.tiles[index])[codes.long() + int(self.program.layer_max[
        self.program.tiles[index].layer])]
    return self._rounded(self._normal(tuple(codes.shape), "tile", deployment, self.program.tiles[index].event), std)


def test_one_draw_per_pass_is_caught_by_the_draw_count(network, plans, monkeypatch):
    """The fault of the earlier probe: a stationary tile that takes a new error in every pass."""
    from mimarsinan.chip_simulation.array_run.program import flatten as F

    plan = plans["one copy, pipelined"]
    want = ArrayExecutor(plan, device="cpu").programs[0].drawn_tiles()
    original = F.StageLoad
    counter = iter(range(10 ** 9))
    monkeypatch.setattr(F._Flattener, "_tile", _tile_per_pass(F._Flattener._tile, counter))
    assert original and ArrayExecutor(plan, device="cpu").programs[0].drawn_tiles() != want


def _tile_per_pass(tile, counter):
    def faulty(self, placement, load, index, core):
        self._tiles.clear()
        next(counter)
        return tile(self, placement, load, index, core)
    return faulty


def test_calibrated_ranges_and_a_narrow_converter_agree_across_plans(network, plans):
    x, images = P.inputs(network), P.inputs(network, 16) * 2
    ranges = {name: ArrayExecutor(plans[name], device="cpu").calibrate(images) for name in ONE_COPY}
    first = ranges[ONE_COPY[0]]
    for name in ONE_COPY[1:]:
        assert set(first.largest) == set(ranges[name].largest)
        assert all(np.array_equal(first.largest[k], ranges[name].largest[k]) for k in first.largest)
    runs = {bits: [_coupled(plans[name], x, converter=Converter(bits, ranges[name])) for name in ONE_COPY]
            for bits in (4, 6)}
    for out in runs.values():
        assert all(torch.equal(out[0], o) for o in out[1:])
    assert not torch.equal(runs[4][0], runs[6][0])
