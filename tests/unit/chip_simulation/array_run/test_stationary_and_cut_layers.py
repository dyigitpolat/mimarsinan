"""Array runs of the two plan forms that the planner and the wide-layer cut add: layers that stay on fixed cores beside
layers that every batch writes again, and a layer cut along its outputs into parts that run in different passes. On
ideal arrays both equal the golden outputs. A draw belongs to a write: a stationary tile takes one per deployment and
the curve of cells that stay written, a rewritten tile one per batch and the rewritten curve."""

from __future__ import annotations

import pytest
import torch

from mimarsinan.chip_simulation.array_run import ArrayExecutor, flatten_program
from mimarsinan.chip_simulation.array_run.draws import KERNEL
from mimarsinan.chip_simulation.value_run.int64_golden import run_golden
from mimarsinan.mapping.platform.cell_error import declared_cell_error
from mimarsinan.mapping.support.period_census import SCHEDULE_RESIDENT_CORES

from unit.chip_simulation.value_run.integer_programs import integer_inputs
from unit.mapping.pipelined_multiplexing import vehicles as PV
from unit.mapping.wide_layers import vehicles as WV
from unit.mapping.wide_layers.test_programs import _chip

from . import programs as P

ONE_DAY = declared_cell_error({"cell_error": {"description": "neurram", "curve": "one_day"}})
AGED = declared_cell_error({"cell_error": {"description": "neurram", "curve": "one_day", "rewritten_curve": "fresh"}})
#: The lane block's layer 2 stays at three copies on one of nine cores; the other layers run in three groups in turn.
KEPT, CORES, ENDS = 2, 9, (0, 2)
COPIES = {"0": 8, "1": 3, str(KEPT): 3, "3": 16}
SLOTS = {"batch_pipeline_slots": 2, "carry_input_slots": 2}


@pytest.fixture(scope="module")
def network():
    return P.network()


@pytest.fixture(scope="module")
def plans(network):
    def build(stationary, **keys):
        allotment = {"allocation": "group", "copies": COPIES, **({"stationary": [KEPT]} if stationary else {})}
        return PV.build(network.ir, PV.cores(CORES), True, layer_replication=True, layer_copies=allotment,
                        wavefront_group_ends=ENDS, **keys)
    return {"stationary": build(True), "slots": build(True, **SLOTS), "reload": build(False)}


def _golden(mapping, x) -> torch.Tensor:
    codes, steps = run_golden(mapping, x)
    return torch.as_tensor(codes * steps)


def _regions(mapping) -> tuple:
    """(stationary, rewritten) written tiles of a plan, counted from the packed program alone: every pass's tiles by the
    core of the loading pass they lie on (a loading pass may load a core that only later passes use), on the cores that
    loading pass pins, and on its others."""
    kept, again = set(), set()
    head, pins = -1, frozenset()
    for index, stage in enumerate(mapping.stages):
        if stage.kind != "neural":
            continue
        resident = bool(stage.schedule_weights_resident)
        if not resident:
            head, pins = index, frozenset(getattr(stage, SCHEDULE_RESIDENT_CORES, None) or ())
        ordinals = getattr(stage, "schedule_core_ordinals", None) if resident else None
        for i, placements in enumerate(stage.hard_core_mapping.soft_core_placements_per_hard_core):
            core = i if ordinals is None else int(ordinals[i])
            (kept if core in pins else again).update(
                (head, core, int(p["axon_offset"]), int(p["neuron_offset"])) for p in placements)
    return kept, again


class TestLayersThatStay:
    @pytest.mark.parametrize("name", ["stationary", "slots", "reload"])
    def test_on_ideal_arrays_the_outputs_are_the_golden_ones(self, network, plans, name):
        x = P.inputs(network, 6)
        want = _golden(network.identity().hybrid_mapping, x)
        assert torch.equal(P.outputs(plans[name], x), want)
        assert torch.equal(P.outputs(plans[name], x, batch=2, chunk=1), want)

    @pytest.mark.parametrize("name", ["stationary", "slots"])
    def test_a_stationary_tile_is_drawn_once_per_deployment_and_a_rewritten_one_once_per_batch(self, network, plans,
                                                                                               name):
        """Three batches of two images in two deployments; the written tiles come from the packed program alone."""
        kept, again = _regions(plans[name])
        executor = ArrayExecutor(plans[name], device="cpu", error=AGED)
        for deployment in (0, 1):
            executor.run(P.inputs(network, 6), deployment=deployment, batch=2)
        writes = set().union(*(run.errors.writes for run in executor._runs))
        assert kept and again and {t.layer for t in executor.programs[0].tiles if t.stationary} == {("layer", KEPT)}
        assert writes == {(d, 0, event) for d in (0, 1) for event in kept} | {
            (d, batch, event) for d in (0, 1) for batch in range(3) for event in again}

    def test_only_the_stationary_layer_keeps_its_errors_from_batch_to_batch(self, network, plans):
        """Equal images in two batches, errors in layer 2 alone: the plan that keeps it repeats its outputs, the plan
        that reloads it does not."""
        x = P.inputs(network, 2)
        twice = torch.cat([x, x])
        for name, repeats in (("stationary", True), ("slots", True), ("reload", False)):
            others = {t.layer for t in flatten_program(plans[name], input_slot=0 if name == "slots" else None).tiles
                      } - {("layer", KEPT)}
            out = P.outputs(plans[name], twice, error=ONE_DAY, batch=2, exact_layers=others)
            assert torch.equal(out[:2], out[2:]) == repeats, name
            assert not torch.equal(out[:2], P.outputs(plans[name], x)), name

    def test_the_two_curves_reach_the_tiles_they_name(self, network, plans):
        """With the fresh curve declared for rewritten cells, only those errors change."""
        x, layer = P.inputs(network, 2), ("layer", KEPT)
        layers = {t.layer for t in flatten_program(plans["stationary"]).tiles}
        run = lambda law, exact: P.outputs(plans["stationary"], x, error=law, exact_layers=exact)  # noqa: E731
        assert torch.equal(run(ONE_DAY, layers - {layer}), run(AGED, layers - {layer}))
        assert not torch.equal(run(ONE_DAY, {layer}), run(AGED, {layer}))
        reloaded = lambda law: P.outputs(plans["reload"], x, error=law, exact_layers=layers - {layer})  # noqa: E731
        assert not torch.equal(reloaded(ONE_DAY), reloaded(AGED))


@pytest.fixture(scope="module")
def whole():
    """The same network on a chip that holds a copy per position of every kernel, whole, in one pass."""
    chip = {**WV.platform(("L", "E"), count=4096, axons=WV.SMALL["axons"], neurons=WV.SMALL["neurons"]),
            "allow_scheduling": False}
    return WV.program(chip), WV.build(chip)


CUT = ("copy_per_position", "shared_kernels", "shared_passes", "batch_of_two")


class TestACutLayer:
    @pytest.mark.parametrize("plan", CUT)
    def test_on_ideal_arrays_the_outputs_are_the_golden_ones(self, whole, plan):
        program, reference = whole
        x = integer_inputs(program, 4).double()
        assert torch.equal(P.outputs(WV.build(_chip(plan)), x), _golden(reference, x))

    @pytest.mark.parametrize("plan", CUT)
    def test_every_written_part_is_drawn_once_per_batch(self, whole, plan):
        mapping = WV.build(_chip(plan))
        kept, again = _regions(mapping)
        executor = ArrayExecutor(mapping, device="cpu", error=AGED)
        executor.run(integer_inputs(whole[0], 4).double(), batch=2)
        assert not kept and all(program.writing_passes for program in executor.programs)
        assert set().union(*(run.errors.writes for run in executor._runs)) == {
            (0, batch, event) for batch in range(2) for event in again}

    def test_its_parts_hold_disjoint_columns_of_one_kernel(self, whole):
        """Shared kernels of 16 outputs on cores of 8: two parts of one layer, each written once (the classifier's ten
        outputs take a core of 8 and one of 2, as every linear layer's do)."""
        tiles: dict = {}
        for tile in flatten_program(WV.build(_chip("shared_kernels"))).tiles:
            tiles.setdefault(tile.layer, []).append(tuple(tile.columns.tolist()))
        cut = [sorted(held) for held in tiles.values() if len(held) > 1]
        whole_, classes = [tuple(range(8)), tuple(range(8, 16))], [tuple(range(8)), (8, 9)]
        assert cut.count(whole_) >= 2 and cut.count(classes) == 1 and all(held in (whole_, classes) for held in cut)

    def test_equal_errors_per_kernel_cell_give_the_outputs_of_the_whole_layer(self, whole):
        """The cut changes no output under write errors either: keyed by kernel cell, a copy per position holds the
        errors of the layer that was never cut."""
        program, reference = whole
        x = integer_inputs(program, 3).double()
        noisy = P.outputs(WV.build(_chip("copy_per_position")), x, error=ONE_DAY, draws=KERNEL)
        assert torch.equal(noisy, P.outputs(reference, x, error=ONE_DAY, draws=KERNEL))
        assert not torch.equal(noisy, P.outputs(reference, x))
