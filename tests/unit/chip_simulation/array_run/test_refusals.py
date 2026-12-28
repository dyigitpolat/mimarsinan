"""Programs and readings the array executor does not run are refused by name, and other program forms run exactly."""

from __future__ import annotations

import copy

import pytest
import torch

from mimarsinan.chip_simulation.array_run import (
    ArrayExecutor, ArrayProgramError, Converter, ConverterRanges, OffGridSumError, flatten_program)
from mimarsinan.mapping.platform.cell_error import declared_cell_error

from . import programs as P
from unit.chip_simulation.value_run import integer_programs as I
from unit.chip_simulation.value_run.operand_programs import attention_program
from unit.mapping.pipelined_multiplexing import vehicles as V
from unit.mapping.position_multiplexing import vehicles as W02

LAW = declared_cell_error({"cell_error": {"description": "neurram"}})


@pytest.fixture(scope="module")
def network():
    return P.network()


@pytest.fixture(scope="module")
def plan(network):
    return P.plan(network, "one copy, pipelined")


class TestOtherForms:
    def test_a_pruned_network_with_bias_rows_and_host_ops(self):
        program = I.build_integer_program(I.lenet5(), (1, 28, 28), num_classes=10, prune={0: [1], 1: [0, 3]})
        x = I.integer_inputs(program, 4).double()
        for mapping in (program.identity().hybrid_mapping,
                        program.packed_mapping(axons=128, neurons=64, count=4096, coalescing=True)):
            assert torch.equal(P.outputs(mapping, x), V.value(mapping, x))

    def test_a_residual_network_whose_adds_run_on_the_host(self):
        program = W02.integer_resnet()
        mapping, x = program.identity().hybrid_mapping, I.integer_inputs(program, 3).double()
        assert torch.equal(P.outputs(mapping, x), V.value(mapping, x))


def test_a_pool_the_chip_computes_is_a_reduction_layer():
    """A pool on the chip's own lane stores ones: a layer of its own, in the outputs of the value executor."""
    from unit.mapping.pool_lane_multiplexing import vehicles as VP

    platform = VP.chip(("L", "E", "P"), axons=256, neurons=64, passes=VP.PASSES, coalescing=True, hardware_bias=True)
    program = VP.program("residual", ("L", "E", "P"), platform)
    mapping, x = VP.build(program, platform), I.integer_inputs(program, 3).double()
    flat = flatten_program(mapping)
    pool = flat.reduction_layers()
    assert pool and all(set(flat.blocks[t.block].flatten().tolist()) <= {0, 1} for t in flat.tiles if t.layer in pool)
    assert torch.equal(P.outputs(mapping, x), V.value(mapping, x))


class TestRefusals:
    def test_bias_rows_under_a_write_error(self):
        program = I.build_integer_program(I.mlp(), (8,), num_classes=4)
        mapping = program.identity().hybrid_mapping
        x = I.integer_inputs(program, 2).double()
        with pytest.raises(ArrayProgramError, match="bias in always-on rows"):
            P.outputs(mapping, x, error=LAW)
        layers = {t.layer for t in flatten_program(mapping).tiles}
        assert torch.equal(P.outputs(mapping, x, error=LAW, exact_layers=layers), V.value(mapping, x))

    def test_operand_banks(self):
        program = attention_program()
        with pytest.raises(ArrayProgramError, match="operand banks"):
            ArrayExecutor(program.identity().hybrid_mapping, device="cpu")

    def test_a_program_without_integer_laws(self, plan):
        lost = copy.deepcopy(plan)
        core = next(c for s in V.neural(lost) for c, ps in zip(
            s.hard_core_mapping.cores, s.hard_core_mapping.soft_core_placements_per_hard_core) if ps)
        del core.readout_law
        with pytest.raises(ArrayProgramError, match="without an integer readout law"):
            flatten_program(lost)

    def test_a_resident_pass_that_reads_other_weights(self, plan):
        """The seeded fault: one resident core's payload differs from what its loading pass wrote."""
        wrong = copy.deepcopy(plan)
        core = next(c for s in V.neural(wrong) if s.schedule_weights_resident for c in s.hard_core_mapping.cores)
        block = core.matrix_placements[0]
        block.source = block.materialize().copy()
        block.keep_rows = block.keep_cols = None
        block.source[0, 0] += 1
        with pytest.raises(ArrayProgramError, match="other weights than its loading pass wrote"):
            flatten_program(wrong)

    def test_a_producer_on_another_grid(self, plan):
        wrong = copy.deepcopy(plan)
        core = next(c for s in V.neural(wrong) for c, ps in zip(
            s.hard_core_mapping.cores, s.hard_core_mapping.soft_core_placements_per_hard_core)
            if ps and getattr(c, "boundary_grid", None) is None)
        core.readout_law = copy.copy(core.readout_law)
        object.__setattr__(core.readout_law, "input_step", core.readout_law.input_step * 2)
        with pytest.raises(ArrayProgramError, match="another grid"):
            flatten_program(wrong)

    def test_a_conversion_across_two_cores(self, network):
        short = V.build(network.ir, V.cores(12, axons=64), True)
        with pytest.raises(ArrayProgramError, match="span two physical cores"):
            ArrayExecutor(short, device="cpu", rows_per_conversion=48)

    def test_converter_ranges_of_another_plan_shape(self, plan):
        with pytest.raises(ArrayProgramError, match="calibrated for other conversion groups"):
            ArrayExecutor(plan, device="cpu", converter=Converter(6, ConverterRanges(None, {})), rows_per_conversion=64)
        with pytest.raises(ArrayProgramError, match="hold no range for layer"):
            ArrayExecutor(plan, device="cpu", converter=Converter(6, ConverterRanges(None, {})))

    def test_unknown_draw_keys_and_a_noisy_calibration(self, plan):
        with pytest.raises(ArrayProgramError, match="draws are keyed by"):
            ArrayExecutor(plan, device="cpu", error=LAW, draws="pass")
        with pytest.raises(ArrayProgramError, match="ideal arrays"):
            ArrayExecutor(plan, device="cpu", error=LAW).calibrate(torch.zeros(1, 3, 8, 8))


class TestAFaultOfTheDevice:
    """One sum of one product moved, as a fault of a card moves it."""

    @staticmethod
    def _seed(monkeypatch, amount):
        own, calls = torch.bmm, []

        def bmm(a, b):
            out = own(a, b)
            calls.append(len(calls))
            if calls[-1] == 4:
                out[0, 0, 0] += amount
            return out

        monkeypatch.setattr(torch, "bmm", bmm)

    @pytest.mark.parametrize("error,amount", [(LAW, 0.003), (None, 0.25), (LAW, float("nan")), (None, float("inf"))])
    def test_a_sum_beside_the_grid_stops_the_run_by_name(self, network, plan, monkeypatch, error, amount):
        self._seed(monkeypatch, amount)
        with pytest.raises(OffGridSumError, match="1 partial sums computed on cpu .*beside the grid"):
            P.outputs(plan, P.inputs(network, 2), error=error)

    def test_a_fault_of_whole_grid_steps_is_left_to_a_second_run(self, network, plan, monkeypatch):
        x = P.inputs(network, 2)
        want = P.outputs(plan, x, error=LAW)
        self._seed(monkeypatch, 0.0)
        assert torch.equal(P.outputs(plan, x, error=LAW), want)
        self._seed(monkeypatch, 2.0)
        P.outputs(plan, x, error=LAW)


def test_a_law_narrower_than_a_split_sum_is_refused_and_one_whole_fan_in_is_not():
    """A law whose own converter rounds the whole sum: refused where cores split the fan-in, exact where one core
    holds it."""
    from unit.certification.program_check.test_split_conversion_forms import SPLIT, WHOLE, _program

    program = _program(6)
    with pytest.raises(ArrayProgramError, match="converts a split fan-in once"):
        ArrayExecutor(V.build(program.ir, SPLIT, None), device="cpu")
    whole, x = V.build(program.ir, WHOLE, None), I.integer_inputs(program, 4).double()
    assert torch.equal(P.outputs(whole, x), V.value(whole, x))
