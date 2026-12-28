"""Grouped convolutions on cores: declared, a grouped or depthwise convolution maps to dense tiles with zero blocks,
several groups per core. The converted network and its value program equal the native network, the multi-pass program
of a small chip equals its identity program at atol 0, both planes plan one program and the static check holds. A weight
in a zero block changes the outputs. Undeclared, the convolution stays the host op of its module."""

from __future__ import annotations

import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from mimarsinan.certification.program_check import CheckDeclaration
from mimarsinan.certification.program_check.check import check_deployment
from mimarsinan.certification.program_check.report import T1
from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.config_schema.registry.decision_classes import FUNCTION_BEARING
from mimarsinan.mapping.layout.layout_ir_mapping import LayoutIRMapping
from mimarsinan.mapping.mapping_utils import ComputeOpMapper, Conv2DPerceptronMapper
from mimarsinan.mapping.mappers.grouped_conv import (
    GroupedConvolutionError, dense_tile, group_tiles, grouped_source_scale, refuse_unmappable)
from mimarsinan.mapping.packing.hybrid_build_pool import build_identity_hybrid_mapping
from mimarsinan.mapping.platform.packaging_contract import MVM_PACKAGING, packaging_contract_for
from mimarsinan.mapping.support.wide_layers import WideLayerSplit
from mimarsinan.pipelining.core.deployment_plan import DeploymentPlan
from mimarsinan.torch_mapping.converter import convert_torch_model
from mimarsinan.torch_mapping.value_parity.value_program import identity_value_program

from unit.chip_simulation.value_run.integer_programs import assert_exact, integer_inputs
from unit.mapping.lanes.lane_planes import builder_plane, candidate_plane, ir_geometry
from unit.mapping.lanes.lane_programs import build_lane_program, lane_platform
from unit.mapping.wide_layers import vehicles as W

ON_CORES = replace(MVM_PACKAGING, grouped_convolutions=True)
SHAPE, KEY = (3, 6, 6), "grouped_convolutions_on_cores"


class Grouped(nn.Module):
    """A convolution, one of four groups with batch normalization, a depthwise one without bias, a pointwise one."""

    def __init__(self, padding_mode="zeros"):
        super().__init__()
        self.stem, self.act0 = nn.Conv2d(3, 8, 3, padding=1), nn.ReLU()
        self.grouped = nn.Conv2d(8, 16, 3, padding=1, groups=4, padding_mode=padding_mode)
        self.bn, self.act1 = nn.BatchNorm2d(16), nn.ReLU()
        self.depthwise = nn.Conv2d(16, 16, 3, padding=1, stride=2, groups=16, bias=False)
        self.pointwise, self.act2 = nn.Conv2d(16, 4, 1), nn.ReLU()
        self.head = nn.Linear(4 * 3 * 3, 10)

    def forward(self, x):
        y = self.act1(self.bn(self.grouped(self.act0(self.stem(x)))))
        return self.head(torch.flatten(self.act2(self.pointwise(self.depthwise(y))), 1))


class Grouped1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv, self.act, self.head = nn.Conv1d(4, 8, 3, padding=2, groups=2), nn.ReLU(), nn.Linear(8 * 9, 5)

    def forward(self, x):
        return self.head(torch.flatten(self.act(self.conv(x)), 1))


def _native(factory):
    torch.manual_seed(3)
    return factory().double().eval()


def _host_convolutions(flow):
    return [m for m in flow.get_mapper_repr().execution_order()
            if isinstance(m, ComputeOpMapper) and isinstance(m.module, (nn.Conv1d, nn.Conv2d))]


class TestConversion:
    @pytest.mark.parametrize("factory, shape", [(Grouped, SHAPE), (Grouped1d, (4, 7))])
    def test_the_converted_network_and_its_value_program_equal_the_native_one(self, factory, shape):
        native = _native(factory)
        flow = convert_torch_model(copy.deepcopy(native), shape, 10, packaging=ON_CORES).eval()
        assert _host_convolutions(flow) == []
        x = torch.randn(3, *shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            want = native(x)
            assert float((flow(x).reshape(want.shape) - want).abs().max()) <= 1e-12 * float(want.abs().max())
            got = identity_value_program(flow)(x)
        assert float((got.reshape(want.shape) - want).abs().max()) <= 1e-12 * float(want.abs().max())

    def test_undeclared_it_stays_the_host_op_of_its_module(self):
        flow = convert_torch_model(_native(Grouped), SHAPE, 10, packaging=MVM_PACKAGING)
        assert [m.module.groups for m in _host_convolutions(flow)] == [4, 16]

    def test_a_padding_the_patch_gather_cannot_express_stays_on_the_host(self):
        flow = convert_torch_model(_native(lambda: Grouped("reflect")), SHAPE, 10, packaging=ON_CORES)
        assert [m.module.groups for m in _host_convolutions(flow)] == [4]


def _mapper(cin, cout, groups, **kwargs):
    return Conv2DPerceptronMapper(None, cin, cout, 3, padding=1, use_batchnorm=False, groups=groups, **kwargs)


class TestTiles:
    @pytest.mark.parametrize("geometry, tiles", [
        (dict(max_axons=None, max_neurons=None), 1), (dict(max_axons=36, max_neurons=64, hardware_bias=True), 4),
        (dict(max_axons=36, max_neurons=64), 6), (dict(max_axons=256, max_neurons=2, hardware_bias=True), 8),
        (dict(max_axons=8, max_neurons=64, hardware_bias=True), 16)])
    def test_a_core_holds_as_many_groups_as_its_rows_and_outputs(self, geometry, tiles):
        """16 depthwise groups of 9 rows: by rows, by rows beside the bias row, by outputs, and one group at least."""
        found = group_tiles(_mapper(16, 16, 16), LayoutIRMapping(**geometry), has_bias=True, bias_rows=1)
        assert len(found) == tiles and [g for a, b in found for g in range(a, b)] == list(range(16))

    def test_the_tiles_are_the_dense_kernel_with_zero_blocks(self):
        conv = nn.Conv2d(6, 9, 3, groups=3, bias=False).double()
        tile = dense_tile(conv.weight.detach().reshape(9, -1), 0, 3, 3)
        x = torch.randn(2, 6, 3, 3, dtype=torch.float64)
        torch.testing.assert_close(x.reshape(2, -1) @ tile.T, conv(x).reshape(2, -1))
        assert float((tile != 0).double().mean()) == pytest.approx(1 / 3)

    def test_what_the_compact_kernel_cannot_state_is_refused_by_name(self):
        mapper = _mapper(4, 4, 2)
        with pytest.raises(GroupedConvolutionError, match="patch per group"):
            mapper.patch_gather((4, 6, 6))
        with pytest.raises(GroupedConvolutionError, match="one per channel"):
            grouped_source_scale(mapper, ["s"], {"s": torch.tensor([1.0, 2.0, 1.0, 1.0])})
        grouped_source_scale(mapper, ["s"], {"s": torch.full((4,), 0.5)})
        assert mapper.perceptron.per_input_scales.tolist() == [0.5] * 18
        mapper.perceptron.layer.register_buffer("prune_mask", torch.ones(4, 18, dtype=torch.bool))
        with pytest.raises(GroupedConvolutionError, match="pruning masks"):
            refuse_unmappable(mapper)


def _chip(count=3, axons=40, neurons=8, **keys):
    return W.platform(("L",), count=count, axons=axons, neurons=neurons, **keys)


def _program(chip):
    ir = ir_geometry(chip)
    cores = [{"max_axons": ir["max_axons"], "max_neurons": ir["max_neurons"], "count": 1, "has_bias": True}]
    return build_lane_program(_native(Grouped).float(), SHAPE, num_classes=10,
                              platform=lane_platform(("L",), cores=cores), max_axons=ir["max_axons"],
                              max_neurons=ir["max_neurons"], hardware_bias=True, allow_coalescing=True,
                              wide_layers=WideLayerSplit.of(chip), packaging=ON_CORES)


@pytest.fixture(scope="module")
def program():
    return _program(_chip())


class TestPrograms:
    def test_a_core_reads_only_the_channels_of_its_groups(self, program):
        depthwise = [c for c in program.ir.get_neural_cores() if c.name.startswith("depthwise")]
        assert len(depthwise) == 9 * 4 and {c.get_input_count() for c in depthwise} == {36}
        assert {tuple(c.perceptron_output_slice) for c in depthwise} == {(0, 4), (4, 8), (8, 12), (12, 16)}
        blocks = program.ir.weight_banks[depthwise[0].weight_bank_id].core_matrix
        assert all(np.count_nonzero(blocks[:, j]) <= 9 for j in range(4))

    @pytest.mark.parametrize("keys", [{}, {"position_multiplexing": True},
                                      {"position_multiplexing": True, "pipelined_multiplexing": True}])
    def test_the_multi_pass_program_is_exact_on_both_planes_and_checked(self, program, keys):
        chip = _chip(**keys)
        hybrid = W.build(chip, program)
        x = integer_inputs(program, 8)
        assert len(W.neural(hybrid)) > 3
        assert_exact(W.value(hybrid, x), W.value(program.identity().hybrid_mapping, x))
        candidate, builder = candidate_plane(program, chip, 10), builder_plane(program, chip)
        assert all(candidate[k] == builder[k] for k in ("segments", "host_ops", "specs", "passes", "tiles", "cells"))
        report = self._check(program, chip)
        assert report.established(T1), report.summary()

    @staticmethod
    def _check(program, chip):
        free = _program(_chip(axons=1 << 16, neurons=1 << 16))
        decl = CheckDeclaration(core_types=tuple(dict(c) for c in chip["cores"]), semantics="value_integer", window=1,
                                pass_transfer="collapse")
        return check_deployment(W.build(chip, program), ir_graph=program.ir, declaration=decl,
                                identity=build_identity_hybrid_mapping(ir_graph=program.ir), unbounded_ir=free.ir)

    def test_a_weight_in_a_zero_block_is_seen_by_the_outputs_and_by_the_check(self, program):
        chip, x = _chip(), integer_inputs(program, 8)
        want = W.value(program.identity().hybrid_mapping, x)
        broken = copy.deepcopy(program)
        core = next(c for c in broken.ir.get_neural_cores() if c.name.startswith("grouped"))
        bank = broken.ir.weight_banks[core.weight_bank_id]
        bank.core_matrix = np.array(bank.core_matrix)
        zero = np.argwhere(bank.core_matrix[:18, 4:8] == 0)
        bank.core_matrix[zero[:, 0], 4 + zero[:, 1]] = 7
        assert not torch.equal(W.value(W.build(chip, broken), x).reshape(want.shape), want)
        assert "ir-tiling" in self._check(broken, chip).failures_by_condition()

    def test_a_group_wider_than_the_chip_is_cut_along_its_outputs(self):
        """Groups of 4 outputs over 18 rows: two cores of 18 x 2 hold one, and a chip of one core runs it in two parts."""
        chip = _chip(count=2, axons=18, neurons=2, split=True)
        program = _program(chip)
        parts = {tuple(c.perceptron_output_slice) for c in program.ir.get_neural_cores() if c.name.startswith("grouped")}
        assert parts == {(s, s + 4) for s in range(0, 16, 4)}
        narrow = _chip(count=1, axons=18, neurons=2, split=True)
        cut = _program(narrow)
        assert {tuple(c.perceptron_output_slice) for c in cut.ir.get_neural_cores()
                if c.name.startswith("grouped")} == {(s, s + 2) for s in range(0, 16, 2)}


class TestTheKey:
    def test_it_is_function_bearing_and_off_by_default(self):
        entry = REGISTRY[KEY]
        assert str(entry.decision_class) == FUNCTION_BEARING and entry.domain == "value"
        assert entry.legal_values({}) == (False, True) and entry.legal_values({"pruning": True}) == (False,)

    def test_the_plan_gives_the_contract_that_every_conversion_reads(self):
        plan = DeploymentPlan.resolve({"core_semantics": "mvm", KEY: True})
        assert packaging_contract_for(plan) == ON_CORES
        assert packaging_contract_for(DeploymentPlan.resolve({"core_semantics": "mvm"})) is MVM_PACKAGING
        gridded = SimpleNamespace(is_mvm=True, activation_quantization=True, grouped_convolutions_on_cores=True)
        assert packaging_contract_for(gridded).grouped_convolutions and packaging_contract_for(gridded).boundary_is_gridded
