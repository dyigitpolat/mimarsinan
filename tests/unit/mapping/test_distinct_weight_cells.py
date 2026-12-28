"""The cells that hold a network's weights once (``crossbar_utilization.distinct_weight_cells``): one count for every
mapping of a network, equal to its weight parameters where the bias lies in a register, and the declared census's
place in the record and its quantities."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from mimarsinan.deployment_record.design_point.pricing import executed_record
from mimarsinan.deployment_record.quantities.from_record import from_record
from mimarsinan.deployment_record.schema import DeploymentRecord
from mimarsinan.mapping.crossbar_utilization import CrossbarUtilizationReport, distinct_weight_cells
from mimarsinan.mapping.ir import IRGraph, IRSource, NeuralCore, WeightBank
from mimarsinan.mapping.ir.lane_law import OPERAND_AXONS
from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline

from unit.mapping.lanes.lane_planes import STEPS, TRANSFER
from unit.mapping.lanes.test_lane_shape_walk import _fixture

SHAPES = {"narrow": dict(axons=256, neurons=16, count=96), "wide": dict(axons=1024, neurons=128, count=96)}


def _program(fixture, multiplexing, shape, bias=True):
    return _fixture(fixture, ("L", "E"), multiplexing=multiplexing, passes=1 << 16, coalescing=True,
                    hardware_bias=bias, **SHAPES[shape])


def _parameters(program):
    layers = [p.layer for p in program.model.get_perceptrons()]
    return sum(layer.weight.numel() for layer in layers), sum(layer.weight.shape[0] for layer in layers)


@pytest.mark.parametrize("fixture", ["residual", "lenet"])
class TestOneCountPerNetwork:
    def test_every_mapping_states_the_network_s_weights(self, fixture):
        """One kernel copy or one per position, narrow cores or wide ones: the same cells, the weight count."""
        counts = {}
        for multiplexing in (True, False):
            for shape in SHAPES:
                _platform, program = _program(fixture, multiplexing, shape)
                counts[(multiplexing, shape)] = distinct_weight_cells(program.ir)
        weights, _outputs = _parameters(program)
        assert set(counts.values()) == {weights}, counts

    def test_a_bias_row_counts_where_the_cores_hold_one(self, fixture):
        _platform, program = _program(fixture, False, "wide", bias=False)
        weights, outputs = _parameters(program)
        assert distinct_weight_cells(program.ir) == weights + outputs


def _core(node, bank=None, rows=None, matrix=None, perceptron=0, operands=0):
    axons = 4 if matrix is None else matrix.shape[0]
    core = NeuralCore(id=node, name=f"c{node}", input_sources=np.array([IRSource(-2, i) for i in range(axons)]),
                      core_matrix=matrix, weight_bank_id=bank, weight_row_slice=rows, perceptron_index=perceptron)
    if operands:
        setattr(core, OPERAND_AXONS, operands)
    return core


def _graph(*cores, banks=(), written=()):
    graph = IRGraph(nodes=list(cores), output_sources=np.array([]),
                    weight_banks={i: WeightBank(id=i, core_matrix=np.ones(shape)) for i, shape in banks})
    return SimpleNamespace(get_neural_cores=graph.get_neural_cores, weight_banks=graph.weight_banks,
                           dynamic_bank_bindings=dict.fromkeys(written, True))


class TestTheRule:
    def test_a_shared_bank_counts_its_read_outputs_once(self):
        cores = [_core(n, bank=0, rows=rows) for n, rows in enumerate([(0, 3), (3, 8), (0, 3), (3, 8), (6, 8)])]
        assert distinct_weight_cells(_graph(*cores, banks=[(0, (4, 8))])) == 32
        assert distinct_weight_cells(_graph(*cores[:1], banks=[(0, (4, 8))])) == 12
        assert distinct_weight_cells(_graph(_core(0, bank=0), banks=[(0, (4, 8))])) == 32

    def test_operand_rows_pool_cores_and_written_banks_hold_no_weight(self):
        own = np.ones((5, 6))
        assert distinct_weight_cells(_graph(_core(0, matrix=own))) == 30
        assert distinct_weight_cells(_graph(_core(0, matrix=own, operands=2))) == 18
        assert distinct_weight_cells(_graph(_core(0, bank=0, operands=3), banks=[(0, (4, 8))])) == 8
        assert distinct_weight_cells(_graph(_core(0, matrix=own), _core(1, matrix=own, perceptron=None))) == 30
        assert distinct_weight_cells(_graph(_core(0, bank=0), _core(1, bank=1), banks=[(0, (4, 8)), (1, (4, 2))],
                                            written=[1])) == 32


class TestTheRecord:
    def test_the_field_is_absent_without_the_census_and_a_quantity_with_it(self):
        platform, program = _program("residual", True, "wide")
        hybrid = build_hybrid_mapping_for_pipeline(program.ir, platform)
        record = executed_record(hybrid, platform, weight_bits=4, label="census", timesteps=STEPS,
                                 pass_transfer=TRANSFER)
        plain = record.to_dict()
        assert "distinct_weight_cells" not in plain["utilization"]["crossbar"]
        assert DeploymentRecord.from_dict(plain) == record
        assert not from_record(record).has("distinct_weight_cells")
        cells = distinct_weight_cells(program.ir)
        report = dataclasses.replace(CrossbarUtilizationReport.from_hybrid_mapping(hybrid), distinct_weight_cells=cells)
        crossbar = dataclasses.replace(record.utilization.crossbar, distinct_weight_cells=cells)
        counted = dataclasses.replace(record, utilization=dataclasses.replace(record.utilization, crossbar=crossbar))
        assert report.to_dict()["distinct_weight_cells"] == cells
        assert counted.to_dict()["utilization"]["crossbar"]["distinct_weight_cells"] == cells
        assert DeploymentRecord.from_dict(counted.to_dict()) == counted
        assert from_record(counted).get("distinct_weight_cells").value == cells
