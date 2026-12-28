"""A grid that training rounds on behind an operation that runs on the host is declared there and the host rounds on it.

The writer (``support/trained_state.py``) places every trained grid: where a lane ends, at a segment entry, or behind the
host operation whose value training rounds, unless every reader of that value is an entry that rounds on the same grid.
A grid without a place is refused by name, by the writer and by the loader. The rounding is part of the host operation in
the model, in the IR and in every executor, so the static check's host condition covers it and its elements are priced."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
from mimarsinan.mapping.capability.op_kinds import op_kind
from mimarsinan.mapping.ir import ComputeOp
from mimarsinan.mapping.support.host_boundary import host_boundary_census
from mimarsinan.mapping.support.host_kernel_evaluation import PER_SAMPLE, declare_host_kernel_evaluation
from mimarsinan.mapping.support.module_macs import module_macs
from mimarsinan.mapping.support.quantizer_state import QuantizerStateError, verify_declared_state
from mimarsinan.mapping.support.quantizer_state_schema import load_quantizer_state
from mimarsinan.mapping.support.trained_state import TrainedGrid, trained_state_document
from mimarsinan.mapping.support.gridded_host_op import GriddedHostOp, rounded_output
from mimarsinan.models.nn.activations.integer_law import round_half_away
from mimarsinan.models.nn.activations.lane_quantization import quantize_to_lane_grid

from unit.certification.program_check import programs as P
from unit.certification.program_check import unit_vehicles as UV
from unit.chip_simulation.value_run.integer_programs import assert_exact
from unit.mapping.lanes.lane_programs import LAW, build_lane_program, lane_platform, real_inputs

SHAPE, BITS = (2, 4, 4), 4
#: Every node that training rounds: the input, the first convolution's clamp, the pooled second convolution (signed), the
#: third convolution's clamp, and the host operation behind the concatenation of both (the head's entry).
GRIDS = {"x": TrainedGrid(3.0, 1.5, True, "floor"), "relu1": TrainedGrid(2.5), "pool": TrainedGrid(3.25, 1.625, True),
         "relu2": TrainedGrid(2.75), "squash": TrainedGrid(1.0)}


class PooledNet(nn.Module):
    """A pool between two convolutions whose pooled value a host operation also reads (as DenseNet's transitions)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1, self.relu1 = nn.Conv2d(2, 4, 3, padding=1), nn.ReLU()
        self.conv2, self.pool = nn.Conv2d(4, 4, 3, padding=1), nn.AvgPool2d(2)
        self.conv3, self.relu2 = nn.Conv2d(4, 4, 1), nn.ReLU()
        self.squash, self.head, self.flatten = nn.Sigmoid(), nn.Conv2d(8, 3, 2), nn.Flatten()

    def forward(self, x):
        pooled = self.pool(self.conv2(self.relu1(self.conv1(x))))
        return self.flatten(self.head(self.squash(torch.cat([pooled, self.relu2(self.conv3(pooled))], dim=1))))


class ChainNet(nn.Module):
    """The pooled value's only reader is the next convolution: its entry rounds on the pool's grid."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1, self.pool, self.conv2 = nn.Conv2d(2, 4, 3, padding=1), nn.AvgPool2d(2), nn.Conv2d(4, 3, 2)
        self.flatten = nn.Flatten()

    def forward(self, x):
        return self.flatten(self.conv2(self.pool(self.conv1(x))))


class HostChain(nn.Module):
    """conv, pool, sigmoid: the host reads the pooled value, and the network's output is a host value on a grid."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1, self.pool, self.squash, self.flatten = nn.Conv2d(2, 4, 3, padding=1), nn.AvgPool2d(2), nn.Sigmoid(), nn.Flatten()

    def forward(self, x):
        return self.flatten(self.squash(self.pool(self.conv1(x))))


def _write(path, document) -> dict:
    path.write_text(json.dumps(document, sort_keys=True))
    return {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _model(kind):
    torch.manual_seed(3)
    return kind().eval()


def _program(tmp_path, kind, classes, grids, **mapping):
    """The program of ``kind`` under its trained grids' own map, the map written on a first build and read by every step of
    the second."""
    law = {**LAW, **({} if kind is HostChain else {"output_law": "identity"})}  # HostChain's outputs are host values
    model, platform, state = _model(kind), lane_platform(classes, activation_bits=BITS, readout_law=law), {}

    def declare(flow, *_):
        graph = torch.fx.symbolic_trace(model).graph
        state["document"], state["report"] = trained_state_document(flow.get_mapper_repr(), graph, grids, platform, source="test")

    build = lambda hook: build_lane_program(copy.deepcopy(model), SHAPE, num_classes=3, platform=platform, weight_bits=8,  # noqa: E731
                                            state_hook=hook, **mapping)
    build(declare)
    platform["quantizer_state"] = _write(Path(tmp_path) / f"{kind.__name__}_{''.join(classes)}.json", state["document"])
    return build(None), platform, state


def _training_forward(program, model, grids, x):
    """What training computes: the FX graph of the float network, each trained node's value rounded on its grid, with the
    weights and biases on the program's weight grid."""
    traced = torch.fx.symbolic_trace(copy.deepcopy(model).double())
    names = {str(getattr(n, "name", "")): n.perceptron for n in program.model.get_mapper_repr()._ensure_exec_graph()[0]
             if getattr(n, "perceptron", None) is not None}
    with torch.no_grad():
        for name, perceptron in names.items():
            layer, scale = getattr(traced, name), float(perceptron.parameter_scale)
            for held, value in ((layer.weight, perceptron.layer.weight), (layer.bias, perceptron.layer.bias)):
                held.copy_((round_half_away(value.double() * scale) / scale).reshape(held.shape))

    class Rounding(torch.fx.Interpreter):
        def run_node(self, n):
            value = super().run_node(n)
            grid = grids.get(n.name)
            if grid is None:
                return value
            if grid.rounding == "floor":
                step = grid.range / 15
                return torch.clamp(torch.floor((value + grid.offset) / step), 0, 15) * step - grid.offset
            return quantize_to_lane_grid(value, grid.range, BITS, grid.offset)

    with torch.no_grad():
        return Rounding(traced).run(x)


def _hosted(program):
    return {n.name: n for n in program.ir.nodes if isinstance(n, ComputeOp)}


def _packed(program):
    return ValueHybridCoreFlow(program.packed_mapping(axons=256, neurons=16), dtype=torch.float64, device="cpu")


@pytest.fixture(scope="module")
def on_host(tmp_path_factory):
    return _program(tmp_path_factory.mktemp("host"), PooledNet, ("L", "E"), GRIDS)


@pytest.fixture(scope="module")
def on_cores(tmp_path_factory):
    return _program(tmp_path_factory.mktemp("cores"), PooledNet, ("L", "E", "P"), GRIDS)


class TestTheWriter:
    def test_a_grid_behind_a_host_pool_is_declared_there(self, on_host):
        document, report = on_host[2]["document"], on_host[2]["report"]
        assert document["perceptrons"]["conv2"] == {"unrounded": True} and report["unrounded"] == ["conv2"]
        assert document["host"] == {"pool": {"scale": 3.25, "codes": [0, 15], "offset": 1.625}} and report["host_grids"] == ["pool"]
        assert document["trained"]["pool"] == ["entry:conv3", "host:pool"] and set(document["trained"]) == set(GRIDS)

    def test_with_the_pool_on_the_cores_the_map_has_the_form_it_had(self, on_cores):
        document = on_cores[2]["document"]
        assert set(document) == {"format", "perceptrons", "lanes", "source"} and on_cores[2]["report"]["host_grids"] == []
        assert document["perceptrons"]["conv2"] == {"readout_range": 3.25, "readout_offset": 1.625}

    def test_an_entry_that_every_reader_rounds_at_is_place_enough(self, tmp_path):
        grids = {"x": GRIDS["x"], "pool": GRIDS["pool"]}
        program, _, state = _program(tmp_path, ChainNet, ("L", "E"), grids)
        assert "host" not in state["document"] and state["document"]["trained"]["pool"] == ["entry:conv2"]
        x = real_inputs(program, 16)
        assert torch.equal(program.nf()(x), _packed(program)(x))
        torch.testing.assert_close(program.nf()(x), _training_forward(program, _model(ChainNet), grids, x), rtol=0, atol=1e-9)

    def test_a_grid_on_the_networks_host_output_is_declared_there(self, tmp_path):
        grids = {"x": GRIDS["x"], "pool": GRIDS["pool"], "squash": TrainedGrid(1.0)}
        program, _, state = _program(tmp_path, HostChain, ("L", "E"), grids)
        assert set(state["document"]["host"]) == {"pool", "squash"}
        out = _packed(program)(real_inputs(program, 16))
        assert torch.equal(out, torch.round(out * 15) / 15) and out.unique().numel() > 2

    def test_a_grid_without_a_place_is_refused_by_name(self, tmp_path):
        """``flatten`` only moves elements: the program holds no operation there that could round."""
        with pytest.raises(QuantizerStateError, match=r"trained grids \['flatten'\] have no place"):
            _program(tmp_path, HostChain, ("L", "E"), {"x": GRIDS["x"], "pool": GRIDS["pool"], "flatten": TrainedGrid(1.0)})


class TestTheProgram:
    def test_every_executor_rounds_where_training_does(self, on_host):
        program = on_host[0]
        x = real_inputs(program, 32)
        nf, scm, hcm = program.nf()(x), program.identity()(x), _packed(program)(x)
        assert_exact(nf, scm)
        assert_exact(hcm, scm)
        torch.testing.assert_close(nf, _training_forward(program, _model(PooledNet), GRIDS, x), rtol=0, atol=1e-9)

    def test_the_pool_on_the_host_equals_the_pool_on_the_cores(self, on_host, on_cores):
        x = real_inputs(on_host[0], 64)
        host, chip = _packed(on_host[0])(x), _packed(on_cores[0])(x)
        assert "pool" in _hosted(on_host[0]) and "pool" not in _hosted(on_cores[0])
        torch.testing.assert_close(host, chip, rtol=0, atol=1e-9)

    def test_without_the_grid_the_same_program_computes_something_else(self, on_host):
        """The fault the repair removes: the pooled value enters the sum's branch unrounded."""
        program = copy.deepcopy(on_host[0])
        x, op = real_inputs(program, 32), _hosted(program)["pool"]
        want = program.identity()(x)
        op.params["module"] = op.params["module"].module
        assert not torch.allclose(program.identity()(x), want, rtol=0, atol=1e-3)

    def test_the_rounding_is_part_of_the_host_operation(self, on_host):
        op = _hosted(on_host[0])["pool"]
        assert isinstance(op.params["module"], GriddedHostOp) and op.op_type == "AvgPool2d + Grid" and op_kind(op) == "pool"
        assert module_macs(op.params["module"], (1, 4, 4, 4), (1, 4, 2, 2)) == 0

    def test_the_static_check_verifies_it_for_every_input(self, on_host):
        program = copy.deepcopy(on_host[0])
        declare_host_kernel_evaluation(program.ir, PER_SAMPLE)
        cores = [{"max_axons": 256, "max_neurons": 16, "count": 999}]
        report = P.run(program.packed_mapping(axons=256, neurons=16), program.ir, UV.value_decl(cores))
        assert report.established("theorem1"), (report.theorem1, report.failures_by_condition())

    def test_another_grid_on_one_side_fails_the_check(self, on_host):
        program = copy.deepcopy(on_host[0])
        packed = program.packed_mapping(axons=256, neurons=16)
        stage = next(s for s in packed.stages if s.kind != "neural" and s.compute_op.name == "pool")
        other = copy.deepcopy(stage.compute_op)
        other.params["module"] = other.params["module"].module
        stage.compute_op = other
        report = P.run(packed, program.ir, UV.value_decl([{"max_axons": 256, "max_neurons": 16, "count": 999}]))
        assert not report.established("theorem1")

    def test_per_sample_evaluation_gives_the_batch_value(self, on_host):
        program = copy.deepcopy(on_host[0])
        x = real_inputs(program, 8)
        want = program.identity()(x)
        declare_host_kernel_evaluation(program.ir, PER_SAMPLE)
        assert torch.equal(program.identity()(x), want)

    def test_the_forward_value_is_the_grid_value_and_the_gradient_passes(self, on_host):
        node = next(n for n in on_host[0].model.get_mapper_repr()._ensure_exec_graph()[0] if getattr(n, "name", None) == "pool")
        x = torch.randn(64, dtype=torch.float64, requires_grad=True)
        y = rounded_output(node.output_grid, x)
        assert torch.equal(y, node.output_grid.grid.snap(x.detach()))
        y.sum().backward()
        assert torch.equal(x.grad, torch.ones_like(x))


class TestTheRefusals:
    def _document(self, on_host, **changes):
        return {**copy.deepcopy(on_host[2]["document"]), **changes}

    def test_an_unrounded_readout_needs_the_trained_inventory(self, on_host, tmp_path):
        """The map that left two transition grids out: an unrounded readout and no word on the grid behind it."""
        document = self._document(on_host)
        del document["trained"], document["host"]
        with pytest.raises(QuantizerStateError, match=r"leaves \['conv2'\] unrounded .* without the trained-grid inventory"):
            load_quantizer_state(_write(tmp_path / "a.json", document))

    def test_a_host_grid_needs_the_trained_inventory(self, on_host, tmp_path):
        document = self._document(on_host, perceptrons={})
        del document["trained"]
        with pytest.raises(QuantizerStateError, match="without the trained-grid inventory"):
            load_quantizer_state(_write(tmp_path / "a.json", document))

    def test_a_trained_grid_whose_host_site_is_not_declared_is_refused(self, on_host, tmp_path):
        document = self._document(on_host)
        del document["host"]
        with pytest.raises(QuantizerStateError, match="pool -> host:pool"):
            load_quantizer_state(_write(tmp_path / "a.json", document))

    @pytest.mark.parametrize("name, words", [("nothing", "is no host operation"), ("relu1", "runs on the cores")])
    def test_a_grid_at_no_host_operation_is_refused(self, on_host, tmp_path, name, words):
        document = self._document(on_host)
        document["host"][name] = {"scale": 1.0, "codes": [0, 15]}
        platform = {**on_host[1], "quantizer_state": _write(tmp_path / "a.json", document)}
        with pytest.raises(QuantizerStateError, match=f"{name!r}, which {words}"):
            build_lane_program(_model(PooledNet), SHAPE, num_classes=3, platform=platform, weight_bits=8)

    def test_a_program_mapped_without_the_declared_host_grid_is_refused(self, on_host):
        program, platform, _ = on_host
        verify_declared_state(program.model, platform["quantizer_state"])
        with pytest.raises(QuantizerStateError, match="host:pool"):
            verify_declared_state(program.model, None)


class TestTheHostCost:
    def _walk(self, program):
        from mimarsinan.mapping.layout.layout_ir_mapping import LayoutIRMapping
        layout = LayoutIRMapping(max_axons=128, max_neurons=128, collect_wire_census=True)
        layout.collect_layout_softcores(program.model.get_mapper_repr())
        return layout

    def test_the_rounded_elements_are_read_and_written_once_more(self, on_host):
        program = copy.deepcopy(on_host[0])
        size = SHAPE[0] * SHAPE[1] * SHAPE[2]
        gridded = host_boundary_census(self._walk(program), input_elements=size)
        node = next(n for n in program.model.get_mapper_repr()._ensure_exec_graph()[0] if getattr(n, "name", None) == "pool")
        node.round_output(None)
        plain = host_boundary_census(self._walk(program), input_elements=size)
        assert gridded.memory_bound_elements == plain.memory_bound_elements + 2 * (4 * 2 * 2)
        named = host_boundary_census(self._walk(program), input_elements=size, gridded=frozenset({"pool"}))
        assert named == gridded  # the exploration's walk reads the names off the declared map
        assert (plain.transfers, plain.to_chip_elements) == (gridded.transfers, gridded.to_chip_elements)
