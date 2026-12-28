"""A sum that training does not round leaves the chip exact: the declared quantizer state marks its perceptron
``unrounded``, the lane plan keeps the add and what follows on the host, and the perceptron's cores write their exact
accumulators. The map of a lane-trained network (``support/trained_state.py``) declares each lane's grid where the lane
ends at the node training rounds, a signed pool lane's offset with its range, every value training leaves unrounded
before a host operation, and the grid behind a host operation at the operation (``test_host_grids.py``)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
from mimarsinan.mapping.export.output_law import OutputLawError
from mimarsinan.mapping.lanes.plan import planned_lanes
from mimarsinan.mapping.support.quantizer_state import QuantizerStateError, verify_declared_state
from mimarsinan.mapping.support.quantizer_state_schema import SITE_KINDS, load_quantizer_state
from mimarsinan.mapping.support.trained_state import TrainedGrid, trained_state_document
from mimarsinan.models.families.pyramidnet import CifarPyramidNet

from unit.certification.program_check import programs as P
from unit.certification.program_check import unit_vehicles as UV
from unit.chip_simulation.value_run.integer_programs import assert_exact
from unit.mapping.lanes.lane_programs import build_lane_program, host_ops, lane_platform, real_inputs, write_state
from unit.mapping.lanes.test_lane_residual_sum import (
    ADD_OP, ALPHA0_HOST, HAND_INPUTS, ROUNDED_ONCE, _PaddedSum, _plan, _pyramid_program)

STEM = {"entry": {"scale": 3.0, "codes": [0, 15]}, "readout_range": 3.0}
#: The sums of the hand example as training computes them: branch plus shortcut, rounded nowhere.
EXACT_SUMS = torch.tensor([[1.2, 0.8, 0.8], [17.6, 6.0, 6.0]], dtype=torch.float64)


def _hand(tmp_path, branch):
    platform = lane_platform(("L", "E", "P"), activation_bits=4)

    def declare(flow, entries, grids, perceptrons, quantizers, lanes):
        platform["quantizer_state"] = write_state(Path(tmp_path) / "state.json", {"stem": STEM, "branch": branch})

    return _built_twice(lambda hook: build_lane_program(_PaddedSum(), (2, 1, 1), num_classes=3, platform=platform,
                                                        weight_bits=8, state_hook=hook), declare), platform


def _built_twice(build, declare):
    """The pipeline reads one map from its first step on, so the map is written on a first build and declared on the
    second (the lane plan of every step then reads it)."""
    build(declare)
    return build(None)


def _values(program, x, **packed):
    """NF, SCM and HCM on ``x`` (fp64): the outputs are host values, which the int64 golden does not compute."""
    with torch.no_grad():
        return (program.nf()(x), program.identity()(x),
                ValueHybridCoreFlow(program.packed_mapping(**packed), dtype=torch.float64, device="cpu")(x))


class TestTheHandExample:
    def test_the_sum_leaves_unrounded_on_every_plane(self, tmp_path):
        program, _ = _hand(tmp_path, {"unrounded": True})
        assert host_ops(program) == [ADD_OP] and _plan(program)["add"] == 0
        nf, scm, hcm = _values(program, HAND_INPUTS, axons=64, neurons=8)
        for value in (nf, scm, hcm):
            torch.testing.assert_close(value.reshape(EXACT_SUMS.shape), EXACT_SUMS, rtol=1e-14, atol=0)
        assert_exact(nf, scm)
        assert_exact(hcm, scm)

    def test_a_declared_range_rounds_the_same_sum(self, tmp_path):
        """The fault the declaration removes: a range on the sum, which training does not round."""
        program, _ = _hand(tmp_path, {"readout_range": 15.0, "readout_offset": 0.0})
        nf = _values(program, HAND_INPUTS, axons=64, neurons=8)[0]
        assert torch.equal(nf.reshape(ROUNDED_ONCE.shape), ROUNDED_ONCE) and not torch.allclose(ROUNDED_ONCE, EXACT_SUMS)

    def test_the_static_check_establishes_the_program(self, tmp_path):
        program, _ = _hand(tmp_path, {"unrounded": True})
        cores = [{"max_axons": 64, "max_neurons": 8, "count": 999}]
        report = P.run(program.packed_mapping(axons=64, neurons=8), program.ir, UV.value_decl(cores))
        assert report.established("theorem1"), (report.theorem1, report.failures_by_condition())

    def test_a_chip_without_lanes_leaves_it_exact_too(self, tmp_path):
        """Every operation after a crossbar is the host's: the cores write W s + c for s on the entry grid of step 0.2."""
        platform = lane_platform(None, activation_bits=4)
        body = {"entry": {"scale": 1.4}, "unrounded": True}
        platform["quantizer_state"] = write_state(Path(tmp_path) / "state.json", {"stem": body, "branch": body})
        program = build_lane_program(_PaddedSum(), (2, 1, 1), num_classes=3, platform=platform, weight_bits=8)
        x = torch.tensor([[0.6, 0.2], [1.2, 0.8]], dtype=torch.float64).reshape(2, 2, 1, 1)
        nf, scm, hcm = _values(program, x, axons=64, neurons=8)
        s0, s1 = x[:, 0, 0, 0], x[:, 1, 0, 0]
        want = torch.stack([5 * s1 - 0.4 + s0, s0 + s1, s0 + s1], dim=1)
        assert_exact(nf, scm)
        assert_exact(hcm, scm)
        torch.testing.assert_close(nf.reshape(want.shape), want, rtol=0, atol=1e-6)

    def test_an_undeclared_or_stale_state_is_refused(self, tmp_path):
        program, platform = _hand(tmp_path, {"unrounded": True})
        verify_declared_state(program.model, platform["quantizer_state"])
        with pytest.raises(QuantizerStateError, match="unrounded:branch"):
            verify_declared_state(program.model, None)
        other = write_state(Path(tmp_path) / "other.json", {"stem": STEM, "branch": {"readout_range": 15.0}})
        with pytest.raises(QuantizerStateError, match="stale"):
            verify_declared_state(program.model, other)


class TestTheRefusals:
    def test_a_perceptron_a_core_reads_needs_a_grid(self, tmp_path):
        model = nn.Sequential()
        model.stem, model.mid, model.branch = nn.Conv2d(2, 2, 1), nn.Conv2d(2, 2, 1), nn.Conv2d(2, 3, 1)
        model.flatten = nn.Flatten()
        platform = lane_platform(("L", "E", "P"), activation_bits=4)

        def declare(*_):
            platform["quantizer_state"] = write_state(Path(tmp_path) / "state.json", {"mid": {"unrounded": True}})

        with pytest.raises(OutputLawError, match="leaves 'mid' unrounded.*a core reads the codes of a grid"):
            build_lane_program(model, (2, 1, 1), num_classes=3, platform=platform, state_hook=declare)

    @pytest.mark.parametrize("body", [{"unrounded": False}, {"unrounded": 1}, {"unrounded": True, "readout_range": 2.0},
                                      {"unrounded": True, "groups": [{"readers": [["b", "stream"]], "range": 1.0}]}])
    def test_the_field_stands_alone_and_is_true(self, body, tmp_path):
        with pytest.raises(QuantizerStateError, match="unrounded is true and stands beside no"):
            load_quantizer_state(write_state(Path(tmp_path) / "state.json", {"branch": body}))

    def test_a_trained_grid_has_no_unrounded_site(self):
        assert "unrounded" not in SITE_KINDS


# ------------------------------------------------------------------------------------------- the map's writer
def _trained(graph):
    """A grid at every node a PyramidNet's training rounds: each unit's sum and input BN (signed), each ReLU, each
    pooled shortcut (signed), the head's pool. The last sum has none: training rounds after the final ReLU."""
    names = [n.name for n in graph.nodes]
    sums = [n for n in names if n.startswith("add")]
    signed = sums[:-1] + [n for n in names if n.endswith(("bn1", "stem_bn", "shortcut_pool"))]
    grids = {n: TrainedGrid(4.0 + 0.25 * k, offset=1.5 + 0.125 * k, signed=True) for k, n in enumerate(sorted(signed))}
    grids.update({n: TrainedGrid(2.0) for n in names if n.endswith(("relu", "head_pool"))})
    grids[next(n.name for n in graph.nodes if n.op == "placeholder")] = TrainedGrid(3.0, 1.0, True, "floor")
    return grids


def _declared_pyramid(tmp_path, platform=None, **mapping):
    platform = platform or lane_platform()
    state = {}

    def declare(flow, entries, grids, perceptrons, quantizers, lanes):
        graph = torch.fx.symbolic_trace(model).graph
        state["document"], state["report"] = trained_state_document(flow.get_mapper_repr(), graph, _trained(graph),
                                                                    platform, source="test")
        document = state["document"]
        platform["quantizer_state"] = write_state(Path(tmp_path) / "state.json", document["perceptrons"], document["lanes"],
                                                  trained=document["trained"], host=document["host"])

    torch.manual_seed(0)
    model = CifarPyramidNet((3, 16, 16), 10, depth=8, alpha=84)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.5, 2.0)
    program = _built_twice(lambda hook: build_lane_program(
        copy.deepcopy(model), (3, 16, 16), num_classes=10, platform=platform, state_hook=hook, **mapping), declare)
    return program, platform, state


@pytest.fixture(scope="module")
def pyramid(tmp_path_factory):
    return _declared_pyramid(tmp_path_factory.mktemp("pyramid"))


class TestTheMapOfATrainedNetwork:
    def test_the_last_sum_is_unrounded_and_every_other_lane_carries_its_grid(self, pyramid):
        _program, _platform, state = pyramid
        perceptrons, report = state["document"]["perceptrons"], state["report"]
        assert report["unrounded"] == ["units_2_conv2"] and perceptrons["units_2_conv2"] == {"unrounded": True}
        assert report["left_calibrated"] == ["classifier"] and report["host_grids"] == ["final_relu"]
        assert state["document"]["host"] == {"final_relu": {"scale": 2.0, "codes": [0, 15]}}  # the head's pool reads it
        for name in ("units_0_conv2", "units_1_conv2"):
            assert set(perceptrons[name]) == {"readout_range", "readout_offset"}
        assert perceptrons["units_0_conv1"]["readout_range"] == 2.0
        assert perceptrons["stem_conv"]["entry"] == {"scale": 3.0, "codes": [0, 15], "offset": 1.0, "rounding": "floor"}

    def test_a_signed_pool_lane_carries_its_offset(self, pyramid):
        program, _platform, state = pyramid
        lanes = state["document"]["lanes"]
        assert set(lanes) == {"units_1_shortcut_pool", "units_2_shortcut_pool"}
        assert all(set(body) == {"readout_range", "readout_offset"} for body in lanes.values())
        quantizers = {str(n.name): n.module.quantizer for n in program.model.get_mapper_repr()._ensure_exec_graph()[0]
                      if hasattr(getattr(n, "module", None), "quantizer") and str(n.name) in lanes}
        for name, body in lanes.items():
            assert quantizers[name].lane_offset == body["readout_offset"] and quantizers[name].lane_unsigned

    def test_the_program_is_exact_with_the_last_add_on_the_host(self, pyramid):
        program, _platform, _state = pyramid
        hosted = [op.removesuffix(" + Grid") for op in host_ops(program)]
        assert _plan(program)["add"] == 2 and sorted(hosted) == sorted(ALPHA0_HOST + [ADD_OP])
        assert [op for op in host_ops(program) if op.endswith(" + Grid")] == ["ReLU + Grid"]  # the final ReLU's
        nf, scm, hcm = _values(program, real_inputs(program, 16), axons=1024, neurons=256)
        assert_exact(nf, scm)
        assert_exact(hcm, scm)

    def test_a_map_needs_a_chip_that_runs_lanes_and_a_determined_grid(self):
        model = nn.Sequential(nn.Conv2d(3, 4, 1), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 4, 5))
        graph = torch.fx.symbolic_trace(model).graph
        program = _pyramid_program(0)
        repr_ = program.model.get_mapper_repr()
        with pytest.raises(QuantizerStateError, match="needs a chip that runs lanes"):
            trained_state_document(repr_, graph, {}, {"activation_bits": 4}, source="test")
        with pytest.raises(QuantizerStateError, match="no nodes of the trained network's graph"):
            trained_state_document(repr_, graph, {}, lane_platform(), source="test")


def test_undeclared_the_plan_is_the_same():
    program = _pyramid_program(84)
    plan = planned_lanes(program.model.get_mapper_repr(), lane_platform())
    assert plan is not None and plan.counts() == _plan(program)


def test_both_planes_walk_the_declared_state_alike(tmp_path):
    from unit.mapping.lanes.lane_planes import builder_plane, candidate_plane, ir_geometry, plane_platform

    platform = plane_platform(("L", "E", "P"), axons=1024, neurons=64, count=4096)
    ir = ir_geometry(platform)
    declared = lane_platform(cores=[dict(core) for core in platform["cores"]])
    program, declared, _ = _declared_pyramid(tmp_path, declared, max_axons=ir["max_axons"], max_neurons=ir["max_neurons"],
                                             hardware_bias=ir["hardware_bias"], allow_coalescing=ir["allow_coalescing"])
    platform["quantizer_state"] = declared["quantizer_state"]
    candidate, builder = candidate_plane(program, platform, 10), builder_plane(program, platform)
    for key in ("segments", "host_ops", "specs", "passes", "tiles", "cells", "written", "carry"):
        assert candidate[key] == builder[key], f"{key}: shape-only plane {candidate[key]} != builder {builder[key]}"
