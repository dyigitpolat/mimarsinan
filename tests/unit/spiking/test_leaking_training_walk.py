"""A membrane leak in the training walk: from the integer threshold on that Weight Quantization sets, the network's
neurons leak as the deployed program's do, count for count, under streamed LIF (both firing granularities) and under
synchronized LIF that fires while it integrates (re-encoded hops). Before that projection the network has no integer
units, and the walk is the one without a leak."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK, STEP_LEAK, MembraneLeak, MembraneLeakRefusal
from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.config_schema.defaults import get_default_deployment_parameters, get_default_platform_constraints
from mimarsinan.mapping.export.chip_quantize import quantize_ir_graph
from mimarsinan.mapping.ir_mapping_class import IRMapping
from mimarsinan.mapping.latency.ir import IRLatency
from mimarsinan.mapping.mappers.compute_op_mapper import ComputeOpMapper
from mimarsinan.mapping.mappers.perceptron_mapper import PerceptronMapper
from mimarsinan.mapping.mappers.structural import InputMapper
from mimarsinan.mapping.model_representation import ModelRepresentation
from mimarsinan.models.nn.activations import LIFActivation
from mimarsinan.models.nn.lif_kernels import NeuronLattice, measurement_plane
from mimarsinan.models.perceptron_mixer.membrane_lattice import arm_membrane_lattices, integer_program_read
from mimarsinan.models.perceptron_mixer.perceptron import Perceptron
from mimarsinan.models.spiking.membrane_leak import NodeLeak, leaking_node
from mimarsinan.pipelining.core.nf_scm_parity import NfScmParityError, assert_streamed_nf_scm_exact_or_raise
from mimarsinan.pipelining.core.simulation_factory import (
    build_identity_mapping_for_pipeline, build_spiking_hybrid_flow)
from mimarsinan.spiking.segment_forward import LifSegmentPolicy, SegmentForwardDriver
from mimarsinan.torch_mapping.encoding_layers import mark_encoding_layers
from mimarsinan.transformations.normalization_aware_perceptron_quantization import (
    NormalizationAwarePerceptronQuantization)

T = 8
LEAKS = {"shift": {"membrane_leak": SHIFT_LEAK, "membrane_leak_amount": 2},
         "step": {"membrane_leak": STEP_LEAK, "membrane_leak_amount": 9}}
POINTS = {
    "streamed": {"spiking_variant": "streamed"},
    "per_event": {"spiking_variant": "streamed", "firing_granularity": "per_event", "firing_mode": "Novena"},
    "re_encoding": {"spiking_variant": "synchronized", "lif_window_firing": "fire_while_integrating",
                    "lif_per_hop_retiming": True, "cycle_accurate_lif_forward": True},
}


def _config(point, leak=None):
    config = get_default_deployment_parameters()
    config.update(get_default_platform_constraints())
    config.update({"spiking_family": "lif", "simulation_steps": T, "input_shape": (8,), "device": "cpu",
                   "weight_quantization": True, "weight_bits": 8, **POINTS[point], **(LEAKS[leak] if leak else {})})
    return config


class _Relay(nn.Module):
    def forward(self, x):
        return x * 1.0


class _Network(nn.Module):
    """input -> encoding layer (host) -> two layers on cores -> host op -> two layers on cores, the pipeline's walk as
    its forward."""

    def __init__(self, config, *, projected: bool = True):
        super().__init__()
        torch.manual_seed(2)
        self.law, self.retime = SomaLaw.resolve(config), bool(config.get("lif_per_hop_retiming"))
        firing = self.law.firing_mode

        def layer(out, inp, encoding=False):
            p = Perceptron(out, inp, normalization=nn.Identity())
            p.is_encoding_layer = encoding
            lif = LIFActivation(T=T, activation_scale=p.activation_scale, firing_mode=firing)
            lif.use_cycle_accurate_trains = True
            p.base_activation = p.activation = lif
            with torch.no_grad():
                p.layer.weight.mul_(1.8)
            return p

        layers = [layer(8, 8, True), layer(12, 8), layer(10, 12), layer(12, 10), layer(6, 12)]
        node = InputMapper((8,))
        for index, p in enumerate(layers):
            node = PerceptronMapper(node, p)
            if index == 2:
                node = ComputeOpMapper(node, _Relay(), input_shape=(10,), output_shape=(10,))
        self.repr_, self.preprocessor = ModelRepresentation(node), nn.Identity()
        mark_encoding_layers(self.repr_)
        self.repr_.assign_perceptron_indices()
        self.layers = nn.ModuleList(layers)
        if projected:
            for p in layers:
                NormalizationAwarePerceptronQuantization(8, "cpu").transform(p)

    def get_perceptrons(self):
        return list(self.layers)

    def get_mapper_repr(self):
        return self.repr_

    def forward(self, x):
        return SegmentForwardDriver(self.repr_, T, LifSegmentPolicy(retime=self.retime, soma_law=self.law))(x)

    def program(self):
        ir = IRMapping(q_max=127, firing_mode=self.law.firing_mode, max_axons=32, max_neurons=32).map(self.repr_)
        quantize_ir_graph(ir, 8, weight_quantization=True)
        IRLatency(ir).calculate()
        return ir


def _samples(n=24):
    return 1.6 * torch.rand(n, 8, generator=torch.Generator().manual_seed(4))


@pytest.mark.parametrize("leak", sorted(LEAKS))
@pytest.mark.parametrize("point", ["streamed", "per_event"])
def test_every_neuron_of_the_walk_counts_as_the_deployed_program(point, leak):
    config = _config(point, leak)
    network = _Network(config)
    assert_streamed_nf_scm_exact_or_raise(SimpleNamespace(config=config), network, network.program(), _samples())
    kept = _Network(_config(point))
    with pytest.raises(NfScmParityError):  # the same weights without the leak are another function
        assert_streamed_nf_scm_exact_or_raise(SimpleNamespace(config=config), kept, kept.program(), _samples())


@pytest.mark.parametrize("leak", sorted(LEAKS))
def test_re_encoded_hops_leak_as_the_deployed_program(leak):
    config = _config("re_encoding", leak)
    network, x = _Network(config), _samples()
    pipeline = SimpleNamespace(config=config)
    flow = build_spiking_hybrid_flow(
        pipeline, build_identity_mapping_for_pipeline(network.program(), pipeline_config=config), model=network)
    with torch.no_grad(), measurement_plane():
        arm_membrane_lattices(network)
        walked, kept = network(x), _Network(_config("re_encoding"))
        arm_membrane_lattices(kept)
        assert torch.equal(torch.round(walked * T), flow(x).to(walked.dtype))
        assert not torch.equal(kept(x), walked)


def test_a_network_of_float_weights_runs_without_the_leak():
    x = _samples()
    with torch.no_grad():
        for plane in (torch.no_grad, measurement_plane):
            with plane():
                assert torch.equal(_Network(_config("streamed", "shift"), projected=False)(x),
                                   _Network(_config("streamed"), projected=False)(x))
        assert not torch.equal(_Network(_config("streamed", "shift"))(x), _Network(_config("streamed"))(x))


def _gradients(point_leak):
    network = _Network(_config("streamed", point_leak))
    network(_samples()).sum().backward()
    assert all(p.activation.if_node.membrane_leak is None for p in network.layers), "armed for one hop at a time"
    return [None if p.layer.weight.grad is None else p.layer.weight.grad for p in network.layers]


def test_the_published_read_leaks_and_training_reaches_the_weights_it_reaches_without_the_leak():
    network = _Network(_config("streamed", "shift"))
    with torch.no_grad(), integer_program_read(network) as entered:
        read = network(_samples())
    assert entered and not torch.equal(read, _Network(_config("streamed"))(_samples()))
    leaking, kept = _gradients("shift"), _gradients(None)
    assert [g is None for g in leaking] == [g is None for g in kept] and leaking[-1] is not None
    for a, b in zip(leaking, kept):
        assert a is None or (bool(torch.isfinite(a).all()) and bool(a.abs().sum() > 0) and not torch.equal(a, b))


@pytest.mark.parametrize("theta", [37.0, NeuronLattice(torch.tensor([37.0, 5.0, 101.0]), -1)], ids=["layer", "neuron"])
@pytest.mark.parametrize("leak", [MembraneLeak(SHIFT_LEAK, 3), MembraneLeak(STEP_LEAK, 4)], ids=MembraneLeak.tag)
def test_on_the_lattice_the_nodes_leak_is_the_integer_law(leak, theta):
    scale = theta.scales if isinstance(theta, NeuronLattice) else torch.tensor([theta] * 3, dtype=torch.float64)
    units = torch.arange(-600, 601, dtype=torch.float64).unsqueeze(1).expand(-1, 3) / 2  # the half units of a start
    left = NodeLeak(leak, theta)((units / scale).float(), on_lattice=True).double() * scale
    expected = (units - torch.floor(units / 2 ** 3) if leak.form == SHIFT_LEAK
                else torch.sign(units) * torch.clamp_min(units.abs() - 4, 0))
    assert torch.equal(torch.round(left * 2) / 2, expected) and float((left - expected).abs().max()) < 1e-3


def test_the_integrating_walk_refuses_a_leak_and_a_node_is_left_as_it_was():
    law = SomaLaw.resolve(_config("streamed", "shift"))
    with pytest.raises(MembraneLeakRefusal, match="total charge"):
        LifSegmentPolicy(synchronized=True, soma_law=law)
    layer = _Network(_config("streamed", "shift")).layers[1]
    with pytest.raises(RuntimeError, match="stop"), leaking_node(layer.activation, layer, law):
        assert layer.activation.if_node.membrane_leak.leak == law.leak
        raise RuntimeError("stop")
    assert layer.activation.if_node.membrane_leak is None
    with leaking_node(layer.activation, layer, replace(law, membrane_leak="none", membrane_leak_amount=0)):
        assert layer.activation.if_node.membrane_leak is None
