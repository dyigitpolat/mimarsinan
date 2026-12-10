"""Per-event programs for H7's tests: a small integer LIF chain on the integer lattice (the pipeline's order: IR
mapping, the integer lattice, the IR latency pass), packed onto cores that hold each layer whole or, with neuron
splitting, onto cores narrower than its hidden layers, so the packer splits their neurons (``split_group_id``)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from mimarsinan.certification.program_check import CheckDeclaration, check_deployment
from mimarsinan.mapping.export.chip_quantize import quantize_ir_graph
from mimarsinan.mapping.ir_mapping_class import IRMapping
from mimarsinan.mapping.latency.ir import IRLatency
from mimarsinan.mapping.mappers.perceptron_mapper import PerceptronMapper
from mimarsinan.mapping.mappers.structural import InputMapper
from mimarsinan.mapping.model_representation import ModelRepresentation
from mimarsinan.mapping.packing.hybrid_build_pool import build_hybrid_hard_core_mapping
from mimarsinan.mapping.platform.mapping_structure import ChipCapabilities, MappingStrategy
from mimarsinan.mapping.support.schedule.pass_cut import VERBATIM
from mimarsinan.models.nn.activations import LIFActivation
from mimarsinan.models.perceptron_mixer.perceptron import Perceptron
from mimarsinan.models.spiking.hybrid.flow import SpikingHybridCoreFlow
from mimarsinan.torch_mapping.encoding_layers import mark_encoding_layers

T = 8
#: The chain's widths: an 8-wide input, an encoding layer on the host, two hidden layers and a readout.
WIDTHS = (8, 12, 10, 6)


def chain(widths: Sequence[int] = WIDTHS, *, theta: float = 3.0, seed: int = 11) -> ModelRepresentation:
    """An integer-grid LIF chain: the first layer encodes on the host, every later one runs on chip with integer
    weights in [-3, 3] and an activation scale ``max(theta, fan_in / 4)`` times its input's, so its threshold grows
    with its fan-in and its counts stay inside an 8-bit count currency."""
    torch.manual_seed(seed)
    mapper: Any = InputMapper((widths[0],))
    scales = [1.0]
    for fan_in in widths[1:-1]:
        scales.append(scales[-1] * max(float(theta), fan_in / 4.0))
    for k, (fan_in, fan_out) in enumerate(zip(widths[:-1], widths[1:])):
        p = Perceptron(fan_out, fan_in, normalization=nn.Identity())
        p.is_encoding_layer = k == 0
        p.set_activation_scale(scales[k])
        if k:
            p.per_input_scales = torch.full((fan_in,), scales[k - 1])
        with torch.no_grad():   # the host encoder near its unit scale; on chip integer weights in [-3, 3]
            if k == 0:
                p.layer.weight.copy_((p.layer.weight * 3).round())
            else:
                p.layer.weight.copy_(torch.randint(-3, 4, tuple(p.layer.weight.shape)).to(p.layer.weight.dtype))
            if p.layer.bias is not None:
                p.layer.bias.copy_((p.layer.bias * 3).round())
        lif = LIFActivation(T=T, activation_scale=p.activation_scale)
        lif.use_cycle_accurate_trains = True
        p.base_activation = lif
        p.activation = lif
        mapper = PerceptronMapper(mapper, p)
    rep = ModelRepresentation(mapper)
    mark_encoding_layers(rep)
    rep.assign_perceptron_indices()   # as Soft Core Mapping does: a layer's tiles share its residency class
    return rep


def integer_ir(rep: ModelRepresentation, *, max_axons: int = 32, max_neurons: int = 32, bits: int = 4,
               allow_coalescing: bool = False):
    """The chain's IR at ``max_axons`` x ``max_neurons`` on the integer lattice of ``bits`` (ODIN's 4 by default: its
    thresholds stay inside an 8-bit saturating membrane), with its latencies."""
    ir = IRMapping(q_max=127.0, firing_mode="Default", max_axons=max_axons, max_neurons=max_neurons,
                   allow_coalescing=allow_coalescing).map(rep)
    for node in ir.get_neural_cores():
        node.parameter_scale = torch.tensor(0.0)
    quantize_ir_graph(ir, bits, weight_quantization=True)
    IRLatency(ir).calculate()
    return ir


def cores(max_neurons: int, *, max_axons: int = 32, count: int = 16, **extra: Any) -> Tuple[Dict[str, Any], ...]:
    return (dict(max_axons=max_axons, max_neurons=max_neurons, count=count, **extra),)


def pack(ir, core_types: Sequence[Dict[str, Any]], *, splitting: bool, coalescing: bool = False):
    """The deployment program of ``ir`` on ``core_types``, neuron splitting and coalescing as declared."""
    strategy = MappingStrategy.resolve(ChipCapabilities(allow_neuron_splitting=splitting,
                                                        allow_coalescing=coalescing))
    return build_hybrid_hard_core_mapping(ir_graph=ir, cores_config=[dict(c) for c in core_types],
                                          strategy=strategy)


def declaration(core_types: Sequence[Dict[str, Any]], **kwargs: Any) -> CheckDeclaration:
    """Streamed LIF on declared per-event cores, the run's raster transfer."""
    base: Dict[str, Any] = dict(semantics="streamed_lif", window=T, pass_transfer=VERBATIM,
                                firing_granularity="per_event", core_types=tuple(dict(c) for c in core_types))
    base.update(kwargs)
    return CheckDeclaration(**base)


def check(program, ir, core_types: Sequence[Dict[str, Any]], **kwargs: Any):
    return check_deployment(program, ir_graph=ir, declaration=declaration(core_types, **kwargs))


def placements(program):
    """``(stage, hard core index, placement record)`` of every placed soft core."""
    for stage in program.stages:
        hcm = stage.hard_core_mapping
        if hcm is None:
            continue
        for h, records in enumerate(hcm.soft_core_placements_per_hard_core):
            for record in records:
                yield stage, h, record


def flow(program, law, *, width: int = WIDTHS[0]) -> SpikingHybridCoreFlow:
    """The packed cycle executor under ``law`` (the per-event guard runs where it is built)."""
    built = SpikingHybridCoreFlow(
        (width,), program, T, firing_mode=law.firing_mode, spike_mode="Uniform",
        thresholding_mode=law.thresholding_mode, spiking_mode="lif", cycle_accurate_lif_forward=True,
        lif_execution_synchronized=False, lif_membrane_init=0.0, soma_law=law)
    built.use_packed_cycle_executor = True
    return built


def outputs(program, law, x: torch.Tensor, *, width: Optional[int] = None) -> torch.Tensor:
    with torch.no_grad():
        return flow(program, law, width=int(x.shape[1]) if width is None else width)(x)
