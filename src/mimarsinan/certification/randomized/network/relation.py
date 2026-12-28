"""What an instance's runs are compared with, per neuron at atol 0: the deployment with the identity program, and the
identity program with the network N."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

import mimarsinan.certification.randomized.executors as ex
import mimarsinan.certification.randomized.network as network
import mimarsinan.certification.randomized.program as program
from mimarsinan.certification.randomized.instance import EVENT_SEMANTICS, Instance
from mimarsinan.certification.randomized.leaking import stepwise
from mimarsinan.chip_simulation.membrane_leak import MembraneLeak


@dataclass
class Reference:
    """The identity-mapped single-pass program at unbounded geometry (the unpartitioned program), run."""

    ir: Any
    mapping: Any
    nodes: Dict[int, torch.Tensor]
    perceptron_of: Dict[str, int]


def network_relation(instance: Instance, ref: Reference, leak: Optional[MembraneLeak] = None,
                     ) -> Tuple[str, int, int, Optional[Tuple[int, int, int]]]:
    """``(claim, windows, mismatches, first (perceptron, sample, neuron))``: the identity program against N.

    Measured where Proposition 2 speaks: judged where it claims N, reported but never judged where its
    claim is conditional on the data-dependent H2-H4. Outside it (cascaded TTFS's greedy schedule, analytical
    TTFS's real-valued activations) nothing is compared. Under a leak and on per-event cores N is run step by step, and
    judged."""
    stepped = leak is not None or instance.semantics in EVENT_SEMANTICS
    status = network.STEPWISE if stepped else network.claim(instance.semantics)
    if status == network.NOT_CLAIMED:
        return status, 0, 0, None
    law = ex.RUNS[instance.semantics].law
    want = (network.evaluate(instance, levels=None if law is None else program.law_levels(law)) if not stepped
            else stepwise.evaluate(instance, leak, stepwise.segments(ref.mapping, ref.ir, ref.perceptron_of)))
    got = ex.per_neuron(ref.ir, ref.nodes)
    windows, mismatches, first = 0, 0, None
    for layer in instance.network.neural_layers():
        index = ref.perceptron_of[layer.name]
        a = torch.from_numpy(network.observable(instance, want[layer.name]))
        b = got[index]
        if a.shape != b.shape:
            raise ex.CoverageError(f"layer {layer.name}: N shape {tuple(a.shape)} against {tuple(b.shape)}")
        differs = a != b
        windows += int(a.numel())
        mismatches += int(differs.sum())
        if first is None and bool(differs.any()):
            sample, neuron = (int(v) for v in torch.nonzero(differs)[0])
            first = (index, sample, neuron)
    return status, windows, mismatches, first


def compare(ref_ir, ref_nodes, dep_ir, dep_nodes) -> Tuple[int, int, Optional[Tuple[int, int, int]]]:
    """``(windows, mismatches, first divergent (perceptron, sample, neuron))`` at atol 0, every neuron."""
    want, got = ex.per_neuron(ref_ir, ref_nodes), ex.per_neuron(dep_ir, dep_nodes)
    if set(want) != set(got):
        raise ex.CoverageError(f"perceptrons differ: reference {sorted(want)}, deployment {sorted(got)}")
    windows, mismatches, first = 0, 0, None
    for index in sorted(want):
        a, b = want[index], got[index]
        if a.shape != b.shape:
            raise ex.CoverageError(f"perceptron {index}: shape {tuple(a.shape)} against {tuple(b.shape)}")
        differs = ~((a == b) | (torch.isnan(a) & torch.isnan(b)))
        windows += int(a.numel())
        mismatches += int(differs.sum())
        if first is None and bool(differs.any()):
            sample, neuron = (int(v) for v in torch.nonzero(differs)[0])
            first = (index, sample, neuron)
    return windows, mismatches, first


def decisions_changed(ref_nodes: Mapping[int, torch.Tensor], dep_nodes: Mapping[int, torch.Tensor]) -> Optional[int]:
    """The inputs whose largest program output moves between the two runs, None for a program of one output."""
    a, b = ref_nodes[-1], dep_nodes[-1]
    if a.shape != b.shape or a.shape[-1] < 2:
        return None
    return int((a.argmax(dim=-1) != b.argmax(dim=-1)).sum())
