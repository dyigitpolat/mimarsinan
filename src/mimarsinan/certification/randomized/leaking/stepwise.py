"""The network N of an X3a instance run step by step in integers, with its declared membrane leak: what Theorem 1's
identity program computes under streamed LIF and under synchronized LIF with re-encoding.

A neuron's step adds its whole fan-in and its bias to the membrane, fires at the threshold, subtracts it and leaks.
Under streamed LIF a layer reads a layer of its own segment as emitted, step for step; every other input, and every
input under re-encoding, is the uniform train of the producer's count. No core, pass, relay or start step enters."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np

from mimarsinan.certification.randomized.instance import HOST, INPUT, STREAMED_LIF, Instance
from mimarsinan.certification.randomized.network import host_value
from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK, MembraneLeak
from mimarsinan.common.refusal import ToolchainRefusal


#: The windows on which the toolchain's encoder, defined in double precision, places every count's spikes as exact
#: arithmetic does. From 12 steps on a few counts have the same number of spikes with one of them a step later.
EXACT_ENCODER_WINDOW = 11


class StepwiseWindowError(ToolchainRefusal, ValueError):
    """A window longer than the ones this network encodes as the toolchain does."""


def uniform_train(counts: np.ndarray, T: int) -> np.ndarray:
    """``(T, *counts.shape)``: ``c`` spikes, each at the first step at or past its multiple of ``T / c``."""
    if T > EXACT_ENCODER_WINDOW:
        raise StepwiseWindowError(f"T={T}: the step-by-step network encodes windows of up to {EXACT_ENCODER_WINDOW}")
    steps = np.arange(T).reshape((T,) + (1,) * counts.ndim)
    due = np.minimum(steps * counts // T + 1, counts)
    return np.diff(due, axis=0, prepend=np.zeros((1,) + counts.shape, dtype=np.int64))


def leaked(membrane: np.ndarray, leak: Optional[MembraneLeak]) -> np.ndarray:
    if leak is None:
        return membrane
    if leak.form == SHIFT_LEAK:
        return membrane - (membrane >> leak.amount)
    return np.sign(membrane) * np.maximum(np.abs(membrane) - leak.amount, 0)


def segments(mapping: Any, ir: Any, perceptron_of: Mapping[str, int]) -> Dict[str, int]:
    """Each neural layer's segment in the identity program ``mapping``: the stage that runs its cores."""
    at = {int(sl.node_id): i for i, stage in enumerate(mapping.stages) if stage.kind == "neural"
          for sl in stage.output_map}
    layer_of = {index: name for name, index in perceptron_of.items()}
    return {layer_of[int(n.perceptron_index)]: at[int(n.id)] for n in ir.get_neural_cores()
            if n.perceptron_index is not None and int(n.perceptron_index) in layer_of}


def evaluate(instance: Instance, leak: Optional[MembraneLeak], segment_of: Mapping[str, int]) -> Dict[str, np.ndarray]:
    """``{layer name: (B, width) int64}`` window counts; ``segment_of`` gives each neural layer's segment."""
    net, T = instance.network, int(instance.timesteps)
    counts: Dict[str, np.ndarray] = {INPUT: np.asarray(instance.inputs, dtype=np.int64)}
    trains: Dict[str, np.ndarray] = {}
    for layer in net.layers:
        if layer.kind == HOST:
            read = np.concatenate([counts[s] for s in layer.sources], axis=1)
            counts[layer.name] = host_value(layer.op, read, T)
            continue
        read = np.concatenate([
            trains[s] if instance.semantics == STREAMED_LIF and segment_of.get(s) == segment_of[layer.name]
            else uniform_train(counts[s], T) for s in layer.sources], axis=2)
        charge = read @ np.asarray(layer.weights, dtype=np.int64).reshape(layer.width, -1).T
        charge += np.asarray(layer.bias, dtype=np.int64)
        membrane = np.zeros(charge.shape[1:], dtype=np.int64)
        fired = np.zeros_like(charge)
        for t in range(T):
            membrane += charge[t]
            fired[t] = membrane >= layer.theta
            membrane = leaked(membrane - layer.theta * fired[t], leak)
        trains[layer.name], counts[layer.name] = fired, fired.sum(axis=0)
    return counts
