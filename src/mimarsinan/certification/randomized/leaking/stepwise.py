"""The network N of an X3a instance run step by step in integers, with its declared membrane leak: what Theorem 1's
identity program computes under streamed LIF, on per-cycle and on per-event cores, and under synchronized LIF with
re-encoding.

A neuron's step adds its whole fan-in and its bias to the membrane, fires at the threshold, subtracts it and leaks.
Under streamed LIF a layer reads a layer of its own segment as emitted, step for step; every other input, and every
input under re-encoding, is the uniform train of the producer's count. On per-event cores a neuron takes the events of
its step one by one, in the order of its fan-in and the bias last, and a spike leaves its membrane at zero. No core,
pass, relay or start step enters."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from mimarsinan.certification.randomized.instance import (
    EVENT_SEMANTICS, HOST, INPUT, ODIN_LIF, STREAMED_LIF, Instance,
)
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


def event_step(membrane: np.ndarray, weights: np.ndarray, events: np.ndarray, bias: np.ndarray, theta: int,
               register: Optional[Tuple[int, int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """One step of per-event neurons ``(B, width)``: ``events`` ``(B, fan-in)`` spikes per input, each its own event.
    ``register``: the least and the greatest membrane, at which every event stops."""
    out, held = np.zeros_like(membrane), membrane.copy()
    for image, neuron in np.ndindex(*membrane.shape):
        own = [int(w) for w, e in zip(weights[neuron], events[image]) for _ in range(int(e)) if w]
        for w in own + [int(b) for b in bias[neuron:neuron + 1] if b]:
            held[image, neuron] += w
            if register is not None:
                held[image, neuron] = min(max(held[image, neuron], register[0]), register[1])
            if held[image, neuron] >= theta:
                out[image, neuron] += 1
                held[image, neuron] = 0
    return out, held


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
        streams = instance.semantics in (STREAMED_LIF, *EVENT_SEMANTICS)
        read = np.concatenate([
            trains[s] if streams and segment_of.get(s) == segment_of[layer.name]
            else uniform_train(np.minimum(counts[s], T), T) for s in layer.sources], axis=2)
        weights = np.asarray(layer.weights, dtype=np.int64).reshape(layer.width, -1)
        bias = np.asarray(layer.bias, dtype=np.int64)
        charge = read @ weights.T + bias
        membrane = np.zeros(charge.shape[1:], dtype=np.int64)
        fired = np.zeros_like(charge)
        for t in range(T):
            if instance.semantics in EVENT_SEMANTICS:
                fired[t], membrane = event_step(membrane, weights, read[t], bias, int(layer.theta),
                                                (0, 255) if instance.semantics == ODIN_LIF else None)
                membrane = leaked(membrane, leak)
                continue
            membrane += charge[t]
            fired[t] = membrane >= layer.theta
            membrane = leaked(membrane - layer.theta * fired[t], leak)
        trains[layer.name], counts[layer.name] = fired, fired.sum(axis=0)
    return counts
