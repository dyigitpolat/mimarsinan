"""The executors' kernels against exact integer arithmetic on every value where their output can change (condition
``kernels``).

Each kernel is a step function of one integer: the neuron update of the membrane, a window's count of its charge, the
readout law of the accumulator, a re-encode of a count, a grid read of a code. It is monotone, so it equals the integer
rule everywhere if it does at every step's edge, at the integer before it and at the ends of its range. The edges are
those of the program's own thresholds, laws, grids and window, and the functions called are the ones the executor
calls, under the settings the deployment's flow gives them. A declared leak bends the map of the membrane that a step
keeps, so the update is also run at every bend (``membrane_leak``)."""

from __future__ import annotations

import itertools
from typing import Any, List, Set, Tuple

import numpy as np
import torch

from mimarsinan.certification.program_check.declaration import SYNCHRONIZED_LIF, CheckDeclaration
from mimarsinan.certification.program_check.kernels.membrane_leak import leak_blocks, leaked
from mimarsinan.certification.program_check.report import ConditionResult, Violation
from mimarsinan.certification.program_check.view import ProgramView
from mimarsinan.mapping.support.neuron_thresholds import neuron_thresholds
from mimarsinan.spiking.segment_boundary import decode_segment_output_torch
from mimarsinan.spiking.spike_trains import uniform_spike_train

CONDITION = "kernels"


def differ(result: ConditionResult, rule: str, where: str, wrong: np.ndarray, points: np.ndarray, detail: str) -> None:
    if wrong.any():
        first = np.asarray(points)[np.flatnonzero(wrong.reshape(-1))[0] % np.asarray(points).size]
        result.add(Violation(CONDITION, rule, where, f"{int(wrong.sum())} of {wrong.size} points differ from the "
                             f"integer rule, first at {first}: {detail}"))


def thresholds_of(view: ProgramView) -> np.ndarray:
    """Every distinct threshold a placed neuron of the program holds."""
    held: Set[float] = set()
    for unit in view.units:
        for cv in unit.cores:
            if cv.placements:
                held.update(np.unique(neuron_thresholds(cv.core.threshold, cv.used_neurons,
                                                        int(cv.core.neurons_per_core))).tolist())
    return np.array(sorted(held), dtype=np.float64)


def _edges(theta: np.ndarray, start: float, steps: int, bound: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per threshold the charges at which its membrane ``start * theta + charge`` passes a multiple of it, the integers
    beside them and the ends of the range: ``(thresholds, charges, twice the membranes)``, integers where the lattice
    holds."""
    k = np.arange(0, steps + 2, dtype=np.float64)
    at = np.ceil(np.outer(theta, k) - start * theta[:, None])
    points = np.concatenate([at - 1, at, at + 1, np.full((len(theta), 1), -float(bound)),
                             np.full((len(theta), 1), float(bound))], axis=1)
    held = np.repeat(theta, points.shape[1])
    charge = points.reshape(-1)
    return held, charge, _twice(held, charge, start)


def _twice(held: np.ndarray, charge: np.ndarray, start: float) -> np.ndarray:
    """Twice the membrane of each threshold ``held`` after ``charge``."""
    return 2.0 * charge + 2.0 * start * held


def check_neuron_update(policy: Any, compare: str, view: ProgramView, declaration: CheckDeclaration, bound: int,
                        result: ConditionResult) -> None:
    """The update of ``policy``, the deployment's own: one step fires exactly where the integer membrane reaches the
    threshold, subtracts it, and then takes the declared leak from what is left; under integrate then emit a window
    emits ``clamp(floor(Q / theta), 0, T)`` spikes, one at most a cycle, and keeps the rest."""
    theta, start = thresholds_of(view), float(declaration.membrane_init)
    steps = int(declaration.window) if declaration.semantics == SYNCHRONIZED_LIF else 1
    held, charge, twice = _edges(theta, start, steps, bound)
    where = f"{len(theta)} thresholds"
    if not (np.array_equal(held, np.round(held)) and np.array_equal(twice, np.round(twice))):
        result.add(Violation(CONDITION, "update_lattice", where, "a threshold or a starting membrane is off the half "
                             "integer lattice, so the integer rule does not name its spikes"))
        return
    for held, charge in itertools.chain([(held, charge)], leak_blocks(theta, start, declaration.leak, bound)):
        _check_points(policy, compare, declaration, held, charge, where, result)


def _check_points(policy: Any, compare: str, declaration: CheckDeclaration, held: np.ndarray, charge: np.ndarray,
                  where: str, result: ConditionResult) -> None:
    """One window of the update from its declared start, at each threshold ``held`` and charge, against int64 rules."""
    start, window = float(declaration.membrane_init), int(declaration.window)
    gated = declaration.semantics == SYNCHRONIZED_LIF
    membrane, limit = _twice(held, charge, start).astype(np.int64), (2 * held).astype(np.int64)
    reach = membrane // limit if compare == "<=" else -(-membrane // limit) - 1
    want = np.clip(reach, 0, window if gated else 1)
    state = policy.make_state(1, len(held), torch.device("cpu"), torch.float64)
    threshold = torch.from_numpy(held)
    state["memb"] += start * threshold
    contribution = torch.from_numpy(charge).reshape(1, -1)
    fired: List[torch.Tensor] = []
    if gated:
        policy.integrate(state, contribution)
        fired = [policy.emit(state, threshold, thresholding_mode=compare, output_dtype=torch.float64).clone()
                 for _ in range(window)]
    else:
        fired = [policy.advance(state, contribution, threshold, thresholding_mode=compare,
                                output_dtype=torch.float64).clone()]
    spikes = torch.stack(fired)
    result.checked += len(held)
    count = spikes.sum(dim=0).numpy().reshape(-1)
    differ(result, "neuron_update", where, count != want, charge, "the spikes emitted")
    differ(result, "neuron_update", where, ~np.isin(spikes.numpy(), (0.0, 1.0)).all(axis=0).reshape(-1), charge,
           "a cycle emits other than zero or one spike")
    kept = leaked(membrane - want * limit, declaration.leak)
    differ(result, "neuron_update", where, 2 * state["memb"].numpy().reshape(-1) != kept, charge, "the membrane kept")


def check_reencode(declaration: CheckDeclaration, result: ConditionResult, spikes_per_step: int = 1) -> None:
    """Every count ``0..T`` survives its decode to a rate and its encode to a train, under every comb rotation, and a
    train holds zero or one spike in a step. A per-event neuron can count more than ``T`` spikes (``spikes_per_step`` in
    a step), and a segment boundary encodes such a count as ``T``."""
    window = int(declaration.window)
    counts = np.arange(window * spikes_per_step + 1)
    rotations = np.arange(4 * window) if declaration.dithered_encode else np.arange(1)
    rates = decode_segment_output_torch(torch.from_numpy(counts.astype(np.float64)), window)
    grid = rates.reshape(-1, 1).expand(-1, len(rotations)).clone()
    train = uniform_spike_train(grid, window, phase_dither=declaration.dithered_encode,
                                channels=torch.from_numpy(rotations) if declaration.dithered_encode else None)
    result.checked += grid.numel()
    points = np.repeat(counts, len(rotations))
    want = np.minimum(points, window)
    differ(result, "reencode", f"window {window}", train.sum(dim=0).numpy().reshape(-1) != want, points,
         "the spikes of the encoded count")
    differ(result, "reencode", f"window {window}", ~np.isin(train.numpy(), (0.0, 1.0)).all(axis=0).reshape(-1), points,
           "a step of a train holds other than zero or one spike")

