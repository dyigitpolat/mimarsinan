"""The update of a per-event core against its integer rule for every input (condition ``kernels``).

One event of weight ``w`` maps the membrane ``m`` to ``sat(m + w)``; if that reaches the threshold the neuron spikes and
its membrane is zero. A step applies a neuron's own events in rank order, then the bias, then the leak. The run on source
names shows which operations the fold calls and what it gives them. Three checks show for every input that these
operations compute the rule:

- ``event_visits``: the only number an axon operation reads is its number of visits. The operation runs once for every
  number that an axon of the program can reach (``event_range``), and its record is that many copies of one block: they
  differ only in the visit that the events are compared with, and a block computes every neuron of every image apart.
- ``event_update``: the block is a step function of the integer ``m + w``, so it equals the rule everywhere if it does on
  both sides of every step, at the register's rails and at the ends of the range.
- ``absent_event``: a visit adds zero to a neuron without an own event, and a step may hold no event at all. At every
  membrane below the threshold where the result can change, both leave the membrane, but for the leak, and add no spike.
  Every membrane is below the threshold at every visit: at the window's start (checked), after an event without a spike,
  after a spike (zero) and after the leak, which moves it towards zero."""

from __future__ import annotations

import contextlib
from typing import Any, Iterator, NamedTuple, Optional, Tuple, cast

import numpy as np
import torch

from mimarsinan.certification.program_check.declaration import CheckDeclaration
from mimarsinan.certification.program_check.kernels.event_blocks import RecordedStep, record_findings
from mimarsinan.certification.program_check.kernels.membrane_leak import leaked
from mimarsinan.certification.program_check.kernels.neuron_update import CONDITION, differ, thresholds_of
from mimarsinan.certification.program_check.report import ConditionResult, Violation
from mimarsinan.certification.program_check.view import ProgramView
from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK
from mimarsinan.chip_simulation.names_seam import NamesRun, names_run_armed
from mimarsinan.models.nn.lif_kernels import MembraneRailTouchedError, measurement_plane
from mimarsinan.models.spiking.serial.refusals import count_ceiling

#: The most visits of an axon whose operations are recorded; the records grow with its square.
MOST_VISITS = 1024
#: The layout of the recorded step: images, cores, neurons, all different, so a result on other axes does not align.
IMAGES, CORES, NEURONS = 3, 2, 5
#: Membranes run in one call.
BLOCK = 1 << 18


class Rule(NamedTuple):
    """One event in int64 on the half-unit lattice (every value twice): the register's rails and the compare."""

    rails: Optional[Tuple[int, int]]
    strict: bool

    def event(self, memb: np.ndarray, delta: np.ndarray, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(spikes, the membrane kept)`` after one own event."""
        held = memb + delta if self.rails is None else np.clip(memb + delta, *self.rails)
        fired = held > theta if self.strict else held >= theta
        return fired.astype(np.int64), np.where(fired, 0, held)

    def step(self, memb: np.ndarray, weight: np.ndarray, events: np.ndarray, theta: np.ndarray,
             bias: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The own events of every neuron ``(images, cores, neurons)`` in rank order, each row's events adjacent."""
        spikes = np.zeros_like(memb)
        rows = [(weight[None, :, :, r], events[:, :, None, r]) for r in range(events.shape[-1])]
        for w, e in [*rows, (bias[None], np.ones_like(events[:, :, :1]))]:
            for occurrence in range(int(e.max(initial=0))):
                own = (e > occurrence) & (w != 0)
                fired, kept = self.event(memb, w, theta)
                spikes, memb = spikes + own * fired, np.where(own, kept, memb)
        return spikes, memb


def check_event_update(policy: Any, compare: str, view: ProgramView, declaration: CheckDeclaration, bound: int,
                       most: Optional[int], result: ConditionResult) -> None:
    """The three rules on ``policy``, the deployment's own, in and outside the measurement plane. ``most``: the most
    events an axon of the programs delivers in a step, None where the check derives none."""
    theta, start = thresholds_of(view), float(declaration.membrane_init)
    where, law = f"{len(theta)} thresholds", policy.soma_law
    twice, opens = 2.0 * theta, 2.0 * start * theta
    if not (np.array_equal(twice, 2 * np.round(theta)) and np.array_equal(opens, np.round(opens))):
        result.add(Violation(CONDITION, "update_lattice", where, "a threshold or a starting membrane is off the half "
                             "integer lattice, so the integer rule does not name its spikes"))
        return
    if most is None or most > MOST_VISITS:
        result.add(Violation(CONDITION, "visit_range", where, "an axon can deliver " + (
            "a number of events in a step that the plan does not bound" if most is None else
            f"{most} events in a step, more than the {MOST_VISITS} visits that the check records")))
        return
    rails = None if law.membrane_bounds is None else (int(2 * law.membrane_bounds[0]), int(2 * law.membrane_bounds[1]))
    rule = Rule(rails, compare == "<")
    below = opens <= twice if rule.strict else opens < twice
    inside = rails is None or bool(((opens >= rails[0]) & (opens <= rails[1])).all())
    if not (bool((theta > 0).all()) and bool(below.all()) and inside):
        result.add(Violation(CONDITION, "absent_event", where, f"a threshold is not positive, or a window that starts at "
                             f"{start} of it does not start below it inside the register: a visit without an event "
                             "could change such a neuron"))
        return
    limits = twice.astype(np.int64), bool((opens % 2 != 0).any()), int(bound)
    for plane in (contextlib.nullcontext, measurement_plane):
        with plane():
            _check_blocks(policy, compare, rule, limits[0], max(int(most), 1), where, result)
            for held, points in _points(*limits, rule, law.leak):
                _check_events(policy, compare, rule, held, points, where, result)
                _check_no_event(policy, compare, rule, held, points, where, result)


def _points(theta: np.ndarray, halves: bool, bound: int, rule: Rule, leak: Any) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Blocks of ``(threshold, membrane)``, both twice their value: under every threshold the membranes beside it, zero,
    the leak's nearest bends, the rails and the ends of the range, then under the largest one every bend of the leak."""
    low, high = (-2 * bound, 2 * bound) if rule.rails is None else rule.rails
    beside = np.arange(-2, 3) if halves else np.array([-2, 0, 2])
    period = 0 if leak is None else 2 * (1 << leak.amount if leak.form == SHIFT_LEAK else leak.amount)
    near = np.array([0, -period, period, low, high, -2 * bound, 2 * bound], dtype=np.int64)
    at = np.concatenate([theta[:, None], np.tile(near, (len(theta), 1))], axis=1)
    points = (at[:, :, None] + beside).reshape(len(theta), -1)
    yield np.repeat(theta, points.shape[1]), points.reshape(-1)
    if leak is None or leak.form != SHIFT_LEAK:
        return
    top = int(theta.max())
    first, last = max(low, -2 * bound) // period, min(high, top) // period
    for k in range(first, last + 1, BLOCK):
        bends = np.arange(k, min(k + BLOCK, last + 1), dtype=np.int64) * period
        points = (bends[:, None] + beside).reshape(-1)
        yield np.full(len(points), top), points


def _step(policy: Any, compare: str, memb: np.ndarray, weight: np.ndarray, events: np.ndarray, theta: np.ndarray,
          bias: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """One step of the deployment's policy from int64 values on the half-unit lattice: its counts and twice its
    membranes ``(images, cores, neurons)``."""
    held = torch.from_numpy(memb / 2.0).reshape(len(memb), -1).clone()
    count = policy.advance_events(
        {"memb": held}, torch.from_numpy(weight / 2.0), torch.from_numpy(events.astype(np.float64)),
        torch.from_numpy(theta / 2.0), hw_bias=None if bias is None else torch.from_numpy(bias / 2.0),
        thresholding_mode=compare, output_dtype=torch.float64)
    return count.numpy().reshape(memb.shape), 2.0 * held.numpy().reshape(memb.shape)


# -- one event ---------------------------------------------------------------------------------------------------------
def _check_events(policy: Any, compare: str, rule: Rule, theta: np.ndarray, points: np.ndarray, where: str,
                  result: ConditionResult) -> None:
    """One event, and one bias, that brings a membrane from zero to each point."""
    if policy.soma_law.asserts_no_saturation:
        assert rule.rails is not None
        touches = (points <= rule.rails[0]) | (points >= rule.rails[1])
        for k in np.unique(np.flatnonzero(touches)[[0, -1]] if touches.any() else []).astype(int).tolist():
            _check_refused(policy, compare, theta[k:k + 1], points[k:k + 1], where, result)
        theta, points = theta[~touches], points[~touches]
    memb, held, delta = np.zeros((1, 1, len(points)), dtype=np.int64), theta.reshape(1, -1), points.reshape(1, -1)
    spikes, kept = rule.event(memb, delta, held)
    kept = leaked(kept, policy.soma_law.leak)
    one = np.ones((1, 1, 1), dtype=np.int64)
    for what, got in (("an event", _step(policy, compare, memb, delta[..., None], one, held)),
                      ("the bias", _step(policy, compare, memb, 0 * delta[..., None], 0 * one, held, delta))):
        result.checked += len(points)
        differ(result, "event_update", where, got[0] != spikes, points / 2, f"the spikes of {what}")
        differ(result, "event_update", where, got[1] != kept, points / 2, f"the membrane that {what} leaves")


def _check_refused(policy: Any, compare: str, theta: np.ndarray, point: np.ndarray, where: str,
                   result: ConditionResult) -> None:
    """A register that refuses its rails refuses this membrane."""
    result.checked += 1
    try:
        _step(policy, compare, np.zeros((1, 1, 1), dtype=np.int64), point.reshape(1, 1, 1),
              np.ones((1, 1, 1), dtype=np.int64), theta.reshape(1, 1))
    except MembraneRailTouchedError:
        return
    result.add(Violation(CONDITION, "event_update", where, f"a membrane of {point[0] / 2} at a rail of its register is "
                         "not refused"))


def _check_no_event(policy: Any, compare: str, rule: Rule, theta: np.ndarray, points: np.ndarray, where: str,
                    result: ConditionResult) -> None:
    """Every membrane below its threshold, in a step without an event, beside an image with one, and at an event on an
    axon where the neuron's weight is zero."""
    low, high = (points.min(), points.max()) if rule.rails is None else rule.rails
    if policy.soma_law.asserts_no_saturation:
        low, high = low + 1, high - 1
    keep = (points <= theta if rule.strict else points < theta) & (points >= low) & (points <= high)
    theta, points = theta[keep].reshape(1, -1), points[keep]
    want = leaked(points, policy.soma_law.leak)
    memb = np.stack([points, 0 * points]).reshape(2, 1, -1)
    one = np.full((1, len(points), 1), 2, dtype=np.int64)
    events = lambda *held: np.array(held, dtype=np.int64).reshape(2, 1, 1)
    for what, weight, held in (("a step without an event", one, events(0, 0)),
                               ("an image without an event beside one with an event", one, events(0, 1)),
                               ("an event on an axon of weight zero", 0 * one, events(1, 1))):
        spikes, kept = _step(policy, compare, memb, weight, held, theta)
        result.checked += len(points)
        differ(result, "absent_event", where, spikes[0, 0] != 0, points / 2, f"the spikes after {what}")
        differ(result, "absent_event", where, kept[0, 0] != want, points / 2, f"the membrane after {what}")


# -- the visits --------------------------------------------------------------------------------------------------------
def _recorded_weights(theta: np.ndarray, most: int, rule: Rule, ceiling: int) -> np.ndarray:
    """Twice the weights ``(cores, neurons, axons)`` of the recorded step: rows of a positive weight, each after a row
    of weight -1, as long as no neuron can pass the count ceiling, then rows of weight zero; the last neuron of a core
    has weight zero on every row."""
    limit = theta // 2 if rule.rails is None else np.minimum(theta // 2, rule.rails[1] // 2 - theta // 2 - 1)
    size = np.maximum(limit // (2 + np.arange(theta.size).reshape(theta.shape) % 3), 1)[..., None]
    k = np.arange(most + 1)
    charge = np.cumsum(np.where(k % 2 == 1, k, 0) * size, axis=-1)
    positive = (k % 2 == 1) & (charge <= (ceiling - 2) * (theta[..., None] // 2))
    before = np.concatenate([positive[..., 1:], np.zeros_like(positive[..., :1])], axis=-1)
    weight = np.where(positive, 2 * size, np.where(before, -2, 0))
    weight[:, -1, :] = 0
    return weight


def _check_blocks(policy: Any, compare: str, rule: Rule, thresholds: np.ndarray, most: int, where: str,
                  result: ConditionResult) -> None:
    """One recorded step whose axon ``k`` is visited ``k`` times, for every ``k`` up to ``most``: the first image has
    ``k`` events, the second half of them, the third none."""
    theta = np.resize(thresholds, (CORES, NEURONS))
    k = np.arange(most + 1, dtype=np.int64)
    events = np.stack([k, k // 2, 0 * k])[:, None, :].repeat(CORES, axis=1)
    weight = _recorded_weights(theta, most, rule, count_ceiling(policy.soma_law))
    bias = weight[..., 1].copy()
    memb = np.zeros((IMAGES, CORES, NEURONS), dtype=np.int64)
    record = RecordedStep()
    with names_run_armed(cast(NamesRun, record)):
        spikes, kept = _step(policy, compare, memb, weight, events, theta, bias)
    result.checked += most + 1
    for rule_name, detail in record_findings(record, memb.shape, most):
        result.add(Violation(CONDITION, rule_name, where, detail))
    want, left = rule.step(memb, weight, events, theta, bias)
    neurons = np.arange(memb.size)
    differ(result, "event_update", where, spikes != want, neurons, f"the spikes of a step of 0 to {most} events a row")
    differ(result, "event_update", where, kept != leaked(left, policy.soma_law.leak), neurons,
           f"the membrane after a step of 0 to {most} events a row")
