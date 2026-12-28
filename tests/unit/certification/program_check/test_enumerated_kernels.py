"""The executors' kernels at every step of their output (condition ``kernels``): equal to the integer rule on clean
kernels, and one seeded fault per rule is caught at the step where it departs."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

import mimarsinan.models.nn.activations.integer_law as integer_law
import mimarsinan.models.spiking.cycle_policy as cycle_policy
from mimarsinan.certification.program_check.report import ESTABLISHED, ConditionResult
from mimarsinan.certification.program_check.kernels import integer_law as law_kernels
from mimarsinan.certification.program_check.kernels import membrane_leak as leak_kernels
from mimarsinan.certification.program_check.kernels import neuron_update as kernels
from mimarsinan.certification.program_check.view import build_view
from mimarsinan.certification.randomized.arms import ON_LEAK_SHIFT, ON_LEAK_STEP
from mimarsinan.certification.randomized.instance import STREAMED_LIF, SYNCHRONIZED_LIF, VALUE
from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK, STEP_LEAK, MembraneLeak
from mimarsinan.models.nn.activations.integer_law import apply_law_int64
from mimarsinan.models.spiking.membrane_leak import apply_membrane_leak

from unit.certification.program_check import source_run_vehicles as S


def _rules(result) -> set:
    return {v.rule for v in result.violations}


def _kernels(semantics, *patches):
    with S.patched(*patches):
        return S.executor_results(S.deployments(semantics)[1])["kernels"]


@pytest.mark.parametrize("semantics", S.COVERED)
def test_clean_kernels_equal_the_integer_rule(semantics):
    result = _kernels(semantics)
    assert result.status == ESTABLISHED and result.checked > 50 and "equal the integer rule" in result.note


@pytest.mark.parametrize("law", [(3, 40, 4, -7, 7), (5, -13, 0, -3, 9), (1, 0, 3, 0, 15), (-2, 5, 2, -5, 5),
                                 (0, 9, 1, -2, 2)])
def test_the_edges_hold_every_step_of_a_law(law):
    """Between two neighbouring points of the enumeration the law is constant: no step is missed."""
    bound = 400
    m0, bias, shift, lo, hi = law
    points = np.unique(law_kernels._law_edges(m0, bias, shift, lo, hi, bound))
    acc = np.arange(-bound, bound + 1)
    codes = apply_law_int64(acc, m0=m0, bias=bias, shift=shift, lo=lo, hi=hi)
    steps = np.flatnonzero(np.diff(codes))
    assert set(acc[steps]) | set(acc[steps + 1]) <= set(points)


def test_the_edges_of_a_law_that_steps_at_every_accumulator_stay_between_its_clamps():
    """Random laws of a scale of at least one, both signs: no step of the full range is missed, and the points are those
    the clamps leave free, not the range."""
    rng = np.random.default_rng(20261228)
    for _ in range(400):
        shift = int(rng.integers(0, 5))
        m0 = int(rng.choice((-1, 1)) * rng.integers(1 << shift, 6 << shift))
        bias, lo = int(rng.integers(-900, 900)), int(rng.integers(-40, 20))
        hi, bound = lo + int(rng.integers(0, 40)), 700
        points = law_kernels._law_edges(m0, bias, shift, lo, hi, bound)
        acc = np.arange(-bound, bound + 1)
        steps = np.flatnonzero(np.diff(apply_law_int64(acc, m0=m0, bias=bias, shift=shift, lo=lo, hi=hi)))
        assert set(acc[steps]) | set(acc[steps + 1]) | {-bound, bound} <= set(points), (m0, bias, shift, lo, hi)
        assert len(points) == len(set(points.tolist())) and np.abs(points).max() == bound
    assert len(law_kernels._law_edges(9, 5, 2, -7, 7, 1 << 40)) < 20


def test_the_edges_hold_every_step_of_a_window():
    theta, window = np.array([1.0, 4.0, 7.0]), 5
    held, charge, twice = kernels._edges(theta, 0.5, window, 100)
    for value in theta:
        mine = charge[held == value]
        q = np.arange(-100, 101)
        counts = np.clip((2 * q + value) // (2 * value), 0, window)
        steps = np.flatnonzero(np.diff(counts))
        assert set(q[steps]) | set(q[steps + 1]) <= set(mine)
    assert np.array_equal(twice, 2 * charge + held)


@pytest.mark.parametrize("start", [0.0, 0.5])
@pytest.mark.parametrize("leak", [MembraneLeak(SHIFT_LEAK, 1), MembraneLeak(SHIFT_LEAK, 3), MembraneLeak(STEP_LEAK, 1),
                                  MembraneLeak(STEP_LEAK, 40)])
def test_the_edges_hold_every_step_of_a_leak(leak, start):
    """Between two neighbouring points the membrane kept moves by one line: no break of the leak's map is missed."""
    bound, theta = 300, np.array([4.0, 7.0])
    blocks = list(leak_kernels.leak_blocks(theta, start, leak, bound))
    held = np.concatenate([b[0] for b in blocks])
    charge = np.concatenate([b[1] for b in blocks])
    q = np.arange(-bound, bound + 1 - int(theta[0]))
    twice = 2 * q + int(2 * start * theta[0])
    kept = leak_kernels.leaked(twice - 2 * int(theta[0]) * (twice >= 2 * theta[0]), leak)
    bends = np.flatnonzero(np.diff(np.diff(kept))) + 1
    assert len(bends) >= 2 and set(q[bends]) <= set(charge[held == theta[0]])


@pytest.mark.parametrize("leak", [MembraneLeak(SHIFT_LEAK, 1), MembraneLeak(SHIFT_LEAK, 4), MembraneLeak(SHIFT_LEAK, 31),
                                  MembraneLeak(STEP_LEAK, 1), MembraneLeak(STEP_LEAK, 77)])
def test_the_leaks_integer_law_is_the_toolchain_s_on_the_half_unit_lattice(leak):
    twice = np.arange(-4097, 4098, dtype=np.int64)
    memb = torch.from_numpy(twice / 2.0)
    apply_membrane_leak(memb, leak)
    assert np.array_equal(2 * memb.numpy(), leak_kernels.leaked(twice, leak))


def _towards_zero(memb, leak):
    """A division in place of the arithmetic shift: it rounds a negative membrane the other way."""
    memb.sub_(torch.trunc(memb * 2.0 ** -leak.amount))


def _far_membranes_unleaked(memb, leak):
    held = memb.clone()
    apply_membrane_leak(memb, leak)
    memb.copy_(torch.where(held.abs() > 40_000, held, memb))


def _past_zero(memb, leak):
    memb.sub_(torch.sign(memb) * leak.amount)


@pytest.mark.parametrize("form, fault", [(SHIFT_LEAK, _towards_zero), (SHIFT_LEAK, _far_membranes_unleaked),
                                         (STEP_LEAK, _past_zero)])
def test_a_leak_off_its_integer_law_is_caught(form, fault):
    import mimarsinan.models.spiking.lif_core_step as lif_core_step

    arm = {SHIFT_LEAK: ON_LEAK_SHIFT, STEP_LEAK: ON_LEAK_STEP}[form]
    deployment = S.leaking(arm, STREAMED_LIF)[0]
    assert S.executor_results(deployment)["kernels"].status == ESTABLISHED
    with S.patched((lif_core_step, "apply_membrane_leak", fault)):
        result = S.executor_results(deployment)["kernels"]
    assert _rules(result) == {"neuron_update"} and "the membrane kept" in result.violations[0].detail


def _strict_fire(memb, threshold, *, thresholding_mode, firing_mode, output_dtype=None):
    """Fires past the threshold and not at it: the tie rule of the other compare."""
    fired = (threshold < memb).to(memb.dtype)
    memb.sub_(fired * threshold)
    return fired


@pytest.mark.parametrize("semantics", [STREAMED_LIF, SYNCHRONIZED_LIF])
def test_a_neuron_update_that_loses_a_tie_is_caught(semantics):
    import mimarsinan.models.spiking.lif_core_step as lif_core_step

    result = _kernels(semantics, (lif_core_step, "lif_fire_and_reset", _strict_fire),
                      (cycle_policy, "lif_fire_and_reset", _strict_fire))
    assert "neuron_update" in _rules(result), result.note


def test_a_reencode_that_drops_a_half_count_is_caught():
    import mimarsinan.chip_simulation.recording.spike_modes as spike_modes

    def truncated(counts):
        return torch.floor(counts.to(torch.float64) - 1e-9)

    assert "reencode" in _rules(_kernels(STREAMED_LIF, (spike_modes, "comb_round", truncated)))


def _result() -> ConditionResult:
    return ConditionResult("kernels", ESTABLISHED)


def _laws(monkeypatch, column) -> ConditionResult:
    monkeypatch.setattr(law_kernels, "distinct_columns", lambda view: np.array([column], dtype=np.int64))
    result = _result()
    law_kernels.check_laws(None, 200, result)
    assert result.checked
    return result


def test_a_law_that_rounds_ties_to_even_is_caught(monkeypatch):
    """A column with a shift reaches ties; the shift of a whole ratio, as the random programs have, reaches none."""
    column = [3, 1, 2, -9, 9, 0, 1000]
    assert not _laws(monkeypatch, column).violation_count
    monkeypatch.setattr(integer_law, "round_half_away", torch.round)
    assert _rules(_laws(monkeypatch, column)) == {"value_law"}


def test_a_converter_that_truncates_is_caught(monkeypatch):
    column = [1, 0, 0, -100, 100, 2, 31]
    assert not _laws(monkeypatch, column).violation_count
    monkeypatch.setattr(law_kernels, "adc", lambda acc, shift, levels: torch.floor(acc / 4) * 4)
    assert "converter" in _rules(_laws(monkeypatch, column))


def test_a_grid_read_off_by_one_code_is_caught():
    def shifted(values, step, *, where, offset=None):
        return integer_law.grid_codes(values, step, where=where, offset=offset) + 1

    assert "grid_read" in _rules(_kernels(VALUE, (law_kernels, "grid_codes", shifted)))


def test_a_kernel_that_raises_is_named():
    def refused(*args, **kwargs):
        raise ValueError("no law")

    result = _kernels(VALUE, (law_kernels, "apply_law", refused))
    assert {v.rule for v in result.undecided} == {"kernel_error"} and not result.violations


def test_a_threshold_off_the_half_integers_leaves_the_kernel_open():
    """The integer rule names no spikes there, so nothing is compared."""
    deployment = S.deployments(STREAMED_LIF)[1]
    result = ConditionResult("kernels", ESTABLISHED)
    view = build_view(copy.deepcopy(deployment.identity), foreign=-7)
    for core in (cv.core for unit in view.units for cv in unit.cores):
        core.threshold = 2.25
    kernels.check_neuron_update(None, "<=", view, deployment.declaration, 100, result)
    assert {v.rule for v in result.undecided} == {"update_lattice"} and not result.checked


def test_the_fold_of_a_per_event_core_stays_assumed_by_name():
    import dataclasses

    from mimarsinan.certification.program_check.report import ASSUMED_CONDITION
    from mimarsinan.certification.program_check.check import evidence

    deployment = S.deployments(STREAMED_LIF)[0]
    view = S.build_view(deployment.program, foreign=-6)
    result = _result()
    probe = object.__new__(evidence.LifProbe)
    evidence.check_kernels((deployment.program, view, {}), probe, dataclasses.replace(
        deployment.declaration, firing_granularity="per_event"), result, {})
    assert result.status == ASSUMED_CONDITION and "events" in result.note
