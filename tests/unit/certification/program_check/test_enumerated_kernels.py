"""The executors' kernels at every step of their output (condition ``kernels``): equal to the integer rule on clean
kernels, and one seeded fault per rule is caught at the step where it departs."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import mimarsinan.models.nn.activations.integer_law as integer_law
import mimarsinan.models.spiking.cycle_policy as cycle_policy
from mimarsinan.certification.program_check.report import ESTABLISHED, ConditionResult
from mimarsinan.certification.program_check.kernels import integer_law as law_kernels
from mimarsinan.certification.program_check.kernels import neuron_update as kernels
from mimarsinan.certification.randomized.instance import STREAMED_LIF, SYNCHRONIZED_LIF, VALUE
from mimarsinan.models.nn.activations.integer_law import apply_law_int64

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

    assert "kernel_error" in _rules(_kernels(VALUE, (law_kernels, "apply_law", refused)))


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
