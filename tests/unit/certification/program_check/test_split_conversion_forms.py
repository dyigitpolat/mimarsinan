"""The ``split_conversion`` rule of ``H6``: a fan-in split over physical cores needs a converter that holds its whole
sum, or each core rounds its own part and the chip computes another function than the program."""

from __future__ import annotations

import pytest

from mimarsinan.certification.program_check.report import ESTABLISHED, FAILED, VACUOUS
from mimarsinan.certification.program_check.unit_forms.conversions import (
    SplitConversionError, require_whole_conversions,
)
from mimarsinan.mapping.support.host_kernel_evaluation import PER_SAMPLE, declare_host_kernel_evaluation
from mimarsinan.models.nn.activations.integer_law import grid_levels

from unit.certification.program_check import programs as P
from unit.certification.program_check import unit_vehicles as UV
from unit.certification.program_check.source_run_vehicles import VALUE_EXECUTOR
from unit.chip_simulation.value_run.integer_programs import residual_block_net
from unit.mapping.lanes.lane_programs import build_lane_program, lane_platform
from unit.mapping.pipelined_multiplexing import vehicles as V

#: The first layer of the network reads 27 rows, the wider ones 72 to 288, so cores of 64 rows split them.
SPLIT, WHOLE = V.cores(64, axons=64), V.cores(64, axons=512)


def _program(adc_bits: int, *, untiled: bool = False):
    platform = lane_platform(["L", "E"], activation_bits=4, readout_law=dict(V.LAW, adc_bits=adc_bits))
    axons, neurons = (1 << 20, 1 << 20) if untiled else (512, 64)
    return build_lane_program(residual_block_net(), (3, 8, 8), num_classes=10, platform=platform, weight_bits=4,
                              max_axons=axons, max_neurons=neurons, hardware_bias=True)


def _strict(adc_bits: int, cores):
    """The whole check on source names, against the IR mapped without core limits, host ops one sample at a time."""
    program, untiled = _program(adc_bits), _program(adc_bits, untiled=True)
    for ir in (program.ir, untiled.ir):
        declare_host_kernel_evaluation(ir, PER_SAMPLE)
    return P.run(V.build(program.ir, cores, None), program.ir, UV.value_decl(cores), unbounded_ir=untiled.ir,
                 executor=VALUE_EXECUTOR)


def _check(program, cores):
    return P.run(V.build(program.ir, cores, None), program.ir, UV.value_decl(cores))


@pytest.fixture(scope="module")
def exact():
    return _program(32)


@pytest.fixture(scope="module")
def widest(exact) -> int:
    """The bits of the widest sum of the network, read off the laws an exact converter takes."""
    levels = max(int(n.readout_law.adc_levels.max()) for n in exact.ir.get_neural_cores())
    return next(b for b in range(2, 40) if grid_levels(b) == levels)


def test_a_converter_that_holds_the_whole_sum_is_established_on_split_cores(exact, widest):
    for program in (exact, _program(widest)):
        report = _check(program, SPLIT)
        h6 = report.results["H6"]
        assert (h6.status, h6.violation_count) == (ESTABLISHED, 0) and h6.checked > 0
        assert report.established("theorem1"), report.failures_by_condition()
        require_whole_conversions(report, {"readout_law": {"adc_bits": widest}})


def test_a_converter_one_bit_narrower_than_a_split_sum(widest):
    """The seeded fault: one bit less than the widest sum. The rule names it, and the plan is refused by name."""
    report = _check(_program(widest - 1), SPLIT)
    h6 = report.results["H6"]
    assert h6.status == FAILED and {v.rule for v in h6.violations} == {"split_conversion"}
    assert not report.established("theorem1")
    with pytest.raises(SplitConversionError, match="conversion_rows is undeclared") as refusal:
        require_whole_conversions(report, {"readout_law": {"adc_bits": widest - 1}})
    assert "array_run" in str(refusal.value)
    with pytest.raises(SplitConversionError, match="conversion_rows 64 is declared"):
        require_whole_conversions(report, {"readout_law": {"adc_bits": widest - 1, "conversion_rows": 64}})


def test_a_narrow_converter_on_cores_that_hold_the_whole_fan_in_is_established():
    """One core converts one sum: the program's law is the chip's, however narrow."""
    report = _check(_program(6), WHOLE)
    assert report.established("theorem1"), report.failures_by_condition()


@pytest.mark.parametrize("cores,status", [(SPLIT, ESTABLISHED), (WHOLE, VACUOUS)], ids=["split", "whole"])
def test_a_plan_with_an_exact_converter_reaches_the_strict_result(cores, status):
    """The conversion rule stands beside the strict result: it withholds nothing from a plan whose converter holds
    every sum, its fan-in split over cores or not."""
    report = _strict(32, cores)
    assert report.verified_for_every_input("theorem1"), report.open_reasons("theorem1")
    assert report.results["H6"].status == status
    require_whole_conversions(report, {"readout_law": {"adc_bits": 32}})


def test_a_refused_split_conversion_is_no_strict_result_and_is_named(widest):
    """The names run cannot see it, because the reference executor converts the whole sum once: only the rule does."""
    report = _strict(widest - 1, SPLIT)
    assert report.failures_by_condition() == {"H6": report.results["H6"].violation_count}
    assert all(report.results[name].status == ESTABLISHED for name in ("source-names", "value-flow", "kernels"))
    assert not report.verified_for_every_input("theorem1") and "H6 failed" in report.open_reasons("theorem1")
    assert not report.certificate_records()[0]["passed"]
    with pytest.raises(SplitConversionError, match="splits a fan-in over physical cores"):
        require_whole_conversions(report, {"readout_law": {"adc_bits": widest - 1}})


def test_a_check_that_did_not_run_refuses_nothing_here():
    require_whole_conversions(None, {})
