"""A split fan-in under a converter narrower than its sum (condition ``H6``, rule ``split_conversion``).

A fused core stands for several physical cores that each hold a part of a fan-in. Each converts the sum of its own rows,
while the program's law converts the whole sum once. The two agree where the converter holds every sum exactly. Where
it is narrower, each part is rounded on its own, so the chip computes another function than the program, and the
outputs depend on how the fan-in is cut. ``require_whole_conversions`` refuses such a plan by name.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

import numpy as np

from mimarsinan.certification.program_check.report import ConditionResult, StaticCheckReport, Violation
from mimarsinan.certification.program_check.view import ProgramView
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.support.conversion_groups import CONVERSION_ROWS, declared_conversion_rows
from mimarsinan.mapping.support.value_layouts import placement_value

RULE = "split_conversion"


class SplitConversionError(ToolchainRefusal, ValueError):
    """A built plan whose cores each convert a part of a fan-in by a converter narrower than the sum."""


def check_conversions(delta: ProgramView, row_levels: Callable[[Any, Any], np.ndarray], h6: ConditionResult) -> None:
    """Every tile whose rows lie on several physical cores, its law's converter against the largest sum it can form."""
    for unit in delta.units:
        for h, cv in enumerate(unit.cores):
            widths, law = getattr(cv.core, "fused_component_axons", None), getattr(cv.core, "readout_law", None)
            if law is None or widths is None or len(widths) < 2:
                continue
            levels = row_levels(unit, cv)
            weights = np.abs(np.asarray(cv.weights()[:cv.used_axons], dtype=np.float64))
            ends = np.cumsum(widths)
            for p in cv.placements:
                lo, hi = p.neuron_offset, p.neuron_offset + p.cols
                rows = np.flatnonzero(weights[:, lo:hi].any(axis=1))
                parts = len(np.unique(np.searchsorted(ends, rows, side="right")))
                if parts < 2:
                    continue
                h6.checked += 1
                sums = (weights[rows][:, lo:hi] * levels[rows][:, None]).sum(axis=0)
                held = placement_value(cv.core, "readout_law", lo, hi, value=law)
                narrow = (np.asarray(held.adc_shift) > 0) | (np.asarray(held.adc_levels) < sums)
                if narrow.any():
                    column = int(np.flatnonzero(narrow)[0])
                    h6.add(Violation("H6", RULE, f"unit {unit.index} ({unit.stage.name}) core {h} node {p.node} column "
                                     f"{p.col0 + column}", f"a sum of up to {sums[column]:.0f} over {parts} physical "
                                     f"cores and a converter of {int(held.adc_levels[column])} levels at step "
                                     f"{1 << int(held.adc_shift[column])}: each core converts its own part"))


def require_whole_conversions(report: Optional[StaticCheckReport], platform: Mapping[str, Any]) -> None:
    """Refuse a built plan the check found to split a conversion: it can claim no bit-exact outputs."""
    found = [] if report is None else [v for v in report.results["H6"].violations if v.rule == RULE]
    if not found:
        return
    rows = declared_conversion_rows(platform)
    groups = (f"readout_law.{CONVERSION_ROWS} is undeclared, so the plan does not say which inputs one conversion sums"
              if rows is None else f"readout_law.{CONVERSION_ROWS} {rows} is declared, and the pipeline's executors "
              "convert a whole sum once")
    raise SplitConversionError(
        f"the plan splits a fan-in over physical cores with a converter narrower than the sum ({found[0].where}: "
        f"{found[0].detail}). {groups}. Build the plan with readout_law.adc_bits at least as wide as the sum, and run "
        "it with the chip's converter on the array executor (chip_simulation.array_run), which converts per core")
