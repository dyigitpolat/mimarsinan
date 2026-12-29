"""A pass that runs in level units, read a second time as it is placed.

The pass's own cores are what the chip loads, within the declared budget; its level units are what the executors run,
each on a private pool. The views and the run on source names read the level units, so the pass's cores are held here to
the same single-pass plan: every neuron placed once with its fan-in, bias and stored values (``tiles``, ``H1-theta``,
``H6``, ``laws``), its outputs and banks (``tiles``), each pass after the passes it reads and no core cycle (``H9``,
``R6``), and resident content (``H10``)."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict

import numpy as np

from mimarsinan.certification.program_check.executor import check_order
from mimarsinan.certification.program_check.reads import check_banks
from mimarsinan.certification.program_check.report import ConditionResult
from mimarsinan.certification.program_check.residency import check_resident_units
from mimarsinan.certification.program_check.tiles import sweep, wiring
from mimarsinan.certification.program_check.view import ProgramView, build_view


def runs_level_units(program: Any) -> bool:
    return any(getattr(stage, "retimed_level_stages", None) for stage in program.stages if stage.kind == "neural")


def check_placed_passes(program: Any, iota: ProgramView, identity: Any, results: Dict[str, ConditionResult], *,
                        row_levels: Callable[[Any, Any], np.ndarray], include_bias: bool, residency: bool) -> None:
    """Every pass of a program with level units against the identity program ``iota``, by its own cores; nothing to do
    where every pass runs as it is placed."""
    if not runs_level_units(program):
        return
    placed = build_view(program, foreign=-8, placed=True)
    facts = sweep(placed, iota, results, row_levels=row_levels, include_bias=include_bias)
    wiring(dataclasses.replace(placed, hosts=[]), iota, program, identity, facts.width, results["tiles"])
    check_banks(placed, results["tiles"], {})
    check_order(program, placed, facts, results["H9"], results["R6"])
    if residency:
        check_resident_units(placed, results["H10"])
