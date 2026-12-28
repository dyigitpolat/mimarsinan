"""The three executor conditions of a deployment, established for every input: its executors deliver to every core what
the program says it reads (``source-names``), no value steers them (``value-flow``), and their kernels are the integer
rules (``kernels``)."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Set, Tuple

import torch

from mimarsinan.certification.program_check.declaration import PER_EVENT, CheckDeclaration
from mimarsinan.certification.program_check.report import (
    ASSUMED_CONDITION, ESTABLISHED, ConditionResult, Violation,
)
from mimarsinan.certification.program_check.kernels.neuron_update import check_neuron_update, check_reencode
from mimarsinan.certification.program_check.kernels.integer_law import check_grids, check_laws
from mimarsinan.certification.program_check.source_run.lif_probe import Channels, LifProbe
from mimarsinan.certification.program_check.source_run.names import IMAGES, RAW_INPUT
from mimarsinan.certification.program_check.source_run.probe import ProgramProbe
from mimarsinan.certification.program_check.value_flow.recorder import ValueRecorder, recorded
from mimarsinan.certification.program_check.source_run.run import (
    RUN_ERRORS, DeployedExecutor, check_source_names,
)
from mimarsinan.certification.program_check.view import ProgramView

NAMES, FLOW, KERNELS = "source-names", "value-flow", "kernels"
Programs = Mapping[str, Tuple[Any, ProgramView, Dict[int, Any]]]
#: The label of the reference program among the programs run.
REFERENCE = "single pass"


def record_value_flow(probe: ProgramProbe) -> Tuple[ValueRecorder, Optional[str]]:
    """One program run once with its own kernels, every operation on a value recorded, and the error that ended the run.
    The input is zero: no operation the recorder admits depends on it."""
    x = torch.zeros((probe.names.slots * IMAGES, probe.names.widths[RAW_INPUT]), dtype=torch.float64)
    error = None
    with recorded(x) as recorder, torch.no_grad():
        try:
            probe.flow(x)
        except RUN_ERRORS as exc:
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
    return recorder, error


def check_value_flow(runs: Mapping[str, Tuple[ValueRecorder, Optional[str]]], result: ConditionResult,
                     counts: Dict[str, Any]) -> None:
    """Every program's recorded run (``record_value_flow``): the operations on values that no declaration covers."""
    moves = kernels = 0
    sites: Set[str] = set()
    for label, (recorder, error) in runs.items():
        if error is not None:
            result.add(Violation(FLOW, "run_error", label, error))
        moves += recorder.moves
        kernels += sum(recorder.kernels.values())
        result.checked += recorder.moves + sum(recorder.kernels.values()) + sum(recorder.numbers.values())
        for (module, function, what), n in sorted(recorder.undeclared.items()):
            result.add(Violation(FLOW, "undeclared_operation", f"{label} {module} {function}", f"{what} applied to a "
                                 f"value {n} time(s): neither a copy nor a declared kernel's"))
        sites |= {f"{module}:{function}" for module, function, _ in recorder.numbers}
    counts.update(value_moves=moves, value_kernel_operations=kernels, value_number_sites=sorted(sites))
    if not result.violation_count:
        result.note = (f"{moves} copies and {kernels} kernel operations on values, no value in the control flow but at "
                       f"{len(sites)} site(s) that refuse or print")


def check_kernels(program: Tuple[Any, ProgramView, Dict[int, Any]], probe: ProgramProbe, declaration: CheckDeclaration,
                  result: ConditionResult, counts: Dict[str, Any]) -> None:
    """The kernels the reference program's run was given, enumerated at the program's own constants."""
    view, bound = program[1], int(counts.get("h8_charge_bound", 0)) + 1
    try:
        if isinstance(probe, LifProbe):
            if declaration.firing_granularity == PER_EVENT:
                result.status = ASSUMED_CONDITION
                result.note = ("not enumerated: the fold of a per-event core reads the events of a whole step, and that "
                               "events of other neurons and images change nothing is a separate condition")
                return
            policy, compare = probe.policy
            if policy is not None:
                check_neuron_update(policy, compare, view, declaration, bound, result)
            check_reencode(declaration, result)
        else:
            counts["kernel_law_columns"] = check_laws(view, bound, result)
            widest = max(probe.names.base.values()) + max(probe.names.widths.values()) + 1
            counts["kernel_wires"] = check_grids(view, probe.read, widest, bound, result)
    except RUN_ERRORS as exc:
        result.add(Violation(KERNELS, "kernel_error", REFERENCE, f"{type(exc).__name__}: {str(exc)[:300]}"))
    if not result.violation_count:
        result.note = f"{result.checked} kernel points equal the integer rule"


def check_executor(programs: Programs, declaration: CheckDeclaration, executor: Optional[DeployedExecutor],
                   results: Dict[str, ConditionResult], counts: Dict[str, Any],
                   channels: Optional[Channels] = None) -> None:
    """Fill the three conditions; all stay assumed, with the reason, where no run on source names speaks. Each program's
    two runs follow each other on one executor, which is dropped before the next program's: the caches of a program of
    tens of thousands of passes take gigabytes."""
    flows: Dict[str, Tuple[ValueRecorder, Optional[str]]] = {}

    def follow(label: str, probe: ProgramProbe) -> None:
        flows[label] = record_value_flow(probe)
        probe.release(readings=label == REFERENCE)

    probes = check_source_names(programs, declaration, executor, results[NAMES], counts, channels, after=follow)
    if not probes:
        for name in (FLOW, KERNELS):
            results[name].status, results[name].note = ASSUMED_CONDITION, results[NAMES].note
        return
    for name in (FLOW, KERNELS):
        results[name].status = ESTABLISHED
    check_value_flow(flows, results[FLOW], counts)
    check_kernels(programs[REFERENCE], probes[REFERENCE], declaration, results[KERNELS], counts)
