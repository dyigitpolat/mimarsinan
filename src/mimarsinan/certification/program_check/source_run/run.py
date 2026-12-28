"""The run on source names (condition ``source-names``): the reference executor of a deployment runs its program and
its single-pass plan once, on names in place of values, and every name a core receives is compared with what the
program says that core reads.

An executor whose control flow reads no value (condition ``value-flow``) moves every input as it moves these names, so
one run speaks for every input. The names cross the executor's own store, assemble, carry, encode seam and gather, and
the stand-ins of ``chip_simulation/names_seam`` sit after the gather in the branch a deployment runs. Two images per
input slot are run, each name stating its row. Under integrate then emit the arrival steps of one source differ between
a pass and the single-pass plan, so there the condition is on windows: every row receives each step of one train of its
source once."""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, cast

import numpy as np
import torch
import torch.nn as nn

from mimarsinan.certification.program_check.declaration import (
    EXACT_INTEGER_REACH, PER_EVENT as EVENT_GRANULARITY, STREAMED_LIF, SYNCHRONIZED_LIF, VALUE_INTEGER,
    WINDOWED_LIF, CheckDeclaration,
)
from mimarsinan.certification.program_check.report import ASSUMED_CONDITION, ConditionResult, Violation
from mimarsinan.certification.program_check.source_run.copies import executed_copy
from mimarsinan.certification.program_check.source_run.lif_probe import (
    GATED, PER_CYCLE, PER_EVENT, Channels, LifProbe, leak_tag,
)
from mimarsinan.certification.program_check.source_run.names import (
    RAW_INPUT, SourceNameRefusal, SourceNames, node_widths,
)
from mimarsinan.certification.program_check.source_run.probe import CONDITION, ProgramProbe
from mimarsinan.certification.program_check.source_run.value_probe import ValueProbe
from mimarsinan.certification.program_check.view import ProgramView
from mimarsinan.chip_simulation.names_seam import NamesRun, names_run_armed
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.support.wavefront_stages import program_slots

#: The semantics whose reference executor carries the stand-ins.
COVERED = (VALUE_INTEGER, STREAMED_LIF, WINDOWED_LIF, SYNCHRONIZED_LIF)
#: What an executor raises when a program or a move breaks on names: recorded as a failure by name, never a pass.
RUN_ERRORS = (ToolchainRefusal, ArithmeticError, AssertionError, AttributeError, LookupError, RuntimeError, TypeError,
              ValueError)
#: Bits a value name leaves free for the marks of the entry snap and the payload codes.
MARK_BITS = 3
#: Bits a spiking name leaves free below its float32 reach, so a wire transcode keeps two names apart.
TRANSCODE_BITS = 2


@dataclass(frozen=True)
class DeployedExecutor:
    """The reference executor a deployment reads: ``flow(program)`` builds it on a program as the deployment does."""

    flow: Callable[[Any], nn.Module]


def not_covered(declaration: CheckDeclaration, executor: Optional[DeployedExecutor]) -> str:
    """Why no run on source names speaks for this deployment, empty where one does."""
    if executor is None:
        return "no executor given"
    if declaration.semantics not in COVERED:
        return f"the {declaration.semantics} executor carries no stand-ins for its kernels"
    return ""


def _charge_bits(view: ProgramView) -> int:
    """The bit length of the largest weighted fan-in of one unit step, bias included."""
    worst = 1.0
    for unit in view.units:
        for cv in unit.cores:
            weights = np.asarray(cv.weights(), dtype=np.float64)
            if weights.size:
                worst = max(worst, float(np.abs(weights).sum(axis=0).max()))
    return int(np.ceil(worst)).bit_length()


def _reach_bits(dtype: str) -> int:
    return EXACT_INTEGER_REACH[dtype].bit_length() - 1


def names_of(program: Any, view: ProgramView, declaration: CheckDeclaration, *, readout: bool = False) -> SourceNames:
    """Names for every neuron of ``program``, exact in every format its executor holds or casts a value in.
    ``readout``: the final read adds each output neuron's membrane to its count, so ``T + 1`` names and the half step
    stand in one float32."""
    window = declaration.window if not declaration.value else 1
    if declaration.value:
        bits = _reach_bits("float64") - MARK_BITS
    else:
        steps = int(2 * window - 1).bit_length()
        bits = min(_reach_bits("float32") - (int(window + 1).bit_length() + 1 if readout else TRANSCODE_BITS),
                   _reach_bits("float64") - 1 - steps - max(_charge_bits(view), int(window).bit_length()))
    return SourceNames(node_widths(program, view), slots=program_slots(program.stages) or 1, window=window, bits=bits)


def _settings(label: str, probe: LifProbe, declaration: CheckDeclaration, result: ConditionResult) -> None:
    """``kernel_settings``: the discipline the executor ran and the settings of its neuron update are the declared
    ones."""
    want = (GATED if declaration.semantics == SYNCHRONIZED_LIF else
            PER_EVENT if declaration.firing_granularity == EVENT_GRANULARITY else PER_CYCLE)
    declared = {"window": declaration.window, "start": float(declaration.membrane_init),
                "carry": declaration.pass_transfer, "dithered": declaration.dithered_encode,
                "trains": declaration.cycle_accurate_trains, "leak": leak_tag(declaration.leak),
                "register": str(declaration.register)}
    if declaration.semantics == SYNCHRONIZED_LIF:
        declared.pop("carry")  # a reader of window counts replays no raster
    if probe.disciplines - {want}:
        result.add(Violation(CONDITION, "kernel_settings", label, f"the executor runs {sorted(probe.disciplines)}, the "
                             f"declaration owes {want!r}"))
    if len(probe.settings) > 1:
        result.add(Violation(CONDITION, "kernel_settings", label, "its units run under different settings"))
    for held in probe.settings:
        differ = {k: (dict(held)[k], v) for k, v in declared.items() if dict(held)[k] != v}
        if differ:
            result.add(Violation(CONDITION, "kernel_settings", label, f"runs {differ} (executed, declared)"))


def bare_flow(executor: DeployedExecutor, program: Any) -> nn.Module:
    """The deployment's executor of ``program`` from the raw input on: the host's input scaling precedes the program."""
    flow = executor.flow(program)
    if hasattr(flow, "preprocessor"):
        setattr(flow, "preprocessor", nn.Identity())
    return flow


def run_on_names(label: str, program: Any, view: ProgramView, deliveries: Dict[int, Any],
                 declaration: CheckDeclaration, executor: DeployedExecutor, result: ConditionResult,
                 channels: Optional[Channels] = None) -> ProgramProbe:
    """One program's run, its failures in ``result``; returns what stood in for the kernels."""
    copy, origin = executed_copy(program)
    flow = bare_flow(executor, copy)
    names = names_of(program, view, declaration, readout=bool(getattr(flow, "membrane_readout", False)))
    probe: ProgramProbe = ValueProbe(label, program, view, deliveries, names, result) if declaration.value else LifProbe(
        label, program, view, deliveries, names, result, declaration, channels)
    units = {id(u.stage): u for u in view.units}
    probe.units = {key: units[id(stage)] for key, stage in origin.items() if id(stage) in units}
    probe.executed, probe.flow = copy, flow
    try:
        with names_run_armed(cast(NamesRun, probe)), torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            probe.finish(flow(names.raw_input(names.widths[RAW_INPUT])))
    except RUN_ERRORS as exc:
        result.add(Violation(CONDITION, "executor_error", probe.where(), f"{type(exc).__name__}: {str(exc)[:300]}"))
    if isinstance(probe, LifProbe):
        _settings(label, probe, declaration, result)
    probe.counts.update(rows=names.rows, digit_planes=names.planes)
    return probe


def check_source_names(programs: Mapping[str, Tuple[Any, ProgramView, Dict[int, Any]]], declaration: CheckDeclaration,
                       executor: Optional[DeployedExecutor], result: ConditionResult, counts: Dict[str, Any],
                       channels: Optional[Channels] = None,
                       after: Callable[[str, ProgramProbe], None] = lambda label, probe: None) -> Dict[str, ProgramProbe]:
    """Every program of ``programs`` (label: program, view, slice deliveries) on source names, each against its own
    static reading, and one set of kernel settings over all of them; returns the probes, none where nothing ran.
    ``after`` hears each program's probe before the next program runs, so one executor is held at a time."""
    why = not_covered(declaration, executor)
    if why:
        result.status, result.note = ASSUMED_CONDITION, f"not run: {why}"
        return {}
    assert executor is not None
    ran: Dict[str, ProgramProbe] = {}
    for label, (program, view, deliveries) in programs.items():
        try:
            ran[label] = run_on_names(label, program, view, deliveries, declaration, executor, result, channels)
        except SourceNameRefusal as exc:
            result.status, result.note = ASSUMED_CONDITION, f"not run: {exc}"
            return {}
        counts.update({f"names_{key}_{label.replace(' ', '_')}": int(n) for key, n in ran[label].counts.items()})
        after(label, ran[label])
    if len({frozenset(getattr(probe, "settings", ())) for probe in ran.values()}) > 1:
        result.add(Violation(CONDITION, "kernel_settings", " and ".join(ran), "the programs run under different kernel "
                             "settings"))
    if result.clean:
        result.note = "; ".join(f"{label}: {probe.counts['reads']} reads over {probe.counts['cores']} cores"
                                for label, probe in ran.items()) + ", 0 differ"
    return ran
