"""Random programs with pins, delays, skips and several passes for the run on source names, each with the executor its
semantics deploys, and faults written into the executors' own code for the duration of a block."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
from typing import Any, Callable, Iterator, List, NamedTuple, Tuple

import torch

import mimarsinan.chip_simulation.hybrid_run.hybrid_execution as hybrid_execution
import mimarsinan.chip_simulation.value_run.value_execution as value_execution
import mimarsinan.chip_simulation.value_run.value_flow as value_flow
import mimarsinan.models.spiking.hybrid.executors.carry_record as carry_record
import mimarsinan.models.spiking.hybrid.executors.gated_reference as gated_reference
import mimarsinan.models.spiking.hybrid.executors.gated_window as gated_window
import mimarsinan.models.spiking.hybrid.executors.packed_cycle as packed_cycle
import mimarsinan.models.spiking.hybrid.lif_step as lif_step
import mimarsinan.models.spiking.hybrid.stage_io as stage_io
from mimarsinan.certification.program_check import declaration_from_config
from mimarsinan.certification.program_check.check.evidence import check_executor
from mimarsinan.certification.program_check.report import ESTABLISHED, ConditionResult
from mimarsinan.certification.program_check.reads import unit_deliveries
from mimarsinan.certification.program_check.source_run import DeployedExecutor
from mimarsinan.certification.program_check.view import build_view
from mimarsinan.certification.randomized import executors as ex
from mimarsinan.certification.randomized import runner as R
from mimarsinan.certification.randomized.arms import ARMS
from mimarsinan.certification.randomized.cost_draws import platform_constraints
from mimarsinan.certification.randomized.instance import (
    STREAMED_LIF, SYNCHRONIZED_LIF, VALUE, WINDOWED_LIF,
)
from mimarsinan.chip_simulation.spiking_point import resolve_spiking_point
from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.packing.hybrid_build_pool import build_identity_hybrid_mapping
from mimarsinan.models.spiking.hybrid.flow import SpikingHybridCoreFlow

COVERED = (STREAMED_LIF, WINDOWED_LIF, SYNCHRONIZED_LIF, VALUE)
CONDITIONS = ("source-names", "value-flow", "kernels")


#: The value program's deployed executor.
VALUE_EXECUTOR = DeployedExecutor(lambda program: ValueHybridCoreFlow(program, device="cpu", dtype=torch.float64))


class Deployment(NamedTuple):
    instance: Any
    ir: Any
    program: Any
    identity: Any
    declaration: Any


@contextlib.contextmanager
def patched(*items: Tuple[Any, str, Any]) -> Iterator[None]:
    held = [(owner, name, getattr(owner, name)) for owner, name, _ in items]
    for owner, name, value in items:
        setattr(owner, name, value)
    try:
        yield
    finally:
        for owner, name, value in held:
            setattr(owner, name, value)


def without_relays() -> contextlib.AbstractContextManager:
    """The window rule of the per-cycle executors off: these programs carry no relay cores, so passes hold the pins
    and delivery delays a names run has to follow."""
    return patched((lif_step, "require_cycle_windows", lambda *args, **kwargs: None))


@functools.lru_cache(maxsize=None)
def deployments(semantics: str, count: int = 6) -> Tuple[Deployment, ...]:
    """The first ``count`` accepted programs of ``semantics``."""
    arm = dataclasses.replace(ARMS["H5-skew"], switch=None, semantics=(semantics,), motifs=("skip", "uneven_branches"),
                              stream="")
    out: List[Deployment] = []
    for seed in range(40 * count):
        instance = R.instance_for(seed, arm)
        constraints = platform_constraints(R.targeted_declaration(seed, arm), hardware_bias=instance.hardware_bias)
        try:
            ir, program = R.deployment(instance, constraints, seed, arm)
        except (ToolchainRefusal, ValueError, RuntimeError):
            continue
        run = ex.RUNS[semantics]
        config = {**run.config, "simulation_steps": instance.timesteps, "cycle_accurate_lif_forward": True}
        out.append(Deployment(instance, ir, program, build_identity_hybrid_mapping(
            ir_graph=ir, retimed_level_stages=run.retimed), declaration_from_config(
                config, cores=constraints["cores"], has_laws=run.law is not None)))
        if len(out) == count:
            return tuple(out)
    raise AssertionError(f"fewer than {count} programs of {semantics}")


def executor(d: Deployment, **overrides: Any) -> DeployedExecutor:
    """The executor the instance's semantics deploys (``overrides``: a flow built otherwise)."""
    run = ex.RUNS[d.instance.semantics]
    if run.decode == "value":
        return VALUE_EXECUTOR
    point = resolve_spiking_point(dict(run.config))
    kwargs = {"spike_mode": "Uniform", "pass_transfer": run.transfer, "spiking_point": point,
              "lif_execution_synchronized": point.integrates_then_emits, **run.flow, **overrides}
    return DeployedExecutor(lambda program: SpikingHybridCoreFlow(
        (d.instance.network.input_width,), program, simulation_length=d.instance.timesteps, thresholding_mode="<=",
        **kwargs))


def executor_results(d: Deployment, held: Any = None) -> dict:
    """The three executor conditions on ``d``, its deployment and its single-pass plan."""
    results = {name: ConditionResult(name, ESTABLISHED) for name in CONDITIONS}
    delta, iota = build_view(d.program, foreign=-6), build_view(d.identity, foreign=-7)
    with without_relays():
        check_executor({
            "deployment": (d.program, delta, unit_deliveries(d.program, delta, d.declaration)),
            "single pass": (d.identity, iota, unit_deliveries(d.identity, iota, d.declaration)),
        }, d.declaration, held or executor(d), results, {"h8_charge_bound": 1 << 16})
    return results


def outputs_differ(d: Deployment, fault: Callable[[], contextlib.AbstractContextManager]) -> bool:
    """Whether ``fault`` changes an output of the deployment on the instance's own inputs (or stops the run)."""
    with without_relays():
        good = ex.run_nodes(d.program, d.instance)
        try:
            with fault():
                bad = ex.run_nodes(d.program, d.instance)
        except (KeyError, RuntimeError, ValueError):
            return True
    return any(name not in bad or not torch.equal(good[name], bad[name]) for name in good)


# -- faults in the executors' code -------------------------------------------------------------------------------------
def rewritten(function: Callable, old: str, new: str) -> Any:
    """``function`` compiled from its own source with ``old`` replaced by ``new``."""
    source = inspect.getsource(function)
    assert source.count(old) == 1, (function.__name__, old, source.count(old))
    scope = dict(function.__globals__)
    exec(compile(source.replace(old, new), function.__code__.co_filename, "exec"), scope)
    return scope[function.__name__]


def packed(old: str, new: str) -> contextlib.AbstractContextManager:
    return patched((lif_step, "run_neural_segment_packed",
                    rewritten(packed_cycle.run_neural_segment_packed, old, new)))


def gated(old: str, new: str) -> contextlib.AbstractContextManager:
    return patched((gated_reference, "run_neural_segment_gated",
                    rewritten(gated_window.run_neural_segment_gated, old, new)))


def valued(old: str, new: str) -> contextlib.AbstractContextManager:
    return patched((value_flow, "run_neural_segment_values",
                    rewritten(value_execution.run_neural_segment_values, old, new)))


def assembled(old: str, new: str) -> contextlib.AbstractContextManager:
    bad = rewritten(hybrid_execution.assemble_segment_input_torch, old, new)
    return patched((stage_io, "assemble_segment_input_torch", bad), (value_flow, "assemble_segment_input_torch", bad))


def carried(old: str, new: str) -> contextlib.AbstractContextManager:
    return patched((packed_cycle, "record_carry", rewritten(carry_record.record_carry, old, new)))
