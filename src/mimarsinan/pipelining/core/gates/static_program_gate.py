"""[W15] The static per-deployment check at Hard Core Mapping, beside the sampled certificates.

Input-independent and read-only: the built program against its identity program and the IR at unbounded geometry, and
the run's own executor on source names, Theorem 1 and Proposition 2 read apart, the check's wall against the program's
compile wall. A record is ``passed`` only by the strict result, which holds for every input. The two certificate records
go into the deployment record beside the sampled run's, and the full report into the run directory.

``reject_violated_plan`` refuses by name a deployment that violates a condition of Theorem 1, before any simulation and
whatever the sampled run would say; the report is written first. A condition left open rejects nothing, and neither does
a check that cannot run: it records why by name (its exception), and the deployment stays with the sampled run. No
configuration key turns the rejection off. The randomized harness, which switches conditions off on purpose, replaces
``violated_plan_refusal`` for its off arms (``certification.randomized.arms.arm.violated_plans_recorded``)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from mimarsinan.common.best_effort import best_effort
from mimarsinan.certification import program_check
from mimarsinan.certification.program_check.source_run import DeployedExecutor
from mimarsinan.chip_simulation.backend import BACKEND_REGISTRY
from mimarsinan.chip_simulation.core_semantics import is_mvm_core_semantics
from mimarsinan.chip_simulation.simulation_runner.core import nevresim_weight_type
from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.deployment_record.schema import CertificateRecord
from mimarsinan.mapping.ir.core_law import graph_carries_laws
from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC
from mimarsinan.pipelining.core.deployment_plan import DeploymentPlan
from mimarsinan.pipelining.core.simulation_factory import build_deployed_metric_flow

REPORT_FILENAME = "static_program_check.json"
#: What a check that cannot read a program raises: a refusal by name, or a lookup, type or value error on an element
#: it reads. Recorded by name as a check that did not run; anything else (memory, interrupts) propagates.
CHECK_ERRORS = (ToolchainRefusal, ArithmeticError, AssertionError, AttributeError, LookupError, RuntimeError,
                TypeError, ValueError)


def _error_records(exc: BaseException) -> List[Dict[str, Any]]:
    why = f"the check did not run: {type(exc).__name__}: {str(exc)[:300]}"
    detail = json.dumps({"verdict": f"undecided: {why}", "open": [why]}, sort_keys=True)
    return [CertificateRecord(name=f"static_program_check_{theorem}", backend="static", passed=False,
                              neuron_windows_compared=0, exact_match_fraction=0.0, max_abs_delta=0.0,
                              detail=detail).to_dict() for theorem in ("theorem1", "proposition2")]


def backend_accumulation(pipeline: Any) -> Dict[str, str]:
    """The enabled backends whose charges must be exact as well, each with its accumulation dtype: nevresim where its
    step applies to a spiking plan (C++ ``int`` on a weight-quantized chip, ``double`` otherwise)."""
    plan = DeploymentPlan.of(pipeline)
    if is_mvm_core_semantics(plan.core_semantics) or not BACKEND_REGISTRY.get("nevresim").applies(plan):
        return {}
    return {"nevresim": "int32" if nevresim_weight_type(pipeline.config) is int else "float64"}


def real_weights(pipeline: Any) -> bool:
    """Whether the run's spiking cores hold weights that no step put on an integer grid (value cores without an integer
    readout law are outside the theorem by their semantics)."""
    plan = DeploymentPlan.of(pipeline)
    return not is_mvm_core_semantics(plan.core_semantics) and not plan.weight_quantization


def deployed_executor(pipeline: Any) -> DeployedExecutor:
    """The executor the run's deployed read builds on a program: the value flow in the record's arithmetic, or the
    spiking flow with the deployed decode."""
    if is_mvm_core_semantics(DeploymentPlan.of(pipeline).core_semantics):
        return DeployedExecutor(lambda program: ValueHybridCoreFlow(
            program, device=VALUE_ARITHMETIC.device, dtype=VALUE_ARITHMETIC.core_dtype))
    return DeployedExecutor(lambda program: build_deployed_metric_flow(pipeline, program))


def run_static_program_check(
    pipeline: Any, ir_graph: Any, hybrid_mapping: Any, *, cores: Any, compile_wall_s: Optional[float] = None,
    compile_source: str = "built", unbounded_ir: Any = None, unbounded_note: Optional[str] = None,
    law_inputs: Any = None,
) -> Tuple[Any, List[Dict[str, Any]]]:
    """``(report or None, certificate record dicts)`` for the run's built program; a mapping loaded from the cache
    (``compile_source`` "loaded") is recorded as loaded, its load wall never priced as a compile. [E1 open item 1]
    ``unbounded_ir`` (Soft Core Mapping's second mapping, without core limits) is the reference of ``ir-tiling``, so
    the verdict establishes the IR tiling; without it the condition stays assumed, with ``unbounded_note`` (why the
    second mapping is absent) in its note. The run's own executor runs the program and its single-pass plan once on
    source names (``deployed_executor``), so a verdict can hold for every input. ``law_inputs``: what the law
    solver was given, which Proposition 2's laws are solved again from."""
    try:
        declaration = program_check.declaration_from_config(pipeline.config, cores=cores,
                                                            has_laws=graph_carries_laws(ir_graph),
                                                            backends=backend_accumulation(pipeline),
                                                            real_weights=real_weights(pipeline))
        report = program_check.check_deployment(hybrid_mapping, ir_graph=ir_graph, declaration=declaration,
                                                compile_wall_s=compile_wall_s, compile_source=compile_source,
                                                unbounded_ir=unbounded_ir, executor=deployed_executor(pipeline),
                                                law_inputs=law_inputs)
    except CHECK_ERRORS as exc:  # recorded by name, never a pass
        print(f"[StaticProgramCheck] the check did not run: {type(exc).__name__}: {exc}")
        return None, _error_records(exc)
    tiling = report.results.get("ir-tiling")
    if unbounded_ir is None and unbounded_note and tiling is not None:
        tiling.note = f"{tiling.note} (the IR at unbounded geometry: {unbounded_note})"
    print(report.summary())
    with best_effort("write the static program check report"):
        with open(os.path.join(pipeline.working_directory, REPORT_FILENAME), "w") as handle:
            json.dump(report.to_dict(), handle, indent=1, sort_keys=True)
    return report, report.certificate_records()


def violated_plan_refusal(report: Any) -> Optional[program_check.ViolatedConditionError]:
    """The refusal ``reject_violated_plan`` raises on ``report``, or None."""
    return program_check.theorem1_refusal(report)


def reject_violated_plan(report: Any) -> None:
    """Refuse by name the deployment of ``report`` (None: the check did not run) if it violates Theorem 1."""
    refusal = violated_plan_refusal(report)
    if refusal is not None:
        raise refusal
