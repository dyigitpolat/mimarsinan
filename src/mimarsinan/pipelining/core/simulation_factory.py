"""Shared construction of hybrid mappings and HCM spiking flows for pipeline steps."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from mimarsinan.data_handling.data_loader_factory import DataLoaderFactory
from mimarsinan.chip_simulation.behavior_config import NeuralBehaviorConfig
from mimarsinan.chip_simulation.deployed_host import borrowed_host_placement, deployed_host_device, held_on
from mimarsinan.chip_simulation.deployment_contract import SpikingDeploymentContract
from mimarsinan.chip_simulation.hybrid_run.output_decode import DeployedValueReadout, executor_output_values
from mimarsinan.chip_simulation.membrane_export import deployed_membrane_readout_enabled
from mimarsinan.chip_simulation.recording.spike_recorder import compare_records, format_first_diff
from mimarsinan.chip_simulation.spiking_semantics import (
    is_lif,
    lif_per_hop_retiming_enabled,
)
from mimarsinan.chip_simulation.ttfs.ttfs_executor import run_ttfs_hybrid_contract
from mimarsinan.deployment_record.build.program_census.overlap_schedule import state_overlap
from mimarsinan.mapping.packing.hybrid_hardcore_mapping import (
    build_hybrid_hard_core_mapping,
    build_identity_hybrid_mapping,
)
from mimarsinan.mapping.export.sign_rows import assert_sign_rows
from mimarsinan.mapping.ir import IRGraph
from mimarsinan.mapping.platform.platform_constraints import PER_AXON, pool_sign_granularity
from mimarsinan.mapping.platform.mapping_structure import (
    ChipCapabilities,
    MappingStrategy,
)
from mimarsinan.mapping.support.bias_compensation import propagate_negative_shifts_to_hybrid
from mimarsinan.mapping.support.core_types import typed_cores_config
from mimarsinan.common.reporter import emit_reporter_event
from mimarsinan.model_training.basic_trainer import BasicTrainer
from mimarsinan.models.spiking.hybrid.carry import run_pass_transfer
from mimarsinan.models.spiking.hybrid.flow import SpikingHybridCoreFlow
from mimarsinan.models.spiking.hybrid.membrane_readout import final_only_output_nodes
from mimarsinan.pipelining.core.deployment_plan import DeploymentPlan
from mimarsinan.pipelining.core.census.arithmetic import (
    announce,
    borrowed_placement,
    spiking_census_arithmetic,
)
from mimarsinan.spiking.lif_utils import (
    apply_cycle_accurate_trains_to_model,
    arm_integer_membrane_lattice,
)


def build_neural_behavior_config(pipeline) -> NeuralBehaviorConfig:
    return NeuralBehaviorConfig.from_deployment_config(pipeline.config)


def build_deployment_contract(pipeline) -> SpikingDeploymentContract:
    return SpikingDeploymentContract.from_pipeline_config(pipeline.config)


def _per_hop_retiming_enabled(pipeline_config: dict[str, Any] | None) -> bool:
    """[C3 fused] the lif per-hop count-exact re-timing arm: the mapping stays
    fused and each multi-level neural stage carries per-level execution stages."""
    if pipeline_config is None:
        return False
    return lif_per_hop_retiming_enabled(pipeline_config)


def build_hybrid_mapping_for_pipeline(
    ir_graph: IRGraph,
    platform_constraints: dict[str, Any],
    *,
    pipeline_config: dict[str, Any] | None = None,
) -> Any:
    strategy = MappingStrategy.resolve(
        ChipCapabilities.from_platform_constraints(platform_constraints)
    )
    hybrid_mapping = build_hybrid_hard_core_mapping(
        ir_graph=ir_graph,
        cores_config=typed_cores_config(platform_constraints),  # [WI-5g] each type with its own width
        strategy=strategy,
        retimed_level_stages=_per_hop_retiming_enabled(pipeline_config),
        max_schedule_passes=int(platform_constraints.get("max_schedule_passes", 8) or 8),
    )
    if pool_sign_granularity(platform_constraints["cores"]) == PER_AXON:
        bits = platform_constraints.get("weight_bits", (pipeline_config or {}).get("weight_bits"))
        assert_sign_rows(hybrid_mapping, weight_bits=None if bits is None else int(bits))
    propagate_negative_shifts_to_hybrid(ir_graph, hybrid_mapping)
    state_overlap(hybrid_mapping, platform_constraints)  # writes and transfers beside the computation, where declared
    # Provenance stamp (dynamic attribute) for staleness detection when the ir_graph is regenerated.
    setattr(hybrid_mapping, "source_ir_build_token", getattr(ir_graph, "build_token", None))
    return hybrid_mapping


def build_spiking_hybrid_flow(
    pipeline,
    hybrid_mapping,
    *,
    preprocessor=None,
    model=None,
    membrane_readout_decode: bool = False,
    device: str | None = None,
) -> SpikingHybridCoreFlow:
    """Build the deployed-read executor on ``device`` (default the deployed host's, ``chip_simulation/deployed_host.py``:
    the CPU, whatever device the pipeline trains on [U-HDA]); count currencies stay counts ALWAYS. A preprocessor read
    from ``model`` that lives on another device is held as a copy there, so the build never moves the model's modules.

    [C2] Records, parity gathers, and cross-sim comparisons keep the per-neuron
    counts decode unconditionally. The membrane-augmented FINAL logits decode
    (``Q_T = theta*c_T + m_T``) is opt-in via ``membrane_readout_decode`` and
    is a legitimate deployed read only through the honesty gate
    (``deployed_membrane_decode_enabled``): nevresim exports ``m_T/theta`` via
    its ``NEVRESIM_EXPORT_MEMBRANE`` read port and SANA-FE plugin somas via
    ``get_potential``; Lava/Loihi cannot, so its presence fails toward counts.
    """
    cfg = pipeline.config
    plan = DeploymentPlan.of(pipeline)
    contract = build_deployment_contract(pipeline)
    if preprocessor is None and model is not None:
        preprocessor = getattr(model, "preprocessor", None)
    flow = SpikingHybridCoreFlow(
        cfg["input_shape"],
        hybrid_mapping,
        contract.simulation_steps,
        preprocessor,
        contract.firing_mode,
        contract.spike_generation_mode,
        thresholding_mode=contract.thresholding_mode,
        spiking_mode=contract.spiking_mode,
        cycle_accurate_lif_forward=plan.cycle_accurate_lif_forward,
        ttfs_cycle_schedule=contract.ttfs_cycle_schedule,
        membrane_readout=(
            membrane_readout_decode and is_lif(contract.spiking_mode)
        ),
        membrane_readout_half_step=bool(cfg.get("lif_half_step_bias", False)),
        phase_dither=contract.spike_phase_dither,
        lif_membrane_init=contract.lif_membrane_init,
        lif_execution_synchronized=contract.lif_execution_synchronized,
        membrane_integer_lattice=bool(plan.weight_quantization),
        pass_transfer=run_pass_transfer(cfg),
        soma_law=contract.soma_law(),
        spiking_point=contract.spiking_point(),
    )
    if plan.cycle_accurate_lif_forward and model is not None:
        apply_cycle_accurate_trains_to_model(model, True)
        if plan.weight_quantization:
            arm_integer_membrane_lattice(model)
    target = device or deployed_host_device(cfg["device"])
    flow.preprocessor = held_on(flow.preprocessor, target)
    return flow.to(target)


def deployed_membrane_decode_enabled(pipeline) -> bool:
    """[C2] metric-level honesty gate (SSOT: ``chip_simulation.membrane_export``)."""
    return deployed_membrane_readout_enabled(
        pipeline.config, DeploymentPlan.of(pipeline),
    )


def build_deployed_metric_flow(
    pipeline,
    hybrid_mapping,
    *,
    model=None,
    device: str | None = None,
) -> SpikingHybridCoreFlow:
    """Deployed-read flow for the SCM/HCM accuracy metrics on ``device`` (default the deployed host's, as
    :func:`build_spiking_hybrid_flow`'s: the CPU [U-HDA]): consumes the membrane logits decode iff the honesty gate
    passes, else pure counts."""
    decode = deployed_membrane_decode_enabled(pipeline)
    if decode:
        print(
            "[C2] deployed membrane decode ARMED for the metric read "
            "(lif_membrane_readout armed; every enabled chip backend exports "
            "final membranes)."
        )
    return build_spiking_hybrid_flow(
        pipeline, hybrid_mapping, model=model, membrane_readout_decode=decode, device=device,
    )


MEMBRANE_DIAGNOSTIC_MAX_SAMPLES = 8
"""[C2] the engagement report needs a handful of samples, not a batch: each
diagnostic flow pays walk-sourced boundary trains, so its cost is bounded
here regardless of the validation batch size."""


def run_membrane_readout_diagnostic(
    pipeline,
    hybrid_mapping,
    samples: torch.Tensor,
    *,
    model=None,
) -> dict[str, Any] | None:
    """[C2] Membrane-readout engagement report (never a metric itself).

    Measures the counts-decode vs membrane-decode logit delta on ``samples``,
    reports whether the honesty gate lets the deployed metric read consume the
    membrane decode, prints the engagement line, and emits a reporter event.
    Returns None when the knob is unarmed or the mode is not LIF.
    """
    cfg = pipeline.config
    contract = build_deployment_contract(pipeline)
    if not (
        is_lif(contract.spiking_mode)
        and bool(cfg.get("lif_membrane_readout", False))
    ):
        return None

    device = deployed_host_device(cfg["device"])  # [U-HDA] the deployed program on the deployed host
    samples = samples[:MEMBRANE_DIAGNOSTIC_MAX_SAMPLES]
    counts_flow = build_spiking_hybrid_flow(
        pipeline, hybrid_mapping, model=model,
    ).eval()
    diagnostic_flow = build_spiking_hybrid_flow(
        pipeline, hybrid_mapping, model=model, membrane_readout_decode=True,
    ).eval()
    x = samples.to(device)
    with torch.no_grad(), borrowed_host_placement(model, hybrid_mapping):
        counts_logits = counts_flow(x)
        membrane_logits = diagnostic_flow(x)
    delta = membrane_logits - counts_logits  # the correction, in count units (m_T / theta per output)
    # [U-TGAUGE2] the two reads' classes in one unit, the value domain's (the program's output gauge decodes both)
    counts_classes = executor_output_values(counts_flow, counts_logits).argmax(dim=1)
    membrane_classes = executor_output_values(diagnostic_flow, membrane_logits).argmax(dim=1)
    deployed_decode = deployed_membrane_decode_enabled(pipeline)
    stats: dict[str, Any] = {
        "eligible_nodes": len(final_only_output_nodes(hybrid_mapping)),
        "samples": int(x.shape[0]),
        "engaged": bool(delta.abs().max().item() > 0.0),
        "deployed_decode": deployed_decode,
        "pred_flips": int((membrane_classes != counts_classes).sum().item()),
        "max_abs_correction": float(delta.abs().max().item()),
    }
    gate_state = (
        "membrane (gate armed: all enabled chip backends export final membranes)"
        if deployed_decode
        else "counts (honesty gate failed toward counts: an enabled backend "
             "cannot export final membranes)"
    )
    print(
        f"[C2] membrane-readout diagnostic: deployed metric decode {gate_state}; "
        f"eligible_nodes={stats['eligible_nodes']}, "
        f"engaged={stats['engaged']}, "
        f"pred_flips={stats['pred_flips']}/{stats['samples']}, "
        f"max|dlogit|={stats['max_abs_correction']:.4f}"
    )
    emit_reporter_event(
        pipeline.reporter, "membrane_readout_diagnostic", stats,
    )
    return stats


def build_identity_mapping_for_pipeline(
    ir_graph: IRGraph,
    *,
    pipeline_config: dict[str, Any] | None = None,
) -> Any:
    """1:1 NeuralCore→HardCore mapping with the same wire effects as the packed
    build (negative-value shifts propagated, per-hop segmentation shared)."""
    identity_mapping = build_identity_hybrid_mapping(
        ir_graph=ir_graph,
        retimed_level_stages=_per_hop_retiming_enabled(pipeline_config),
    )
    propagate_negative_shifts_to_hybrid(ir_graph, identity_mapping)
    return identity_mapping


_SIM_EVAL_BATCH_SIZE = 1024
"""Cycle-accurate flow evals amortize their per-core launch overhead over the
batch with BIT-EQUAL per-sample decisions; an OOM retry re-enters with
``max_batch_cap`` = the plan's ``simulation_batch_size``."""


def resolve_census_batch_size(
    test_batch_size: int, *, declared_cap: "int | None", retry_cap: "int | None"
) -> int:
    """[F3] The eval batch for a deployed-metric read.

    Attempt 1 amortizes per-core launch overhead at ``_SIM_EVAL_BATCH_SIZE``
    UNLESS the config declared a census bound (an author's memory statement —
    the floor otherwise silently overrode it and guaranteed an OOM pass); an
    OOM retry additionally passes the plan's resolved ``simulation_batch_size``.
    """
    size = max(int(test_batch_size), _SIM_EVAL_BATCH_SIZE)
    for cap in (declared_cap, retry_cap):
        if cap:
            size = min(size, int(cap))
    return size


def run_trainer_metric(
    pipeline,
    model,
    *,
    device: str | None = None,
    max_batch_cap: int | None = None,
) -> float:
    """Run the same subsample/full test policy as HCM spiking simulation."""
    device = device or deployed_host_device(pipeline.config["device"])  # [U-HDA]
    trainer = BasicTrainer(
        model,
        device,
        DataLoaderFactory.for_pipeline(pipeline),
        None,
    )
    try:
        trainer.set_test_batch_size(resolve_census_batch_size(
            trainer.test_batch_size,
            declared_cap=DeploymentPlan.of(pipeline).declared_simulation_batch_size,
            retry_cap=max_batch_cap,
        ))
        # Evaluate on the SAME test set as the torch reference (a subsample-vs-full
        # comparison manufactures spurious NF↔SCM drop): the universal eval cap is
        # seeded by plan.seed here AND at the torch pipeline_metric, so both read the
        # identical subset. The cap only BINDS when the test set is known to exceed
        # it (ImageNet-scale); at/below it the exact full path is kept -> tier
        # datasets (<=10000) are byte-identical.
        plan = DeploymentPlan.of(pipeline)
        existing = 0 if plan.deployment_metric_full_eval else plan.max_simulation_samples
        cap = plan.eval_max_samples
        max_samples = cap if existing == 0 else (min(existing, cap) if cap else existing)
        try:
            test_size = len(trainer.data_provider._get_test_dataset())
        except (TypeError, NotImplementedError):
            test_size = None
        if max_samples > 0 and test_size is not None and test_size > max_samples:
            return float(
                trainer.test_on_subsample(
                    max_samples=max_samples,
                    seed=plan.seed,
                )
            )
        return float(trainer.test(max_batches=plan.simulation_batch_count))
    finally:
        trainer.close()


def run_hcm_spiking_test(
    pipeline,
    flow: "torch.nn.Module",
    *,
    device: str | None = None,
    max_batch_cap: int | None = None,
    retry_on_oom: bool = False,
) -> float:
    """Run a deployed-metric census over the eval set (config-bounded
    subsample/batch). Flow-agnostic: spiking or value hybrid flows."""
    device = device or deployed_host_device(pipeline.config["device"])  # [U-HDA]
    attempt_cap = max_batch_cap
    last_error: Exception | None = None

    for attempt in range(2 if retry_on_oom else 1):
        try:
            return run_trainer_metric(
                pipeline,
                flow,
                device=device,
                max_batch_cap=attempt_cap,
            )
        except RuntimeError as exc:
            last_error = exc
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", ())
            is_oom = isinstance(exc, oom_cls) or "out of memory" in str(exc).lower()
            if not retry_on_oom or not is_oom or attempt >= 1:
                raise
            attempt_cap = DeploymentPlan.of(pipeline).simulation_batch_size

    if last_error is not None:
        raise last_error
    raise RuntimeError("run_hcm_spiking_test failed without raising")


def preprocess_hybrid_sample(
    pipeline,
    hybrid_mapping,
    sample: torch.Tensor,
    *,
    device: str | None = None,
) -> np.ndarray:
    """Apply the hybrid flow preprocessor; return float64 ``(1, D)`` numpy input."""
    device = device or deployed_host_device(pipeline.config["device"])  # [U-HDA]
    flow = build_spiking_hybrid_flow(pipeline, hybrid_mapping).to(device).eval()
    x = sample.to(device)
    with torch.no_grad():
        x = flow.preprocessor(x).view(1, -1).to(torch.float64)
    return x.detach().cpu().numpy()


def record_ttfs_hcm_reference(
    pipeline,
    hybrid_mapping,
    sample: torch.Tensor,
    *,
    sample_index: int = 0,
):
    """Build HCM TTFS reference ``TtfsRunRecord`` for one sample (B=1)."""
    if sample.shape[0] != 1:
        raise ValueError("record_ttfs_hcm_reference requires batch_size == 1")

    contract = build_deployment_contract(pipeline)
    device = deployed_host_device(pipeline.config["device"])  # [U-HDA]

    flow = build_spiking_hybrid_flow(pipeline, hybrid_mapping).to(device).eval()
    x_np = preprocess_hybrid_sample(
        pipeline, hybrid_mapping, sample, device=device,
    )
    run = run_ttfs_hybrid_contract(
        hybrid_mapping,
        x_np,
        sample_index=sample_index,
        contract=contract,
    )
    return flow, run.record


def record_hcm_reference(
    pipeline,
    hybrid_mapping,
    sample: torch.Tensor,
    *,
    sample_index: int = 0,
    device: str | None = None,
):
    """Build HCM flow and return ``(flow, record)`` from ``forward_with_recording``."""
    flow = hcm_reference_flow(pipeline, hybrid_mapping, device=device)
    return flow, record_on_hcm_flow(
        flow, sample, sample_index=sample_index,
        device=device or deployed_host_device(pipeline.config["device"]))  # [U-HDA]


def hcm_reference_flow(pipeline, hybrid_mapping, *, device: str | None = None):
    """The HCM reference executor, built once — reusable across samples."""
    device = device or deployed_host_device(pipeline.config["device"])  # [U-HDA]
    return build_spiking_hybrid_flow(pipeline, hybrid_mapping).to(device).eval()


def record_on_hcm_flow(flow, sample: torch.Tensor, *, sample_index: int, device):
    """One sample's reference record on an ALREADY-built flow (no state carries)."""
    with torch.no_grad():
        _out, ref = flow.forward_with_recording(
            sample.to(device), sample_index=sample_index
        )
    return ref


def _run_spiking_census(
    pipeline,
    hybrid_mapping,
    census: str,
    *,
    model,
    device: str | None,
    max_batch_cap: int | None,
    retry_on_oom: bool,
    announce_census: bool,
) -> float:
    """[U-CEN] A spiking census in the deployed read's arithmetic (``pipelining/core/census/arithmetic.py``): the
    executor's own, on the CPU or on the pipeline's device where that is the CPU, every module it borrows handed back
    where it was; ``device`` is the device the pipeline asks for (its own when None)."""
    arithmetic = spiking_census_arithmetic(pipeline, census, hybrid_mapping, device=device)
    if announce_census:
        announce(pipeline, arithmetic)
    with borrowed_placement(arithmetic, model, hybrid_mapping):
        # [U-TGAUGE2] the census reads the deployed readout: the flow's final read decoded into the value domain
        flow = DeployedValueReadout(build_deployed_metric_flow(pipeline, hybrid_mapping, model=model,
                                                               device=arithmetic.device))
        return float(run_hcm_spiking_test(
            pipeline, flow, device=arithmetic.device, max_batch_cap=max_batch_cap, retry_on_oom=retry_on_oom,
        ))


def run_hcm_mapping_metric(
    pipeline,
    ir_graph: IRGraph,
    platform_constraints: dict[str, Any],
    *,
    hybrid_mapping: Any | None = None,
    model=None,
    cache_key: str = "hybrid_mapping",
    device: str | None = None,
    max_batch_cap: int | None = None,
    retry_on_oom: bool = False,
    outer_oom_retry: bool = False,
) -> float:
    """Build hybrid mapping, run HCM spiking test, optionally cache mapping.

    Returns test accuracy. Raises on simulation failure (including after OOM retry).
    """
    attempt_cap = max_batch_cap
    last_exc: Exception | None = None

    for attempt in range(2 if outer_oom_retry else 1):
        try:
            if hybrid_mapping is None:
                hybrid_mapping = build_hybrid_mapping_for_pipeline(
                    ir_graph,
                    platform_constraints,
                    pipeline_config=pipeline.config,
                )
                pipeline.cache.add(cache_key, hybrid_mapping, "pickle")
            return _run_spiking_census(
                pipeline, hybrid_mapping, "Hard Core Mapping packed spiking program census", model=model,
                device=device, max_batch_cap=attempt_cap, retry_on_oom=retry_on_oom, announce_census=attempt == 0,
            )
        except RuntimeError as exc:
            last_exc = exc
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", ())
            is_oom = isinstance(exc, oom_cls) or "out of memory" in str(exc).lower()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if not outer_oom_retry or not is_oom or attempt >= 1:
                raise
            attempt_cap = DeploymentPlan.of(pipeline).simulation_batch_size

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("run_hcm_mapping_metric failed without raising")


def run_scm_identity_metric(
    pipeline,
    ir_graph: IRGraph,
    platform_constraints: dict[str, Any],
    *,
    model=None,
    device: str | None = None,
    max_batch_cap: int | None = None,
    retry_on_oom: bool = False,
    outer_oom_retry: bool = False,
) -> float:
    """Rung-2 gate: run the spiking test on the identity-mapped IR graph.

    Isolates IR semantics (weights, shifts, banks, segment partition, wire
    effects) from packing; the packed mapping is rung 3's concern
    (``run_hcm_mapping_metric``) and is NOT built or cached here.
    """
    del platform_constraints  # identity mapping ignores hardware core shapes
    attempt_cap = max_batch_cap
    last_exc: Exception | None = None

    identity_mapping = build_identity_mapping_for_pipeline(
        ir_graph, pipeline_config=pipeline.config,
    )

    for attempt in range(2 if outer_oom_retry else 1):
        try:
            return _run_spiking_census(
                pipeline, identity_mapping, "Soft Core Mapping identity spiking program census", model=model,
                device=device, max_batch_cap=attempt_cap, retry_on_oom=retry_on_oom, announce_census=attempt == 0,
            )
        except RuntimeError as exc:
            last_exc = exc
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", ())
            is_oom = isinstance(exc, oom_cls) or "out of memory" in str(exc).lower()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if not outer_oom_retry or not is_oom or attempt >= 1:
                raise
            attempt_cap = DeploymentPlan.of(pipeline).simulation_batch_size

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("run_scm_identity_metric failed without raising")


def assert_spike_parity_or_raise(ref, actual) -> None:
    """Raise ``AssertionError`` with ``format_first_diff`` when records diverge."""
    diffs = compare_records(ref, actual)
    if diffs:
        raise AssertionError(format_first_diff(diffs))
