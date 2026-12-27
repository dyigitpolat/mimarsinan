"""The FC tiling decision and the bias-axon count."""

from __future__ import annotations

from typing import Literal
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.support.plan_declarations import (  # noqa: F401  (re-exported: the plan keys' refusals)
    BatchPipelineError as BatchPipelineError, PoolAdmissionError as PoolAdmissionError, PositionMultiplexingError,
    ResidencyPlanError, layer_copies_declaration, multiplexed_layers_declaration, refuse_batch_slots,
    refuse_layers_with_copies, residency_declaration)


def compute_core_input_count(n_sources: int, has_bias: bool, hardware_bias: bool, bias_rows: int = 1) -> int:
    """Return the effective axon count for a core; hardware_bias keeps the bias in a register (no axon), otherwise the bias spends ``bias_rows`` always-on axon rows (1 = the unsplit legacy row)."""
    if has_bias and not hardware_bias:
        return n_sources + int(bias_rows)
    return n_sources


TilingMode = Literal["single", "coalescing", "output_tiled"]


class WideFanInUnsupportedError(ToolchainRefusal, ValueError):
    """A layer's fan-in exceeds one core and the chip cannot coalesce; raised instead of emitting an unrunnable mapping.
    [W12] A refusal by name (Lemma A): the declaration cannot hold the layer."""


def compute_fc_tiling_mode(
    in_features: int,
    out_features: int,
    max_axons: int | None,
    max_neurons: int | None,
    has_bias: bool,
    hardware_bias: bool,
    allow_coalescing: bool,
    bias_rows: int = 1,
) -> TilingMode:
    """Decide the FC mapping path (single/coalescing/output_tiled); wide fan-in maps via coalescing, or raises WideFanInUnsupportedError when allow_coalescing is False."""
    effective_in = compute_core_input_count(in_features, has_bias, hardware_bias, bias_rows)
    is_wide = max_axons is not None and effective_in > max_axons
    if is_wide:
        if not allow_coalescing:
            raise WideFanInUnsupportedError(
                f"Layer fan-in {effective_in} exceeds max_axons {max_axons} but "
                f"allow_coalescing=False: this chip cannot map a wide fan-in (no "
                f"inter-core membrane partial-sum transfer). Enable coalescing, raise "
                f"max_axons, or reduce the layer's fan-in."
            )
        return "coalescing"
    if max_neurons is not None and out_features > max_neurons:
        return "output_tiled"
    return "single"
