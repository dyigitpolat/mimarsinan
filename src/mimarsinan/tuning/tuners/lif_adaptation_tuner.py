"""LIF adaptation tuner: blend ramp to LIFActivation with KD recovery."""

from __future__ import annotations

from typing import cast

import torch.nn as nn

from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.models.nn.activations import LIFActivation
from mimarsinan.tuning.orchestration.blend_ramp import (
    BlendActivation,
    run_teacher_distmatch,
)
from mimarsinan.spiking.gain_correction import per_perceptron_cascade_depth
from mimarsinan.tuning.orchestration.frontier.endpoint_recovery import (
    run_endpoint_recovery,
)
from mimarsinan.tuning.orchestration.install_resolution import (
    capture_install_stats,
    emit_temporal_gauge,
    lif_temporal_gauge,
)
from mimarsinan.tuning.forward_install import ChipAlignedNFForward
from mimarsinan.tuning.orchestration.kd_blend_adaptation_tuner import (
    KDBlendAdaptationTuner,
)
from mimarsinan.tuning.orchestration.lif_adaptation_plan import LifAdaptationPlan
from mimarsinan.tuning.orchestration.lif_exact_qat import pin_lif_theta_floors
from mimarsinan.tuning.orchestration.mbh_tanneal import (
    TAnnealRealizableRamp,
    apply_simulation_steps,
)


# Unpickling seam for pre-move artifacts: the class now lives in
# ``forward_install`` (shared with the exact-QAT AQ install).
_ChipAlignedNFForward = ChipAlignedNFForward


class LIFBlendActivation(BlendActivation):
    """Linear blend of old_activation and LIFActivation controlled by rate."""

    def __init__(
        self,
        old_activation: nn.Module,
        lif_activation: LIFActivation,
        rate: float = 0.0,
    ):
        super().__init__(old_activation, lif_activation, rate, target_type="LIF")

    @property
    def lif_activation(self) -> LIFActivation:
        return cast(LIFActivation, self.target_activation)


class LIFAdaptationTuner(KDBlendAdaptationTuner):
    """Ramp base_activation to LIFActivation with KD recovery."""

    _target_activation_type = "LIF"

    def _configure(self) -> None:
        self.name = "LIF Adaptation"
        self._T = int(self.pipeline.config["simulation_steps"])
        self._thresholding_mode = str(self.pipeline.config.get("thresholding_mode", "<="))
        from mimarsinan.chip_simulation.spiking_point import resolve_spiking_point
        from mimarsinan.chip_simulation.spiking_semantics import (
            lif_membrane_init,
            lif_per_hop_retiming_enabled,
            spike_phase_dither_enabled,
        )
        from mimarsinan.pipelining.core.platform_constraints_resolver import resolve_bias_mode

        self._bias_mode = resolve_bias_mode(self.pipeline.config)
        self._per_hop_retiming = lif_per_hop_retiming_enabled(self.pipeline.config)
        self._phase_dither = spike_phase_dither_enabled(self.pipeline.config)
        self._membrane_init = lif_membrane_init(self.pipeline.config)
        self._synchronized = resolve_spiking_point(self.pipeline.config).integrates_then_emits
        leak = SomaLaw.resolve(self.pipeline.config).leak
        if leak is not None:
            print(f"[LIF Adaptation] membrane_leak={leak.form!r} counts integer units: the network adapts without it "
                  f"here, and with it from Weight Quantization on, which sets the integer thresholds")
        from mimarsinan.tuning.orchestration.experimental_walk_recovery import (
            restore_lif_recovery_budget,
        )

        plan = restore_lif_recovery_budget(
            LifAdaptationPlan.resolve(self.pipeline.config), self,
        )
        self._adaptation_plan = plan
        self._cycle_accurate = plan.cycle_accurate
        if plan.exact_qat:
            # [lif_exact_qat_program §6.1(3)] the adaptation reduces to
            # finalize+verify; subsume the QAT decorators from install on —
            # re-quantizing the LIF node's on-grid values would drop a level
            # under the strict '<' comparator.
            self.adaptation_manager.lif_active = True
        self._consume_optimization_driver(
            rates=plan.blend_fast_rates,
            steps_per_rate=plan.blend_fast_steps_per_rate,
            eta_min_factor=plan.blend_fast_lr_eta_min,
        )
        self._tanneal = plan.tanneal_schedule(self._fixed_ladder_rates)
        self._endpoint_recovery_steps = plan.endpoint_recovery_steps
        self._lif_distmatch_stats = None
        self._theta_cotrain = plan.theta_cotrain
        self._emit_a6_temporal_gauge()

    def _emit_a6_temporal_gauge(self) -> None:
        """[MBH-A6(ii)] the lockstep window pre-flight at the LIF install anchor
        (warn-only); the capture is cursor-isolated so the trajectory is untouched."""
        stats = capture_install_stats(self)
        depths = per_perceptron_cascade_depth(self.model.get_mapper_repr())
        gauge = lif_temporal_gauge(stats, depths, window=self._T)
        emit_temporal_gauge(type(self).__name__, gauge, reporter=self.pipeline.reporter)

    def _make_ramp_strategy(self):
        if self._tanneal is not None:
            return TAnnealRealizableRamp(self._tanneal)
        return super()._make_ramp_strategy()

    def _force_full_transform_on_clone(self, clone) -> None:
        super()._force_full_transform_on_clone(clone)
        if self._tanneal is not None:
            # D-hat is the FULL target behavior at target_T, not the rung's T.
            apply_simulation_steps(clone, self._tanneal.target_T)

    def _post_stabilization_hook(self):
        if self._adaptation_plan.distmatch:
            self._calibrate_to_teacher_distribution()
        if getattr(self, "_fixed_ladder_policy", False):
            # P1'': the chip-aligned NF forward is installed at finalize, so the
            # endpoint stage trains the deployed composition itself.
            run_endpoint_recovery(self, base_steps=self._endpoint_recovery_steps)
            pin_lif_theta_floors(self.model)  # [U-LIF P1] its theta moves end at the per-cycle charge bound

    def _calibrate_to_teacher_distribution(self) -> None:
        """DFQ-match the deployed LIF cascade's per-neuron mean to the frozen teacher ANN's.

        No-op unless the cycle-accurate cascade is deployed (it supplies the decoded values).
        """
        if not self._cycle_accurate:
            return
        from mimarsinan.spiking.lif_distribution_matching import (
            match_lif_activation_distributions,
        )

        plan = self._adaptation_plan
        self._lif_distmatch_stats = run_teacher_distmatch(
            self,
            match_lif_activation_distributions,
            n_batches=plan.distmatch_cal_batches,
            bias_iters=plan.distmatch_bias_iters,
            eta=plan.distmatch_bias_eta,
            soma_law=SomaLaw.resolve(self.pipeline.config),
        )

    def _make_target_activation(self, perceptron) -> LIFActivation:
        return LIFActivation(
            T=self._T,
            activation_scale=perceptron.activation_scale,
            thresholding_mode=self._thresholding_mode,
            firing_mode=str(self.pipeline.config.get("firing_mode", "Default")),
            bias_mode=self._bias_mode,
            membrane_init=self._membrane_init,
        )

    def _make_blend(self, old, target, rate):
        return LIFBlendActivation(old, cast(LIFActivation, target), rate)

    def _after_make_target(self, perceptron, target) -> None:
        if self._cycle_accurate:
            cast(LIFActivation, target).use_cycle_accurate_trains = True

    def _finalize_forward_for(self, model):
        # [U-LIF P1] the twin (the live model's at finalize, the gate's clone's) runs no theta below its charge bound.
        pin_lif_theta_floors(model)
        if self._cycle_accurate:
            from mimarsinan.common.workload_profile import ResolvedWorkloadProfile
            from mimarsinan.spiking.wire_gauge_seam import require_established_wire_gauge

            # [U-SC S-1] the finalize twin walks the wire currency: established graphs only (re-derived at their thetas).
            require_established_wire_gauge(
                model, input_data_scale=ResolvedWorkloadProfile.from_config(self.pipeline.config).input_data_scale,
                reader="the LIF finalize twin (ChipAlignedNFForward)",
            )
            return _ChipAlignedNFForward(
                model, self._T, retime=self._per_hop_retiming,
                phase_dither=self._phase_dither,
                synchronized=self._synchronized,
                soma_law=SomaLaw.resolve(self.pipeline.config),
            )
        return None

    def _before_finalize_rebuild(self, model=None) -> None:
        self.adaptation_manager.lif_active = True

    def _after_finalize_rebuild(self, model=None) -> None:
        if self._cycle_accurate:
            from mimarsinan.spiking.lif_utils import apply_cycle_accurate_trains_to_model

            apply_cycle_accurate_trains_to_model(
                self.model if model is None else model, True,
            )
