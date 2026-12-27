"""Decision classes: the run, workload, tuning and simulator keys whose class differs from their group's."""

from __future__ import annotations

from typing import Mapping, Tuple

from mimarsinan.config_schema.registry.key_classes.vocabulary import AB, CO, FB, GATE, METRIC_SAMPLE, ND, SAMPLES_0

KEY_CLASSES: Mapping[str, Tuple[str, str]] = {
    "datasets_path": (ND, "where the datasets are read from"),
    "seed": (FB, "seeds initialization and training, so the weights"),
    "pipeline_mode": (FB, "phased arms the quantization chain; vanilla keeps float weights"),
    "target_metric_override": (FB, "seeds the metric the tuners' accept and rollback rules read"),
    "tuner_target_floor_ratio": (ND, "read by no run: the tuner floor derives from degradation_tolerance"),
    "spike_count_parity_samples": SAMPLES_0,
    "nf_scm_parity_samples": SAMPLES_0,
    "scm_torch_sim_parity_samples": SAMPLES_0,
    "value_parity_samples": SAMPLES_0,
    "enable_nevresim_simulation": (AB, "arms the nevresim window-count refusal on an integer chip"),
    "enable_loihi_simulation": (AB, "arms the Loihi spike-parity refusal"),
    "enable_sanafe_simulation": (AB, "arms the SANA-FE spike-parity refusal"),
    "sanafe_sample_count": (AB, "sample count of the SANA-FE parity refusal: fewer samples admit more"),
    "event_census_samples": (CO, "sample count of the event census whose mean prices the record's spike-dependent "
                                 "energy; outputs and admission unchanged"),
    "host_kernel_evaluation": (FB, "per_sample evaluates every host kernel of the deployed program one sample at a "
                                   "time: the host values (to the ulp) and so the deployed outputs (U-PS)"),
    "loihi_parity_sample_index": (AB, "selects the sample the Loihi parity refusal reads"),
    "max_simulation_samples": (AB, "subsamples the nevresim refusal's samples, and the deployed "
                                   "metric's when full eval is off"),
    # PipelineStep._capped_test: every step metric, which Pipeline._record_step_metric makes the target.
    "eval_max_samples": (FB, "selects the test samples of every step metric: the tuners' target and "
                             "the retention gate read it"),
    "deployment_metric_full_eval": METRIC_SAMPLE,
    "simulation_batch_count": METRIC_SAMPLE,
    "simulation_batch_size": (AB, "with simulation_batch_count, sets how many samples a deployed-metric "
                                  "read takes; the batch of every OOM retry"),
    "scm_degradation_tolerance": GATE,
    "nf_scm_parity_atol": GATE,
    "nf_scm_parity_max_mismatch_fraction": GATE,
    "nf_scm_parity_min_agreement": GATE,
    "scm_torch_sim_parity_check": (AB, "arms the torch-versus-simulator agreement gate"),
    "scm_torch_sim_parity_min_agreement": GATE,
    "onchip_min_fraction": (AB, "a deployment below this on-chip fraction is refused"),
    "onchip_majority_gate": (AB, "arms the on-chip floor refusal (false is the intentional-offload escape)"),
    "capacity_gate": (AB, "refuses a program whose peak footprint exceeds the chip"),
    # The architecture the SANA-FE step simulates, then refuses on a spike-parity divergence of.
    "sanafe_arch_preset": (AB, "selects the architecture the SANA-FE parity refusal simulates (custom: "
                               "the YAML's own neuron plugins), with its event costs and floorplan"),
    "sanafe_custom_arch_path": (AB, "the architecture file the SANA-FE parity refusal simulates and "
                                    "measures cost on"),
}
