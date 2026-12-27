"""Default deployment parameters, platform constraints, and pipeline-mode presets."""

from __future__ import annotations

from typing import Dict, Set

DEFAULT_TRAINING_RECIPE: Dict[str, object] = {
    "optimizer": "adamw",
    "weight_decay": 0.05,
    "betas": [0.9, 0.999],
    "scheduler": "cosine",
    "warmup_ratio": 0.1,
    "grad_clip_norm": 1.0,
    "layer_wise_lr_decay": 0.75,
    "label_smoothing": 0.1,
}

DEFAULT_TUNING_RECIPE: Dict[str, object] = {
    "optimizer": "adamw",
    "weight_decay": 0.01,
    "betas": [0.9, 0.999],
    "scheduler": "cosine",
    # [WS-A A4] tuning inherits the finetune recipe's proven conditioning
    # (the same peak lr wrecked a pretrained backbone at LLRD 1.0/no-warmup).
    "warmup_ratio": DEFAULT_TRAINING_RECIPE["warmup_ratio"],
    "grad_clip_norm": 1.0,
    "layer_wise_lr_decay": DEFAULT_TRAINING_RECIPE["layer_wise_lr_decay"],
    "label_smoothing": 0.0,
}

DEFAULT_DEPLOYMENT_PARAMETERS: Dict[str, object] = {
    "lr": 0.001, "fast_lr_scale": 1.0,
    "lr_range_min": 1e-5,
    "lr_range_max": 1e-1,
    "training_epochs": 10,
    "tuning_budget_scale": 1.0,
    "tuning_budget_scale_ramp_steps": False,
    "tuner_target_floor_ratio": 0.90,
    "activation_scale_quantile": 0.99,
    "kd_ce_alpha": 0.3,
    "kd_temperature": 3.0,
    "degradation_tolerance": 0.05,
    "paired_confirm_batches": 0,  # 0 -> use eval_n_batches
    "s_allocation": "uniform",
    "s_allocation_explicit": None,
    "s_allocation_budget": None,
    "ttfs_genuine_blend_ce_alpha": 0.3,
    "model_config_mode": "user",
    "hw_config_mode": "fixed",
    # enable_* / cycle_accurate / legacy twins carry NO defaults: derivation owns them.
    "core_semantics": "spiking",
    "spiking_family": "lif",
    # Negative-boundary policy: ON = calibrated shift; OFF = subsume-forward.
    "negative_value_shift": True,
    "allow_scheduling": False,
    "nevresim_connectivity_mode": "runtime",
    "enable_training_noise": False,
    # [ODIN P7a, P8] the device backend's selection and the HACC export's campaign; their enable keys carry NO default.
    "odin_fpga_transport": "rtl_cosim",
    "odin_fpga_sample_count": 1,
    "odin_fpga_xclbin_path": None,
    "odin_fpga_device_index": 0,
    "odin_hacc_bundle_samples": 300,
    "odin_hacc_certification_samples": 50,
    "odin_hacc_bundle_name": None,
    "sanafe_sample_count": 1,
    "sanafe_arch_preset": "loihi",
    "sanafe_custom_arch_path": None,
    "sanafe_log_potential_trace": False,
    "spike_encoding_seed": None,
    "training_recipe": dict(DEFAULT_TRAINING_RECIPE),
    "mirror_training_recipe": False,
    "tuning_recipe": dict(DEFAULT_TUNING_RECIPE),
}

DEFAULT_PLATFORM_CONSTRAINTS: Dict[str, object] = {
    "cores": [{"max_axons": 256, "max_neurons": 256, "count": 1000}],
    "target_tq": 32,
    "simulation_steps": 32,
    "weight_bits": 8,
    # [ODIN P1, P6] the soma-law platform widths: 0 = no fixed-width register, false = the unsigned one (the
    # arithmetic falls out of the pair); per_synapse = the framework's signed weight grid.
    "membrane_bits": 0,
    "membrane_signed": False,
    "weight_sign_granularity": "per_synapse",
    # A param-encoded bias rides always-on rows; 'off' = one row on the shared weight grid (byte-identical).
    "bias_row_splitting": "off",
    "bias_rows_per_perceptron": 0,
    "allow_coalescing": False,
    "allow_neuron_splitting": False,
    "allow_per_layer_s": False,
    "max_schedule_passes": 8,
    "scheduling_latency_weight": 1.0,
    # SANA-FE NoC floorplan declaration; 0 = derived from the declared platform.
    "cores_per_tile": 0, "tile_grid_rows": 0, "tile_grid_cols": 0,
    # Declared switching-activity assumption; 0 = undeclared (no modeled claim).
    "activity_factor": 0.0,
    # [B] Declared pass-carry buffer ceiling; 0 = undeclared (metric only).
    "pass_buffer_capacity_bytes": 0,
}

# Presets must not inject AQ/WQ: derivation owns them (a preset value reads as explicit).
PIPELINE_MODE_PRESETS: Dict[str, Dict[str, object]] = {
    "vanilla": {},
    "phased": {},
}

CONFIG_KEYS_SET: Set[str] = {
    "core_value_granularity", "degradation_tolerance", "spiking_family", "spiking_variant", "spiking_mode", "firing_mode",
    "spike_generation_mode", "encoding_layer_placement", "negative_value_shift", "thresholding_mode",
    "spike_encoding_seed", "cycle_accurate_lif_forward", "model_config_mode", "hw_config_mode",
    "activation_scale_quantile", "kd_ce_alpha", "kd_temperature", "activation_quantization", "weight_quantization",
    "pruning", "pruning_fraction", "prune_sparsity", "elimination_propagation", "elimination_constant_folding",
    "prune_criterion", "prune_group_size", "scale_migration", "scale_migration_clip_ratio", "weight_source",
    "preload_weights", "pretrained_weight_set", "pretrained_weight_sets", "model_type", "device", "input_shape",
    "input_size", "num_classes", "model_config", "model_factory", "lr", "lr_range_min", "lr_range_max", "cores",
    "simulation_steps", "arch_search", "target_tq", "cores_per_tile", "tile_grid_rows", "tile_grid_cols", "allow_coalescing",
    "activity_factor", "pass_buffer_capacity_bytes",
    # Bias-row splitting: how a param-encoded bias rides always-on core rows.
    "bias_row_splitting", "bias_rows_per_perceptron",
    "allow_neuron_splitting", "allow_per_layer_s", "allow_scheduling", "max_schedule_passes",
    "scheduling_latency_weight", "weight_bits", "activation_bits", "tuning_budget_scale",
    "tuning_budget_scale_ramp_steps", "tuner_target_floor_ratio", "paired_confirm_batches", "s_allocation",
    "s_allocation_explicit", "s_allocation_budget", "ttfs_genuine_blend_ce_alpha", "finetune_epochs", "finetune_lr",
    "batch_size", "tuning_batch_size", "preprocessing", "training_recipe", "tuning_recipe",
    "activation_analysis_batch_size", "generate_visualizations", "max_simulation_samples",
    "deployment_metric_full_eval", "eval_max_samples", "seed", "enable_nevresim_simulation",
    "nevresim_connectivity_mode", "enable_loihi_simulation", "enable_sanafe_simulation", "enable_training_noise",
    "ttfs_cycle_schedule", "ttfs_finetune_kd_against_rung2", "scm_degradation_tolerance", "nf_scm_parity_samples",
    "nf_scm_parity_atol", "nf_scm_parity_max_mismatch_fraction", "nf_scm_parity_min_agreement",
    "scm_torch_sim_parity_check", "scm_torch_sim_parity_samples", "scm_torch_sim_parity_min_agreement",
    "onchip_majority_gate", "onchip_min_fraction", "onchip_majority_fraction", "pretrain_floor_chance_multiple",
    "capacity_gate", "loihi_parity_sample_index", "sanafe_sample_count", "sanafe_arch_preset", "sanafe_custom_arch_path",
    # [ODIN P7a, P8] the device backend (enable + device selection) and the HACC export (enable + campaign).
    "enable_odin_fpga_simulation", "odin_fpga_transport", "odin_fpga_sample_count", "odin_fpga_xclbin_path",
    "odin_fpga_device_index", "enable_odin_hacc_export", "odin_hacc_bundle_samples",
    "odin_hacc_certification_samples", "odin_hacc_bundle_name",
    "sanafe_log_potential_trace", "simulation_batch_count", "simulation_batch_size", "simulation_step_timeout_s",
    # Endpoint floor: RUN-total STEP budget (never wall) + [C3'] min-cover.
    "endpoint_floor_steps", "endpoint_floor_min_cover_steps",
    # [MBH-DRAWS] best-of-N conversion draws (1 = single-draw, bit-identical).
    "conversion_draws",
    # WQ knobs, both ConversionPolicy-recipe-defaulted: the endpoint step cap
    # and the [M2/R1] two-scale projection grids (ttfs_cycle_based + lif).
    "wq_endpoint_recovery_steps", "wq_two_scale_projection",
    # LIF deployment-exactness promotions (lif_deployment_exactness.md §7):
    # the recipe arms the C2/C3/C4/C5 corrections for lif (C3 per R5,
    # lossless_refinement_ledger.md §2B). All default OFF here.
    "lif_membrane_readout", "lif_affine_fold", "lif_exact_qat", "lif_exact_qat_walk_recovery", "ttfsq_exact_qat",
    "casc_exact_qat", "lif_exact_qat_kd", "lif_aq_negative_boundary", "lif_per_hop_retiming",
    "lif_depth_balancing_relays",
    # Sync deployment-exactness promotions (sync_deployment_exactness.md §7):
    # the [S3/R6] sequential first-moment fold at the AQ endpoint and the
    # [E3/R7] comparator-side half-step contract flag. Both default OFF
    # (mechanism landed; arming is a recipe decision).
    "sync_first_moment_fold", "comparator_half_step", "sync_exact_qat_theta",
    # [S2/R3] per-channel theta (lif + sync matching-axis hops) and [S1/R4]
    # S-aware quantile descent; default OFF, arming is a recipe decision.
    "per_channel_theta", "s_aware_theta_quantile",
    # Every-endpoint D-hat target floor (recipe may set it).
    "endpoint_target_floor", "origin_teacher_kd", "origin_anchored_compact", "spike_phase_dither", "lif_membrane_init",
    "lif_window_firing", "spike_count_parity_samples", "aa_endpoint_recovery_steps",
    "tuning_lossless_entry_fast_path", "endpoint_target_margin", "activation_scale_policy", "core_semantics",
    "value_parity_samples", "wq_host_normalization_batches",  # [U-POST G1] WQ's host normalizations
    # [ODIN P1] the soma-law axes (derived defaults, no schema default) and their platform widths.
    "firing_granularity", "membrane_arithmetic", "membrane_bits", "membrane_signed", "weight_sign_granularity",
    # torch DataLoader worker count; read via config.get with a fallback of 4.
    "num_workers", "proven_recovery_depth",
    # Keys with NO default, where absence is meaningful: workload-profile-injectable ones, and the target's declared physics (no profile => no absolute area/energy number at all, never a defaulted one).
    "input_data_scale", "eval_subsample_target", "tuning_step_cap_epochs", "calibration_set_policy", "prefix_stage_lr",
    "endpoint_floor_lr", "platform_physics_profile", "platform_physics_overrides",
    # Wave 1 declarations (registry/entries_{lowering,target,write,readout,residency}.py): no
    # defaults, so an absent key leaves every resolution and program byte for byte.
    "decompose_leaf_modules", "target", "target_overrides", "target_claim_class",
    "target_faithfulness_class", "readout_law", "inference_batch_K", "write_overlap",
    "write_ports", "inference_rate_hz", "min_lifetime_hours", "residency_plan",
    # Wave 2 N2 declaration (registry/entries_readout.py): no default, absent is G2's per-perceptron law.
    "readout_ranges", "host_kernel_evaluation",  # U-PS (entries_host.py): absent, host kernels run on their batch
    # Wave 2 (registry/entries_residency.py): no default, an absent key leaves every program byte for byte.
    "position_multiplexing", "pipelined_multiplexing", "carry_buffer_bytes", "reduction_core_banks", "multiplexed_layers",
    "layer_replication", "wavefront_group_cores",  # [thru:k] no default, absent is one copy per bank byte for byte
    "layer_copies",  # [resident] no default, absent is the owner's fill rule byte for byte
    "batch_pipeline_slots", "carry_input_slots",  # [thru:w2] no default, absent is one input per run byte for byte
    # Wave 2 WI-5a to WI-5c declarations (registry/entries_grids.py): no default, absent is the calibrated,
    # integer-lattice, weight-grid-bias program.
    "quantizer_state", "weight_scale_rule", "bias_resolution", "weight_scale_granularity",
    # Wave 2 WI-5e (registry/entries_lanes.py): no default, absent is the lane-free MVM contract.
    "onchip_arithmetic",
    # Wave 2 WI-5g (registry/entries_core_types.py): no default, absent binds no layer to a core type.
    "layer_core_types",
    # U-S (registry/entries_census.py): no default, absent runs no event census and seals every record byte for byte.
    "event_census_samples",
    # U-HV (registry/entries_odin_hacc.py): no default, absent is the development split for both ODIN steps.
    "odin_sample_split",
    "readout_aware_training",  # U-ADC (registry/entries_endpoint.py): no default, absent is the law-free recovery
}


def _copy_recipe_blocks(out: Dict[str, object]) -> Dict[str, object]:
    """Shallow-copy nested recipe dicts so callers can mutate them safely."""
    for key in ("training_recipe", "tuning_recipe"):
        value = out.get(key)
        if isinstance(value, dict):
            out[key] = dict(value)
    return out


def get_default_deployment_parameters() -> Dict[str, object]:
    """Return a copy of default deployment parameters."""
    return _copy_recipe_blocks(dict(DEFAULT_DEPLOYMENT_PARAMETERS))


def get_default_training_recipe() -> Dict[str, object]:
    """Return a copy of the default training recipe (AdamW + cosine + LLRD)."""
    return dict(DEFAULT_TRAINING_RECIPE)


def get_default_tuning_recipe() -> Dict[str, object]:
    """Return a copy of the default tuning recipe (AdamW, no LLRD, no warmup)."""
    return dict(DEFAULT_TUNING_RECIPE)


def get_default_platform_constraints() -> Dict[str, object]:
    """Return a copy of default platform constraints."""
    return dict(DEFAULT_PLATFORM_CONSTRAINTS)


def get_user_default_deployment_parameters() -> Dict[str, object]:
    """Return user-facing deployment defaults (wizard/template starting points)."""
    from mimarsinan.config_schema.namespaced_schema import keys_with_exposure

    user_keys = set(keys_with_exposure("user")) | {
        "model_type",
        "model_config",
        "arch_search",
        "encoding_layer_placement",
        "negative_value_shift",
        "pruning",
        "pruning_fraction",
        "weight_source",
        "finetune_epochs",
        "finetune_lr",
        "batch_size",
        "preprocessing",
        "max_simulation_samples",
    }
    out = {k: v for k, v in DEFAULT_DEPLOYMENT_PARAMETERS.items() if k in user_keys}
    return _copy_recipe_blocks(out)


def get_system_default_deployment_parameters() -> Dict[str, object]:
    """Return internal/system deployment defaults hidden from saved user config."""
    user_keys = set(get_user_default_deployment_parameters())
    out = {k: v for k, v in DEFAULT_DEPLOYMENT_PARAMETERS.items() if k not in user_keys}
    return _copy_recipe_blocks(out)


def get_user_default_platform_constraints() -> Dict[str, object]:
    """Return user-facing platform defaults."""
    from mimarsinan.config_schema.namespaced_schema import keys_with_exposure

    user_keys = set(keys_with_exposure("user")) | {
        "max_axons",
        "max_neurons",
        "has_bias",
        "search_space",
        "mode",
        "user",
        "auto",
        "fixed",
    }
    return {k: v for k, v in DEFAULT_PLATFORM_CONSTRAINTS.items() if k in user_keys}


def get_system_default_platform_constraints() -> Dict[str, object]:
    """Return internal/system platform defaults."""
    user_keys = set(get_user_default_platform_constraints())
    return {k: v for k, v in DEFAULT_PLATFORM_CONSTRAINTS.items() if k not in user_keys}


def get_pipeline_mode_presets() -> Dict[str, Dict[str, object]]:
    """Return a copy of pipeline-mode presets."""
    return {k: dict(v) for k, v in PIPELINE_MODE_PRESETS.items()}


# Every defaulted key is by definition a key the pipeline reads.
CONFIG_KEYS_SET |= set(DEFAULT_DEPLOYMENT_PARAMETERS)


def get_config_keys_set() -> Set[str]:
    """Return the set of config keys read by the pipeline (read-only)."""
    return CONFIG_KEYS_SET


def apply_preset(pipeline_mode: str, deployment_parameters: Dict[str, object]) -> None:
    """
    Merge pipeline_mode preset into deployment_parameters with setdefault.

    Explicit user values in deployment_parameters are preserved.
    """
    preset = PIPELINE_MODE_PRESETS.get(pipeline_mode, {})
    for key, value in preset.items():
        deployment_parameters.setdefault(key, value)
