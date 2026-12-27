"""Decision classes: the mapping strategy's keys that shape the converted network."""

from __future__ import annotations

from typing import Mapping, Tuple

from mimarsinan.config_schema.registry.key_classes.vocabulary import FB, PRUNING, RESERVED_S

KEY_CLASSES: Mapping[str, Tuple[str, str]] = {
    "encoding_layer_placement": (FB, "moves the encoder between host and chip; transparency not yet proven"),
    "negative_value_shift": (FB, "a calibrated shift or host subsume-forward at negative boundaries"),
    "lif_per_hop_retiming": (FB, "re-times every hop boundary"),
    "lif_depth_balancing_relays": (FB, "changes the spike arrival of unequal-depth fan-in"),
    "scale_migration": (FB, "moves per-channel scales onto the quantization grids"),
    "scale_migration_clip_ratio": (FB, "clips the migrated per-channel scales"),
    "s_allocation": RESERVED_S,
    "s_allocation_explicit": RESERVED_S,
    "s_allocation_budget": RESERVED_S,
    "pruning": PRUNING,
    "pruning_fraction": PRUNING,
    "prune_sparsity": PRUNING,
    "prune_criterion": PRUNING,
    "prune_group_size": PRUNING,
    "elimination_propagation": (FB, "how far pruning seeds propagate; exactness not yet in the theorem box"),
    "elimination_constant_folding": (FB, "folds constant rows into bias carriers; exactness not yet proven"),
    # Owner's S0 review: the strongest consumer rules. On spiking cores the moved projection rides the
    # activation grid; on value (MVM) cores the decomposition is exact (a theorem-box finding).
    "decompose_leaf_modules": (FB, "moves leaf projections onto cores: on spiking cores the projection "
                                   "rides the activation grid (exact on value cores, a theorem-box finding)"),
    "grouped_convolutions_on_cores": (FB, "moves grouped and depthwise convolutions from the host onto cores, whose "
                                          "outputs then ride the readout grid"),
}
