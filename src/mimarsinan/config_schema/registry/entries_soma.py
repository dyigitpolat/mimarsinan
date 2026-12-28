"""Registry entries: the soma-law axes and the platform widths that drive them."""

from __future__ import annotations

from mimarsinan.chip_simulation.membrane_leak import (
    LEAK_FORMS,
    MAX_LEAK_AMOUNT,
    MEMBRANE_LEAK_KEY,
    MEMBRANE_LEAKS,
    STEP_LEAK,
)
from mimarsinan.chip_simulation.soma_axes import (
    FIRING_GRANULARITIES,
    FIRING_GRANULARITY_KEY,
    MEMBRANE_ARITHMETIC_KEY,
    MEMBRANE_ARITHMETICS,
    SOMA_LEGAL_VALUES,
    WEIGHT_SIGN_GRANULARITIES,
    derived_firing_granularity,
    derived_membrane_arithmetic,
)
from mimarsinan.config_schema.registry.relevance import Relevance as R
from mimarsinan.config_schema.registry.types import (
    Category,
    ConfigKeySchema as _E,
    FieldType as T,
)

_PC = "platform_constraints"


ENTRIES = (
    _E("firing_granularity", domain="event", group="spiking", owner="SomaLaw",
       type=T.ENUM, options=FIRING_GRANULARITIES, category=Category.ADVANCED,
       exposure="user", label="Firing Granularity",
       effect="WHEN the threshold is evaluated inside one cycle",
       doc="per_cycle: one compare per cycle on the reduced contribution (the "
           "law every deployment runs today). per_event: the threshold is "
           "checked after every arriving event occurrence in canonical order, "
           "emitting one spike and resetting per crossing, so a neuron may emit "
           "0, 1, or more spikes in a cycle. per_event is declarable only under "
           "the streamed LIF variant — a windowed hop collapses counts and "
           "would destroy the multiplicity.",
       provenance="derivation rule",
       derived_default=derived_firing_granularity,
       legal_values=SOMA_LEGAL_VALUES[FIRING_GRANULARITY_KEY],  # [U-LIF2 r3, n-1] the one soma table
       empty_means="per_cycle — today's one-compare-per-cycle law"),
    _E("membrane_arithmetic", domain="event", group="spiking", owner="SomaLaw",
       type=T.ENUM, options=MEMBRANE_ARITHMETICS, category=Category.ADVANCED,
       exposure="user", label="Membrane Arithmetic",
       effect="The membrane accumulator: unbounded, or a saturating unsigned register",
       doc="unbounded: today's signed accumulator with no clamp. "
           "saturating_unsigned: the membrane clamps to [0, 2^membrane_bits-1] "
           "on every update. saturating_signed: a two's-complement register "
           "clamping to [-2^(membrane_bits-1), 2^(membrane_bits-1)-1], so a "
           "net-negative cycle keeps its charge instead of flooring at zero. "
           "BITS-DRIVEN like weight quantization — declaring platform "
           "membrane_bits IS declaring a saturating register and "
           "membrane_signed says which one; a contradicting explicit value is "
           "refused by key.",
       provenance="derivation rule",
       derived_default=derived_membrane_arithmetic,
       legal_values=SOMA_LEGAL_VALUES[MEMBRANE_ARITHMETIC_KEY],
       empty_means="derived from platform membrane_bits (0 -> unbounded)"),
    _E("membrane_bits", domain="event", section=_PC, group="hardware",
       owner="SomaLaw/platform", type=T.INT, category=Category.ADVANCED,
       exposure="user", label="Membrane Width",
       effect="Declares a fixed-width saturating membrane register",
       doc="Width of the target's membrane register in bits. 0 means the "
           "membrane is not a fixed-width register (the framework's unbounded "
           "accumulator). A positive width declares the saturating unsigned "
           "law, exactly as weight_bits declares a quantized artifact.",
       bounds=(0, 64)),
    _E("membrane_signed", domain="event", section=_PC, group="hardware",
       owner="SomaLaw/platform", type=T.BOOL, category=Category.ADVANCED,
       exposure="user", label="Signed Membrane Register",
       effect="Declares the fixed-width membrane register two's complement",
       doc="Whether the target's membrane register holds negative values. "
           "false (the default) is the unsigned register that floors at zero; "
           "true is the two's-complement register that clamps at "
           "-2^(membrane_bits-1). Signedness is physical structure, so it is "
           "declared beside membrane_bits and membrane_arithmetic falls out of "
           "the pair — nothing changes for a platform that declares no width."),
    _E("weight_sign_granularity", group="hardware", section=_PC,
       owner="mapping/packing", type=T.ENUM,
       options=WEIGHT_SIGN_GRANULARITIES, category=Category.ADVANCED,
       exposure="user", label="Weight Sign Granularity",
       effect="Where the weight sign physically lives on the target",
       doc="per_synapse: every synapse carries its own sign (the framework's "
           "signed weight grid). per_axon: the sign is a per-pre-synaptic-row "
           "property, so the representable magnitude range is symmetric and a "
           "logical row expands into an excitatory/inhibitory physical pair.",
       ),
    _E("membrane_leak", domain="event", group="spiking", owner="SomaLaw",
       type=T.ENUM, options=MEMBRANE_LEAKS, category=Category.ADVANCED,
       exposure="user", label="Membrane Leak",
       effect="What the membrane loses once per step of the neuron's own window",
       doc="none: the membrane keeps its charge. arithmetic_shift: u becomes u - (u >> k). constant_step: u moves k "
           "units towards zero and stops there; k is membrane_leak_amount. The leak acts on the chip's integer "
           "membrane after the reset, on the neuron's whole charge. It is legal under streamed LIF and under "
           "synchronized LIF that fires while integrating. A neuron that integrates its window before it emits, "
           "and the TTFS family, are refused. A pipeline run trains with the leak from weight quantization on, which "
           "sets the integer thresholds the leak counts in.",
       relevant=R.when("spiking_family", in_=("lif",)),
       legal_values=SOMA_LEGAL_VALUES[MEMBRANE_LEAK_KEY],
       empty_means="none: the membrane keeps its charge"),
    _E("membrane_leak_amount", domain="event", group="spiking", owner="SomaLaw",
       type=T.INT, category=Category.ADVANCED, exposure="user", label="Membrane Leak Amount",
       doc="k of the declared membrane_leak: the places of the arithmetic shift (at most 31), or the units of the "
           "constant step.",
       bounds=(1, MAX_LEAK_AMOUNT[STEP_LEAK]), relevant=R.when("membrane_leak", in_=LEAK_FORMS),
       empty_means="no leak is declared"),
)
