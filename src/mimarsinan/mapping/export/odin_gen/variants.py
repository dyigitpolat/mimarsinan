"""The named variant catalog: the specs the cosim gates prove and P8 measures.

ONE list, so the compile-limits study cannot report resources for a geometry no
cosimulation ever proved, and a gate cannot prove a geometry the study never
costs. Every entry is a projection of a declared core type times a resolved
``SomaLaw`` -- the specs are never written down as literals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.mapping.export.odin_gen.spec import CoreSpec

#: The generated substrate signs its own synapse cell, which is the OTHER value
#: of the weight-sign axis from the stock crossbar's per-row SPI_SYN_SIGN.
SIGN_GRANULARITY = "per_synapse"

WEIGHT_BITS = 4

_BASE: Mapping[str, Any] = {
    "spiking_family": "lif", "spiking_variant": "streamed",
    "firing_mode": "Novena", "thresholding_mode": "<=",
}


def per_event_law(membrane_bits: int) -> SomaLaw:
    """The event-serial law on an unsigned register of the declared width."""
    return SomaLaw.resolve({
        **_BASE, "firing_granularity": "per_event", "membrane_bits": membrane_bits,
    })


def sync_fire_law(membrane_bits: int) -> SomaLaw:
    """The sync-fire law: per-cycle compare on a two's-complement register."""
    return SomaLaw.resolve({
        **_BASE, "membrane_bits": membrane_bits, "membrane_signed": True,
    })


def unbounded_law() -> SomaLaw:
    """The contract the sync-fire law claims to reproduce exactly."""
    return SomaLaw.resolve(dict(_BASE))


def spec_for(law: SomaLaw, *, axons: int, neurons: int, count: int = 1,
             weight_bits: int = WEIGHT_BITS) -> CoreSpec:
    """One declared core type times the law -- the projection, never a literal."""
    return CoreSpec.project(
        {"max_axons": axons, "max_neurons": neurons, "count": count,
         "has_bias": False},
        soma_law=law, weight_bits=weight_bits,
        weight_sign_granularity=SIGN_GRANULARITY,
    )


@dataclass(frozen=True)
class NamedVariant:
    """One proven variant: its spec, the gate that proved it, and its memories."""

    name: str
    spec: CoreSpec
    proven_by: str

    def memory_shapes(self) -> Tuple[Dict[str, Any], ...]:
        """Every array the generated core declares, as words x width x bits.

        Read straight off the template's declarations (``syn_mem``, ``thr_arr``,
        ``vmem_arr``) through the spec that sized them, so the bit arithmetic in
        the compile-limits study is the RTL's own and not a second derivation.
        """
        spec = self.spec
        return tuple(
            {"array": array, "words": words, "width": width,
             "bits": words * width}
            for array, words, width in (
                ("syn_mem", spec.synapse_depth, 32),
                ("thr_arr", spec.max_neurons, spec.membrane_bits),
                ("vmem_arr", spec.max_neurons, spec.membrane_bits),
            )
        )


#: The GENERATED variants plan §7 row 20 proves at zero difference.
PROVEN_VARIANTS: Tuple[NamedVariant, ...] = (
    NamedVariant(
        name="gen_a128n128_mb8_per_event",
        spec=spec_for(per_event_law(8), axons=128, neurons=128),
        proven_by="tests/integration/test_odin_gen_geometry.py::small_variant",
    ),
    NamedVariant(
        name="gen_a512n256_mb16_per_event",
        spec=spec_for(per_event_law(16), axons=512, neurons=256),
        proven_by="tests/integration/test_odin_gen_geometry.py::wide_variant",
    ),
    NamedVariant(
        name="gen_a256n256_mb16s_sync_fire",
        spec=spec_for(sync_fire_law(16), axons=256, neurons=256),
        proven_by="tests/integration/test_odin_gen_sync_fire.py",
    ),
    # The WIDE chip config's core. Both axes the stock geometry refuses move at
    # once: 1024 axon rows (a 784-line raster maps whole, and per-synapse signs
    # spend one row per slot rather than the stock pair) and an 8-bit synapse
    # cell whose weight grid is [-128, 127] instead of the stock cell's
    # magnitude-plus-row-sign [-7, 7].
    NamedVariant(
        name="gen_a1024n256_mb16w8_per_event",
        spec=spec_for(per_event_law(16), axons=1024, neurons=256,
                      weight_bits=8),
        proven_by="tests/integration/test_odin_gen_geometry.py::wide_chip_variant",
    ),
)

#: The GEOMETRY FAMILY of the wide chip: the same cell, the same register and
#: the same law, with the neuron axis moved to both ends of the emitted envelope.
#: 16 x 64, 4 x 256 and 2 x 512 neurons are the same 1,024 neurons in three core
#: granularities, so one network deploys on all three and only the cost-only
#: choices (core geometry, core count, pass count) differ. Cosimulated like the
#: catalog above; their FPGA cost is measured by place and route (the Vivado
#: core sweep of the strengthening campaign), not by the yosys compile-limits
#: study, whose rows stay the catalog above.
FAMILY_VARIANTS: Tuple[NamedVariant, ...] = (
    NamedVariant(
        name="gen_a1024n64_mb16w8_per_event",
        spec=spec_for(per_event_law(16), axons=1024, neurons=64,
                      weight_bits=8),
        proven_by="tests/integration/test_odin_gen_geometry.py::family_variant",
    ),
    NamedVariant(
        name="gen_a1024n512_mb16w8_per_event",
        spec=spec_for(per_event_law(16), axons=1024, neurons=512,
                      weight_bits=8),
        proven_by="tests/integration/test_odin_gen_geometry.py::family_variant",
    ),
    # The closed loop's choice (strengthening campaign, fpga/closed_loop): the
    # same cell, register and law at 512 axons x 16 neurons, the geometry its
    # resource and timing model ranks first for the wide MLP when many compute
    # units run one layer's passes at the same time.
    NamedVariant(
        name="gen_a512n16_mb16w8_per_event",
        spec=spec_for(per_event_law(16), axons=512, neurons=16,
                      weight_bits=8),
        proven_by="tests/integration/test_odin_gen_geometry.py::loop_variant",
    ),
)

#: The variant the WIDE chip configuration builds its fabric around.
WIDE_CHIP_VARIANT = "gen_a1024n256_mb16w8_per_event"

#: The variants the SMALL-core and LARGE-core chip configurations build around.
SMALL_CHIP_VARIANT = "gen_a1024n64_mb16w8_per_event"
LARGE_CHIP_VARIANT = "gen_a1024n512_mb16w8_per_event"
LOOP_CHIP_VARIANT = "gen_a512n16_mb16w8_per_event"


def variant_named(name: str) -> NamedVariant:
    """The catalog entry of ``name``, refusing one the catalog does not carry."""
    for variant in PROVEN_VARIANTS + FAMILY_VARIANTS:
        if variant.name == name:
            return variant
    raise KeyError(
        f"{name!r} is not a proven variant; the catalog carries "
        f"{', '.join(v.name for v in PROVEN_VARIANTS + FAMILY_VARIANTS)}")
