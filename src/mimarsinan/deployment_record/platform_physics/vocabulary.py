"""The closed vocabulary of declarable physics constants, as data.

Each row is ``(key, group, dimension, display_unit, multiplicand, doc)``. The
``multiplicand`` names the recorded quantity the constant is priced against — a bare
"energy" number is unusable, so the pairing is declared here rather than discovered at
a pricing site. Execution POLICY (overlap, residency-across-batch, schedule policy) is
deliberately absent: physics is banded numbers only, and policy already lives on the
platform-constraints surface.
"""

from __future__ import annotations

from typing import Mapping, Tuple

from mimarsinan.deployment_record.platform_physics.hosts.rows import HOST, HOST_ROWS
from mimarsinan.deployment_record.platform_physics.rows import (
    aggregate, array, chip, movement, neuron, periphery, programming, store,
)
from mimarsinan.deployment_record.platform_physics.rows.groups import (
    AGGREGATE, ARRAY, COMPUTE, GLOBAL, INTERCONNECT, NEURON, PERIPHERY, PROGRAMMING, SYNC, Row,
)

#: Declaration order is the wizard's panel order.
GROUPS: Tuple[str, ...] = (
    ARRAY,
    PERIPHERY,
    NEURON,
    COMPUTE,
    INTERCONNECT,
    PROGRAMMING,
    SYNC,
    GLOBAL,
    HOST,
    AGGREGATE,
)

#: One module of rows per topic (``rows/``), in panel order.
ROWS: Tuple[Row, ...] = (
    array.ROWS + periphery.ROWS + neuron.ROWS + movement.ROWS + store.ROWS + programming.ROWS
    + chip.ROWS + HOST_ROWS + aggregate.ROWS
)

#: An aggregate constant already contains the terms it supersedes; pricing must use the
#: aggregate OR the decomposition, never both, or every component is counted twice.
SUPERSEDES: Mapping[str, Tuple[str, ...]] = {
    "area_per_core_total": (
        "area_per_cell",
        "area_per_cell_per_weight_bit",
        "area_per_adc",
        "area_per_row_driver",
        "area_per_neuron_logic",
        "area_per_state_bit",
        "area_per_router",
        "area_per_tile_fixed",
    ),
    "e_synaptic_event_total": (
        "e_mac",
        "e_adc_conversion",
        "e_row_drive",
        "e_local_mem_read_per_byte",  # [U-ENERGY class 3] the whole-system figure holds a core's local memories
        "e_local_mem_write_per_byte",
        "e_neuron_update",
        "e_leak_per_neuron_step",
        "e_intra_tile_packet",
        "e_inter_tile_hop",
        "e_noc_value_per_byte_hop",
        "p_static_per_core",
        "p_static_global",
    ),
}

#: [U-C C-1] The decision class of a declaration of each constant (the registry's class names, data only). A constant
#: whose only reader is the lifetime the write law judges against ``min_lifetime_hours`` moves only which programs are
#: admitted: a capacity the built program is judged against without being shaped by it (the class rule), so it is
#: admissibility-bearing; every other constant is priced, so cost-only.
LIFETIME_JUDGED: Tuple[str, ...] = ("endurance_cycles", "pulses_per_write")
_JUDGED = ("admissibility_bearing", "read only by the lifetime the write law judges against min_lifetime_hours: a "
                                    "declaration moves which programs are admitted, never a priced term")
_PRICED = ("cost_only", "a constant the cost model prices with; nothing else reads it")


def decision_class_of(key: str) -> Tuple[str, str]:
    """(class, reason) of a declaration of the vocabulary constant ``key``; an unknown key refuses (KeyError)."""
    if key not in {row[0] for row in ROWS}:
        raise KeyError(f"{key!r} is not a declarable physics constant")
    return _JUDGED if key in LIFETIME_JUDGED else _PRICED
