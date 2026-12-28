"""The core-type field schema: the fields of one ``cores`` entry, one table per topic."""

from __future__ import annotations

from typing import Mapping

from mimarsinan.config_schema.registry.decision_classes import COST_ONLY, FUNCTION_BEARING
from mimarsinan.config_schema.registry.types import FieldType as T
from mimarsinan.config_schema.registry.value_schema import ValueSchema
from mimarsinan.mapping.platform.cell_error import CELL_ERROR
from mimarsinan.mapping.platform.platform_constraints import PER_SYNAPSE, WEIGHT_SIGN_GRANULARITIES
from mimarsinan.mapping.support.period_census import OPERAND_WRITE_SOURCES, WRITE_GRANULARITIES

#: Geometry, bias, weight sign and weight width.
GEOMETRY_FIELDS: Mapping[str, ValueSchema] = {
    "max_axons": ValueSchema(kind=T.INT, low=1, decision_class=COST_ONLY,
                             doc="axons per core: tiling and packing only",
                             absent_means="undeclared; mapping needs it"),
    "max_neurons": ValueSchema(kind=T.INT, low=1, decision_class=COST_ONLY,
                               doc="neurons per core: tiling and packing only",
                               absent_means="undeclared; mapping needs it"),
    "count": ValueSchema(kind=T.INT, low=1, decision_class=COST_ONLY,
                         doc="cores of this type: packing and passes only",
                         absent_means="one core"),
    "has_bias": ValueSchema(kind=T.BOOL, decision_class=FUNCTION_BEARING,
                            doc="the bias mode changes the weight-quantization grid",
                            absent_means="the platform bias mode: the flat has_bias, else the nested "
                                         "platform_constraints.has_bias, else true (a bias lane)"),
    "weight_sign_granularity": ValueSchema(
        kind=T.ENUM, options=WEIGHT_SIGN_GRANULARITIES, decision_class=COST_ONLY,
        doc="one sign per synapse, or one per axon row: a mixed-sign input then takes two rows (W+ then W-, "
            "exact on the integer grid under every integer semantics; analytical TTFS, outside the integer "
            "scope, equal up to float rounding), so rows, packing and cost only",
        absent_means=f"{PER_SYNAPSE} (every synapse carries its own sign)"),
    "weight_bits": ValueSchema(kind=T.INT, low=2, high=32, decision_class=FUNCTION_BEARING,
                               doc="the cells' weight width: the grid of every layer the layer-to-type rule "
                                   "(layer_core_types) puts on this type, and the only type its cores pack onto",
                               absent_means="the platform weight_bits"),
}

#: How a write commits cells: write time only.
WRITE_FIELDS: Mapping[str, ValueSchema] = {
    "write_granularity": ValueSchema(kind=T.ENUM, options=WRITE_GRANULARITIES,
                                     decision_class=COST_ONLY,
                                     doc="the unit one write commits: write time only",
                                     absent_means="undeclared; a term needing it refuses by name"),
    "write_units_in_parallel": ValueSchema(kind=T.INT, low=1, decision_class=COST_ONLY,
                                           doc="units one write commits at once: write time only",
                                           absent_means="1"),
}

#: How a stored weight takes its cells.
CELL_FIELDS: Mapping[str, ValueSchema] = {
    "cells_per_weight": ValueSchema(kind=T.INT, low=1, decision_class=COST_ONLY, doc=(
        "[U-C4] array cells one stored weight occupies (a differential pair 2, a weight bit-sliced over narrower "
        "cells its slices): the cells a weight write writes and wears, and the cells area scales with; "
        "max_axons x max_neurons stay the weights the mapping packs, so cost only"),
        absent_means="1: one cell stores one weight"),
    "weight_cell_rows": ValueSchema(kind=T.INT, low=1, decision_class=COST_ONLY, doc=(
        "[U-C4] of a weight's cells_per_weight cells, those on adjacent rows of its column (a differential pair 2); "
        "the rest on adjacent columns of its row: cost only"), absent_means="required where cells_per_weight exceeds 1"),
    CELL_ERROR: ValueSchema(
        kind=T.JSON, decision_class=FUNCTION_BEARING,
        doc="the write error of the cells: a shipped description of a chip's published error (mapping/platform/"
            "cell_error), which the array executor draws per written cell; the outputs then follow a distribution",
        absent_means="an ideal array: every cell holds its weight, byte-identical",
        fields={
            "description": ValueSchema(kind=T.STR, min_length=1, decision_class=FUNCTION_BEARING,
                                       doc="the shipped cell-error description; a name none ships is refused by name",
                                       absent_means="required when cell_error is declared"),
            "curve": ValueSchema(kind=T.STR, min_length=1, decision_class=FUNCTION_BEARING,
                                 doc="its curve for cells that stay written between batches",
                                 absent_means="the description's default curve"),
            "rewritten_curve": ValueSchema(kind=T.STR, min_length=1, decision_class=FUNCTION_BEARING,
                                           doc="its curve for cells that each batch writes again",
                                           absent_means="the curve of the cells that stay written"),
        },
        required=("description",),
    ),
}

#: The physics profiles that price this type's writes and compute.
PHYSICS_FIELDS: Mapping[str, ValueSchema] = {
    "write_physics": ValueSchema(kind=T.STR, min_length=1, decision_class=COST_ONLY,
                                 doc="the write technology of this core type's cells (N2b): a shipped physics "
                                     "profile whose write rows price their write energy, write time and "
                                     "endurance, per core type; a name no profile ships is refused by name at "
                                     "resolution",
                                 absent_means="the chip's one physics (platform_physics_profile and its "
                                              "overrides)"),
    "compute_physics": ValueSchema(kind=T.STR, min_length=1, decision_class=COST_ONLY,
                                   doc="the compute technology of this core type's cells (E-6, N2 F5): a shipped "
                                       "physics profile whose compute row (e_mac) prices this core type's MAC "
                                       "events, per core type; a name no profile ships is refused by name at "
                                       "resolution",
                                   absent_means="the chip's one physics (platform_physics_profile and its "
                                                "overrides)"),
}

#: The payload of an operand core type.
OPERAND_FIELDS: Mapping[str, ValueSchema] = {
    "operand": ValueSchema(
        kind=T.JSON, decision_class=FUNCTION_BEARING,
        doc="an operand core type (N2): products of two activations leave the host for its cores, each "
            "bank's payload written per inference on its grid",
        absent_means="no operand core type: every product of two activations stays a host op, byte-identical",
        fields={
            "payload_bits": ValueSchema(kind=T.INT, low=2, decision_class=FUNCTION_BEARING,
                                        doc="the payload grid width: rounds every written operand",
                                        absent_means="required when operand is declared"),
            "write_source": ValueSchema(kind=T.ENUM, options=OPERAND_WRITE_SOURCES, decision_class=COST_ONLY,
                                        doc="who writes the payloads (a host op, or the producer's on-chip "
                                            "write-back): the same codes, priced apart, where every payload "
                                            "write copies its producer's codes (readout_ranges "
                                            "per_consumer_group, each stationary operand core-fed at "
                                            "payload_bits); on_chip on a program whose banks re-snap is "
                                            "refused by name at Operand Lowering",
                                        absent_means="host"),
        },
        required=("payload_bits",),
    ),
}

#: The fields of one ``cores`` entry (geometry, bias, weight sign, write); open: the parser flags the rest.
CORE_TYPE_SCHEMA = ValueSchema(
    kind=T.JSON,
    fields={**GEOMETRY_FIELDS, **WRITE_FIELDS, **CELL_FIELDS, **PHYSICS_FIELDS, **OPERAND_FIELDS},
    closed=False,
)
