"""Registry entries: the write-law policy keys, with the batch, the rate and the lifetime floor its terms read."""

from __future__ import annotations

from mimarsinan.config_schema.registry.core_type_doors import platform_sign_errors as platform_sign_errors
from mimarsinan.config_schema.registry.core_type_schema import CORE_TYPE_SCHEMA as CORE_TYPE_SCHEMA
from mimarsinan.config_schema.registry.decision_classes import COST_ONLY
from mimarsinan.config_schema.registry.injected_declarations import (
    INJECTED_DECLARATIONS as INJECTED_DECLARATIONS, PREPROCESSING_SCHEMA as PREPROCESSING_SCHEMA,
    RECIPE_SCHEMA as RECIPE_SCHEMA, s_allocation_as_read as s_allocation_as_read,
)
from mimarsinan.config_schema.registry.platform_bias_mode import (
    PLATFORM_BIAS_PATHS as PLATFORM_BIAS_PATHS, conflicting_platform_bias_error as conflicting_platform_bias_error,
    platform_bias_declarations as platform_bias_declarations, platform_bias_errors as platform_bias_errors,
    platform_bias_mode as platform_bias_mode,
)
from mimarsinan.config_schema.registry.types import Category, ConfigKeySchema as _E, FieldType as T
from mimarsinan.config_schema.registry.value_schema import ValueSchema
from mimarsinan.mapping.support.period_census import WRITE_OVERLAP_MODES

_PC = "platform_constraints"
_OWNER = "deployment_record.cost"

WRITE_OVERLAP_SCHEMA = ValueSchema(
    kind=T.JSON,
    fields={
        "mode": ValueSchema(kind=T.ENUM, options=WRITE_OVERLAP_MODES, decision_class=COST_ONLY,
                            doc="writes exposed or hidden behind compute: write time only"),
        "shadow_capacity_fraction": ValueSchema(
            kind=T.FLOAT, low=0.0, high=1.0, high_exclusive=True, decision_class=COST_ONLY,
            doc="array share lost to shadow buffering: write time only", absent_means="0"),
    },
    required=("mode",),
)

ENTRIES = (
    _E("inference_batch_K", section=_PC, group="mapping_strategy", owner=_OWNER, type=T.INT,
       category=Category.ADVANCED, exposure="user", label="Inference Batch K",
       effect="Inferences served per weight-programming period (write terms at batch K)",
       doc="Inferences each programmed period serves: backing-store writes are amortized over "
           "K, producer writes are charged per inference. Absent: no batch is declared and no "
           "write-at-K term is emitted.",
       bounds=(1, None), passthrough=True,
       empty_means="no batch declared — no write-at-K term is emitted"),
    _E("write_overlap", section=_PC, group="hardware", owner=_OWNER, type=T.JSON,
       category=Category.ADVANCED, exposure="user", label="Write Overlap",
       effect="Whether array writes are exposed after compute or hidden behind it",
       doc="The write-compute overlap discipline: serial exposes every write, overlapped hides "
           "writes behind the previous pass's compute after the declared shadow-capacity loss.",
       value_schema=WRITE_OVERLAP_SCHEMA, passthrough=True,
       empty_means="serial, shadow capacity 0"),
    _E("write_ports", section=_PC, group="hardware", owner=_OWNER, type=T.INT,
       category=Category.ADVANCED, exposure="user", label="Write Ports",
       effect="Concurrent write ports of the chip",
       doc="Write ports that commit to the arrays concurrently; the exposed write time divides "
           "by them.",
       bounds=(1, None), passthrough=True, empty_means="1 — one write port"),
    _E("inference_rate_hz", section=_PC, group="mapping_strategy", owner=_OWNER, type=T.FLOAT,
       category=Category.ADVANCED, exposure="user", label="Inference Rate", unit="Hz",
       effect="Converts the write-endurance lifetime from inferences to hours",
       doc="The declared inference rate: the lifetime the endurance rows price in inferences "
           "is also reported in hours.",
       bounds=(0.0, None), exclusive_bounds=(True, False), passthrough=True,
       empty_means="lifetime reported in inferences only"),
    _E("min_lifetime_hours", section=_PC, group="hardware", owner=_OWNER, type=T.FLOAT,
       category=Category.ADVANCED, exposure="user", label="Minimum Lifetime", unit="h",
       effect="A program whose write-endurance lifetime falls below this is inadmissible",
       doc="The lifetime floor: a program whose priced endurance lifetime is shorter is "
           "inadmissible by name, with every priced term still reported.",
       bounds=(0.0, None), exclusive_bounds=(True, False), passthrough=True,
       empty_means="no lifetime floor"),
    _E("min_inference_rate_hz", section=_PC, group="hardware", owner=_OWNER, type=T.FLOAT,
       category=Category.ADVANCED, exposure="user", label="Required Inference Rate", unit="Hz",
       effect="A program that sustains fewer inferences per second at its batch is inadmissible",
       doc="The rate floor: a program whose priced latency at inference_batch_K, weight writes and host work "
           "included, sustains fewer inferences per second is inadmissible by name (rate_admissible), beside the "
           "endurance verdict. The least batch that meets the rate and the lifetime at the lower of the required and "
           "the sustained rate are priced with it. It needs inference_batch_K.",
       bounds=(0.0, None), exclusive_bounds=(True, False), passthrough=True,
       empty_means="no required rate"),
)
