"""Every registry entry, in declaration order (the wizard's): one module of entries per topic."""

from __future__ import annotations

from typing import Tuple

from mimarsinan.config_schema.registry.entries_census import ENTRIES as _CENSUS
from mimarsinan.config_schema.registry.entries_conversion import ENTRIES as _CONVERSION
from mimarsinan.config_schema.registry.entries_core_types import ENTRIES as _CORE_TYPES
from mimarsinan.config_schema.registry.entries_endpoint import ENTRIES as _ENDPOINT
from mimarsinan.config_schema.registry.entries_execution import ENTRIES as _EXECUTION
from mimarsinan.config_schema.registry.entries_grids import ENTRIES as _GRIDS
from mimarsinan.config_schema.registry.entries_host import ENTRIES as _HOST
from mimarsinan.config_schema.registry.entries_lanes import ENTRIES as _LANES
from mimarsinan.config_schema.registry.entries_lowering import ENTRIES as _LOWERING
from mimarsinan.config_schema.registry.entries_model import ENTRIES as _MODEL
from mimarsinan.config_schema.registry.entries_odin_fpga import ENTRIES as _ODIN_FPGA
from mimarsinan.config_schema.registry.entries_odin_hacc import ENTRIES as _ODIN_HACC
from mimarsinan.config_schema.registry.entries_overlap import ENTRIES as _OVERLAP
from mimarsinan.config_schema.registry.entries_physics import ENTRIES as _PHYSICS
from mimarsinan.config_schema.registry.entries_platform import ENTRIES as _PLATFORM
from mimarsinan.config_schema.registry.entries_pruning import ENTRIES as _PRUNING
from mimarsinan.config_schema.registry.entries_readout import ENTRIES as _READOUT
from mimarsinan.config_schema.registry.entries_residency import ENTRIES as _RESIDENCY
from mimarsinan.config_schema.registry.entries_run import ENTRIES as _RUN
from mimarsinan.config_schema.registry.entries_semantics import ENTRIES as _SEMANTICS
from mimarsinan.config_schema.registry.entries_soma import ENTRIES as _SOMA
from mimarsinan.config_schema.registry.entries_target import ENTRIES as _TARGET
from mimarsinan.config_schema.registry.entries_tuning import ENTRIES as _TUNING
from mimarsinan.config_schema.registry.entries_write import ENTRIES as _WRITE
from mimarsinan.config_schema.registry.types import ConfigKeySchema

#: A new topic's module joins at the end, so the order of the keys before it stays.
ALL_ENTRIES: Tuple[ConfigKeySchema, ...] = (
    _RUN + _MODEL + _SEMANTICS + _SOMA + _CONVERSION + _PRUNING + _TUNING + _ENDPOINT + _EXECUTION + _PLATFORM
    + _ODIN_FPGA + _ODIN_HACC + _PHYSICS + _HOST + _LOWERING + _TARGET + _WRITE + _READOUT + _RESIDENCY + _GRIDS
    + _LANES + _CORE_TYPES + _CENSUS + _OVERLAP
)
