"""Registry entries: weight writes and transfers of carried values beside the computation (``mapping/support/overlap``)."""

from __future__ import annotations

from mimarsinan.config_schema.registry.relevance import Relevance as R
from mimarsinan.config_schema.registry.types import (
    Category,
    ConfigKeySchema as _E,
    FieldType as T,
)

_OWNER = "mapping/support/overlap/declaration"

ENTRIES = (
    _E("write_bytes_beside_pass", section="platform_constraints", group="mapping_strategy",
       owner=_OWNER, type=T.INT,
       category=Category.ADVANCED, exposure="user", label="Weight Bytes Beside a Pass", unit="B",
       effect="The chip writes weights of the next load while the present load computes",
       doc="Mapping decision under group_serves_batch and products_per_barrier: up to this many bytes of weights are "
           "written beside each pass, into cores that compute nothing in the pass's barrier interval: cores that the "
           "present load leaves free or has used for the last time, and cores whose own first product comes later. The "
           "program states which core takes which weights in which interval, and an interval lasts as long as the "
           "longer of its computation and its writes and transfers. Absent, no core is written while cores compute. "
           "Outputs are unchanged.",
       passthrough=True, relevant=R.when_true("group_serves_batch"), bounds=(1, None),
       empty_means="each load is written before it computes, the program byte for byte"),
    _E("transfer_bytes_beside_pass", section="platform_constraints", group="mapping_strategy",
       owner=_OWNER, type=T.INT,
       category=Category.ADVANCED, exposure="user", label="Carried Bytes Beside a Pass", unit="B",
       effect="Values that wait outside the chip move while the chip computes",
       doc="Mapping decision under group_serves_batch and products_per_barrier: up to this many bytes of carried values "
           "move between the chip's store and its buffer beside each pass. A value enters the buffer in the interval "
           "before the first one that reads it, leaves it in the interval after the one that makes it, and takes room "
           "in the on-chip carry buffer in both. Writes and transfers share the time beside a pass. Absent, values move "
           "while no core computes. Outputs are unchanged.",
       passthrough=True, relevant=R.when_true("group_serves_batch"), bounds=(1, None),
       empty_means="values move while no core computes, the program byte for byte"),
)
