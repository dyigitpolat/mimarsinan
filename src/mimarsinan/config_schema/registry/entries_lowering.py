"""Registry entries: lowering choices of the converter (leaf-module decomposition, grouped convolutions)."""

from __future__ import annotations

from mimarsinan.config_schema.registry.types import (
    Category,
    ConfigKeySchema as _E,
    FieldType as T,
)

ENTRIES = (
    _E("decompose_leaf_modules", group="mapping_strategy",
       owner="torch_mapping/leaf_decomposition", type=T.BOOL, category=Category.ADVANCED,
       exposure="user", label="Decompose Leaf Modules",
       effect="Lowers attention and recurrent leaf modules into core-mappable projections",
       doc="Whether the converter decomposes the leaf modules the tracer keeps whole "
           "(multi-head attention, transformer encoder layers, LSTM, GRU, RNN) into their "
           "projections and host operations, so the projections map onto cores. Absent or "
           "false keeps every such leaf one host op, the IR byte for byte.",
       empty_means="false — every leaf module stays one host op"),
    _E("grouped_convolutions_on_cores", domain="value", group="mapping_strategy",
       owner="mapping/mappers/grouped_conv", type=T.BOOL, category=Category.ADVANCED,
       exposure="user", label="Grouped Convolutions on Cores",
       effect="Grouped and depthwise convolutions run on cores as dense tiles with zero blocks",
       doc="Whether the converter maps a grouped or depthwise convolution to cores: the dense kernel with zero blocks "
           "between the groups, cut into tiles of as many consecutive groups as one core's rows and outputs hold, each "
           "output position's core reading its own groups' channels. The layer's outputs are then read out on its core's "
           "grid like any other layer's, so the deployed function changes. Absent or false keeps the convolution the "
           "exact host op of its module. A convolution whose padding is not numeric zero padding stays on the host. "
           "Not beside pruning, whose masks name the rows of a dense kernel.",
       legal_values=lambda cfg: (False,) if cfg.get("pruning") else (False, True),
       empty_means="false — every grouped convolution stays the host op of its module"),
)
