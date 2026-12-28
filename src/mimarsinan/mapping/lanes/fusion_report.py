"""What lane fusion did, for the step report and the lane census."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
from mimarsinan.mapping.lanes.forms import PoolForm


@dataclass
class LaneFusion:
    """What fusion did, for the step report and the lane census."""

    clamps: int = 0
    adds: int = 0
    pools: int = 0
    pool_cores: int = 0
    operand_rows: int = 0
    lane_ops: Dict[str, int] = field(default_factory=lambda: {"clamp": 0, "add": 0, "pool": 0})
    pool_owners: Dict[str, int] = field(default_factory=dict)
    pool_forms: Dict[int, PoolForm] = field(default_factory=dict)
    reductions: int = 0
    reduced_cores: int = 0
    #: perceptron index -> the window its reduction sums (for the model's stamp).
    reduce_forms: Dict[int, PoolForm] = field(default_factory=dict)
    #: [U-L2] The banks the pool lanes' cores became instances of (None: the decision undeclared), and their ids.
    reduction_banks: Optional[int] = None
    bank_ids: Tuple[int, ...] = ()
    #: The constant-zero pads removed as wiring.
    pads: int = 0

    def as_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "clamps": self.clamps, "adds": self.adds, "pools": self.pools, "pool_cores": self.pool_cores,
            "operand_rows": self.operand_rows, "lane_ops": dict(self.lane_ops), "pool_owners": dict(self.pool_owners),
            "reductions": self.reductions, "reduced_cores": self.reduced_cores}
        if self.reduction_banks is not None:  # declared-only: an undeclared report is the one it was
            out["reduction_banks"] = self.reduction_banks
        if self.pads:  # absent at 0: a program without a pad reports as it did
            out["pads"] = self.pads
        return out
