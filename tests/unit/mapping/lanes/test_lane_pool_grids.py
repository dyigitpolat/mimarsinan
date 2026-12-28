"""A pool lane reads one input grid: a pool over a join of two branches on different grids is refused by name."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.lanes.law.stamp import LaneStampError

from .lane_programs import build_lane_program, lane_platform


class _PooledJoin(nn.Module):
    """Two conv branches of one stem, concatenated along the channels and average pooled."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 8, 3, 1, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU())
        self.wide = nn.Sequential(nn.Conv2d(8, 4, 3, 1, 1, bias=False), nn.BatchNorm2d(4), nn.ReLU())
        self.narrow = nn.Sequential(nn.Conv2d(8, 4, 1, 1, 0, bias=False), nn.BatchNorm2d(4), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 10)

    def forward(self, x):
        s = self.stem(x)
        joined = torch.cat([self.wide(s), self.narrow(s)], 1)
        return self.fc(torch.flatten(self.pool(joined), 1))


def test_a_pool_over_two_grids_is_refused_by_name():
    torch.manual_seed(0)
    with pytest.raises(LaneStampError, match="read 2 input grids") as raised:
        build_lane_program(_PooledJoin(), (3, 8, 8), num_classes=10, platform=lane_platform(["L", "P"]),
                           max_axons=256, max_neurons=64, hardware_bias=True)
    assert isinstance(raised.value, ToolchainRefusal)
