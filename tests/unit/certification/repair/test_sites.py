"""A refused FX node is named by its module, class and source line."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn

from mimarsinan.certification.repair.sites import node_owners, refused_node_sites


class Inner(nn.Module):
    def forward(self, x):
        a, b = torch.chunk(x, 2, dim=1)
        return a * b


class Outer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = Inner()

    def forward(self, x):
        return self.inner(x)


def test_a_refused_node_names_its_module_and_line():
    traced = fx.symbolic_trace(Outer())
    owners = node_owners(traced)
    chunk = next(n.name for n in traced.graph.nodes if "chunk" in n.name)
    sites = refused_node_sites({"root_reason": f"TupleMethodError: chunk (FX node '{chunk}'): returns a tuple"},
                               owners)
    assert sites and "Inner.forward" in sites[0] and "torch.chunk" in sites[0] and "module inner" in sites[0]


def test_unknown_nodes_give_no_site():
    assert refused_node_sites({"unsupported_ops": [{"node": "nowhere"}]}, {}) == []
