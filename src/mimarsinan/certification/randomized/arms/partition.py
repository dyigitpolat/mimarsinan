"""[partition] The partition arm's draw: where the wavefront groups end, the copies of each layer and the layers that
stay on the chip, read off the built IR (its segments, levels and shared banks)."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Set

from mimarsinan.mapping.layout.segmentation import NeuralSegment, partition_ir_graph
from mimarsinan.mapping.support.position_multiplexing import shares_a_bank

#: The chances that a group ends after a level and that a layer stays, and the most copies drawn.
END_RATE, STAY_RATE, MOST_COPIES = 0.5, 0.35, 3


def partition_keys(rng: random.Random, ir: Any) -> Dict[str, Any]:
    """The drawn ``wavefront_group_ends`` and ``layer_copies`` of a program (``layer_replication`` declared)."""
    ends: List[int] = []
    layers: Set[int] = set()
    level = 0
    for segment in partition_ir_graph(ir):
        if not isinstance(segment, NeuralSegment):
            continue
        specs = [ir.layout_softcores[node.layout_softcore_index] for node in segment.nodes
                 if node.layout_softcore_index is not None]
        count = len({int(s.latency_tag or 0) for s in specs})
        if shares_a_bank(specs):
            ends += [level + k for k in range(count - 1) if rng.random() < END_RATE]
        level += count
        layers |= {int(s.perceptron_index) for s in specs if s.perceptron_index is not None}
    order = sorted(layers)
    copies = {str(layer): rng.randint(1, MOST_COPIES) for layer in order}
    stationary = [layer for layer in order if rng.random() < STAY_RATE]
    return {"wavefront_group_ends": ends, "layer_replication": True,
            "layer_copies": {"allocation": "group", "copies": copies, **({"stationary": stationary} if stationary else {})}}
