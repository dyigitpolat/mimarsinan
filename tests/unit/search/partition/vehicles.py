"""Random small programs for the partition planners: segments of levels, each level one or two layers of bank
instances that read windows of the level before, some segments ending in a layer that shares no bank."""

from __future__ import annotations

import random
from typing import List, Tuple

from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.search.problems.partition import ChipCores, PartitionProblem, PlanTimes

AXONS, NEURONS = 32, 16


def program(seed: int, *, segments: int = 2, levels: int = 4, owned: bool = True
            ) -> Tuple[List[LayoutSoftCoreSpec], List[frozenset], List[int]]:
    """Soft cores, their producers (program indices) and their segments."""
    rng = random.Random(seed)
    specs: List[LayoutSoftCoreSpec] = []
    reads: List[frozenset] = []
    runs: List[int] = []
    layer = bank = 0
    for segment in range(segments):
        before: List[List[int]] = []
        for level in range(rng.randint(1, levels)):
            n = rng.choice((1, 3, 4, 6, 9, 12))
            now = []
            for _ in range(rng.choice((1, 1, 2)) if before else 1):
                shape = (rng.choice((8, 20, 32, 60)), rng.choice((8, 16, 24)))
                mine = []
                for p in range(n):
                    window = {before_[min(len(before_) - 1, p * len(before_) // n + d)] for before_ in before
                              for d in range(rng.randint(1, 3))}
                    mine.append(len(specs))
                    specs.append(LayoutSoftCoreSpec(*shape, latency_tag=10 * segment + level, segment_id=segment,
                                                    residency_class_id=layer, bank_id=bank, perceptron_index=layer,
                                                    name=f"l{layer}p{p}"))
                    reads.append(frozenset(window))
                    runs.append(segment)
                now.append(mine)
                layer, bank = layer + 1, bank + 1
            before = now
    if owned and rng.random() < 0.6:
        for p in range(rng.randint(1, 3)):
            specs.append(LayoutSoftCoreSpec(30, 16, latency_tag=10 * segments, segment_id=segments,
                                            residency_class_id=layer, perceptron_index=layer, name=f"own{p}"))
            reads.append(frozenset())
            runs.append(segments)
    return specs, reads, runs


def chip(count: int) -> ChipCores:
    return ChipCores(LayoutHardCoreType(AXONS, NEURONS, count), weight_bits=4, allow_coalescing=True,
                     allow_splitting=True)


def problem(seed: int, count: int, inputs: int = 1, *, per_pass: float = 200.0, crossing: float = 0.0, **kwargs
            ) -> PartitionProblem:
    specs, reads, runs = program(seed, **kwargs)
    return PartitionProblem(specs, reads, chip(count), PlanTimes(1.0, per_pass, crossing), inputs, runs)
