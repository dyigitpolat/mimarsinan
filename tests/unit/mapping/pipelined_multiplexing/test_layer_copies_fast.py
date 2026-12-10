"""[merge:fast] ``_replicate`` finds the owner's copies by bisection over the chain of trials; ``_replicate_stepwise``
is the owner's rule pack by pack. Both give the same copies, and the planner the same passes, on chains of mixed
banks and shapes (cores of one shape and of two), at every core count from one copy of a level to more than every
instance needs, with and without a group limit, and on the hand-counted vehicles of test_layer_copies_planner."""

from __future__ import annotations

import random
from typing import List

import pytest

import mimarsinan.mapping.support.pipelined_multiplexing as pm
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.platform.mapping_structure import PositionMultiplexingError
from mimarsinan.mapping.support.schedule.pass_planner import plan_segment_passes


def _chain(seed: int):
    """A segment of three to five levels; each level one or two banks of random shape (some wider than a core), the
    positions halving or staying per level, each position reading one or two positions of the level before."""
    rng = random.Random(seed)
    specs: List[LayoutSoftCoreSpec] = []
    reads: List[frozenset] = []
    prev: List[int] = []
    bank = 0
    n = rng.choice([8, 12, 16, 24])
    for level in range(rng.randint(3, 5)):
        here: List[int] = []
        for _ in range(rng.choice([1, 1, 2])):
            a, o = rng.choice([10, 20, 30, 45, 60]), rng.choice([8, 20, 32])
            for q in range(n):
                here.append(len(specs))
                specs.append(LayoutSoftCoreSpec(a, o, latency_tag=level, segment_id=0, bank_id=bank,
                                                name=f"b{bank}p{q}"))
                reads.append(frozenset() if not prev else frozenset(
                    prev[(q * len(prev)) // n + d] for d in range(rng.choice([1, 2]))
                    if (q * len(prev)) // n + d < len(prev)))
            bank += 1
        prev = here
        n = max(1, n // rng.choice([1, 2]))
    return specs, reads


def _plan(specs, reads, core_types, **kw):
    return plan_segment_passes(specs, sum(c.count for c in core_types), core_types=core_types, max_schedule_passes=4096,
                               position_multiplexing=True, pipelined_multiplexing=True, producers=reads,
                               allow_coalescing=True, allow_splitting=True, layer_replication=True, **kw)


def _shape(plan):
    groups = [(g.levels, g.copies) for g in plan.wavefront.groups]
    return groups, [[s.name for s in chunk] for chunk in plan.pass_lists], plan.wavefront.copy_of


def _both(specs, reads, core_types, monkeypatch, **kw):
    try:
        fast = _shape(_plan(specs, reads, core_types, **kw))
    except PositionMultiplexingError as exc:
        fast = ("refused", str(exc))
    with monkeypatch.context() as m:
        m.setattr(pm, "_replicate", pm._replicate_stepwise)
        try:
            step = _shape(_plan(specs, reads, core_types, **kw))
        except PositionMultiplexingError as exc:
            step = ("refused", str(exc))
    return fast, step


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("count", [3, 5, 8, 13, 21, 40, 80, 200])
def test_bisection_equals_the_stepwise_rule(seed, count, monkeypatch):
    specs, reads = _chain(seed)
    fast, step = _both(specs, reads, [LayoutHardCoreType(64, 32, count)], monkeypatch)
    assert fast == step


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("count", [6, 12, 30])
def test_bisection_equals_the_stepwise_rule_on_two_core_shapes(seed, count, monkeypatch):
    specs, reads = _chain(100 + seed)
    types = [LayoutHardCoreType(64, 32, count), LayoutHardCoreType(32, 64, count // 2 + 1)]
    fast, step = _both(specs, reads, types, monkeypatch)
    assert fast == step


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("limit", [2, 4, 9])
def test_bisection_equals_the_stepwise_rule_under_a_group_limit(seed, limit, monkeypatch):
    specs, reads = _chain(200 + seed)
    fast, step = _both(specs, reads, [LayoutHardCoreType(64, 32, 40)], monkeypatch, wavefront_group_cores=limit)
    assert fast == step


def _level(bank: int, n: int, level: int) -> List[LayoutSoftCoreSpec]:
    return [LayoutSoftCoreSpec(20, 20, latency_tag=level, segment_id=0, bank_id=bank, name=f"b{bank}p{i}")
            for i in range(n)]


@pytest.mark.parametrize("count", [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16])
def test_the_hand_counted_vehicle(count, monkeypatch):
    specs = _level(0, 8, 0) + _level(1, 4, 1) + _level(2, 2, 2)
    reads = ([frozenset() for _ in range(8)] + [frozenset({2 * q, 2 * q + 1}) for q in range(4)]
             + [frozenset({8 + 2 * q, 8 + 2 * q + 1}) for q in range(2)])
    fast, step = _both(specs, reads, [LayoutHardCoreType(32, 32, count)], monkeypatch)
    assert fast == step
