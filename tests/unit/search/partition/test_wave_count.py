"""The pass count of a wavefront group without composing it equals the planner's composition, on random groups."""

from __future__ import annotations

import random

import pytest

from mimarsinan.mapping.platform.mapping_structure import PositionMultiplexingError
from mimarsinan.mapping.support.pipelined_multiplexing import _wavefront
from mimarsinan.mapping.support.position_multiplexing import copy_keys
from mimarsinan.search.problems.partition.wave_count import SegmentWave

from .vehicles import program


def _segment(seed: int, *, bound: bool = False):
    """One segment's levels, keys, producers and coalescing groups (``bound``: the two layers of a level run
    position by position together)."""
    specs, reads, _runs = program(seed, segments=1, levels=5, owned=False)
    levels: dict = {}
    for i, spec in enumerate(specs):
        levels.setdefault(int(spec.latency_tag or 0), []).append(i)
    groups = [None] * len(specs)
    if bound:
        for level, members in levels.items():
            for i in members:
                position = int(str(specs[i].name).split("p")[1])
                groups[i] = 1000 * level + position
    return [levels[lv] for lv in sorted(levels)], copy_keys(specs, None), reads, groups


def _composed(levels, keys, reads, groups, first, last, copies, inputs) -> int:
    members = [i for level in levels[first:last + 1] for i in level]
    at, _ = _wavefront(members, keys, reads, 0, groups, "a segment", dict(copies), inputs)
    return max(at.values()) + 1


@pytest.mark.parametrize("bound", [False, True], ids=["apart", "together"])
@pytest.mark.parametrize("seed", range(40))
def test_the_count_equals_the_composition(seed, bound):
    levels, keys, reads, groups = _segment(seed, bound=bound)
    wave = SegmentWave(levels, keys, reads, groups)
    rng = random.Random(seed)
    for _ in range(6):
        first = rng.randrange(len(levels))
        last = rng.randrange(first, len(levels))
        copies = {key: rng.randint(1, 5) for key in dict.fromkeys(keys)}
        inputs = rng.choice((1, 2, 5))
        want = _composed(levels, keys, reads, groups, first, last, copies, inputs)
        assert wave.passes(first, last, copies, inputs) == want
        assert wave.lower_bound(first, last, copies, inputs) <= want


@pytest.mark.parametrize("seed", range(20))
def test_more_copies_never_take_more_passes(seed):
    """The planners count an option and bound every option of fewer copies by it."""
    levels, keys, reads, groups = _segment(seed)
    wave = SegmentWave(levels, keys, reads, groups)
    rng = random.Random(seed)
    copies = {key: rng.randint(1, 3) for key in dict.fromkeys(keys)}
    for _ in range(5):
        more = {key: n + rng.randint(0, 2) for key, n in copies.items()}
        assert wave.passes(0, len(levels) - 1, more, 2) <= wave.passes(0, len(levels) - 1, copies, 2)
        copies = more


def test_a_bank_read_at_two_levels_is_composed_instance_by_instance():
    keys = [(0, 8, 8)] * 4 + [(1, 8, 8)] * 2 + [(0, 8, 8)] * 2
    levels = [[0, 1, 2, 3], [4, 5], [6, 7]]
    reads = [frozenset()] * 4 + [frozenset({0, 1}), frozenset({2, 3}), frozenset({4}), frozenset({5})]
    wave = SegmentWave(levels, keys, reads)
    assert wave.lanes is None
    copies = {(0, 8, 8): 2, (1, 8, 8): 1}
    assert wave.passes(0, 2, copies) == _composed(levels, keys, reads, [None] * 8, 0, 2, copies, 1)


def test_a_read_of_an_instance_composed_later_is_refused_by_name():
    keys = [(0, 8, 8)] * 2 + [(1, 8, 8)] * 2
    wave = SegmentWave([[0, 1], [2, 3]], keys, [frozenset({2}), frozenset(), frozenset({0}), frozenset({1})])
    with pytest.raises(PositionMultiplexingError, match="composed after it"):
        wave.passes(0, 1, {key: 1 for key in keys})
