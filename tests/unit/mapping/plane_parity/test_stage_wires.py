"""The pass census asks each pass's depth on its own, and that question reads only the wires between the pass's own soft
cores. The work is counted, not timed: over a whole program the wires handed on are at most the program's wires, where a
walk of every wire for every pass takes the product of both."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from mimarsinan.deployment_record.introspection import scaling_ladder as LD
from mimarsinan.mapping.noc import stages as ST
from mimarsinan.mapping.packing.pass_timing import project_planned_passes

from unit.mapping.lanes.lane_planes import ladder, network_of
from unit.mapping.reduction_core_banks import vehicles as V


def test_the_census_of_a_program_hands_on_each_wire_at_most_once(monkeypatch):
    platform = V.chip(V.POOL, banks=True, **V.GEOMETRIES["groups"])
    network = network_of(V.program("residual", V.POOL, platform, banks=True), V.NETWORKS["residual"][2])
    census, asked = LD.shape_census(network, platform), []
    wires = len(census.wire_census.pair_wires)

    def counted(widths, members, pair_wires, segment_of):
        if len(members) == 1:
            asked.append(len(pair_wires))
        return project_planned_passes(widths, members, pair_wires, segment_of)

    monkeypatch.setattr(ST, "project_planned_passes", counted)
    scheduled = LD.schedule_program(network, census, platform, ladder().program_facts, tiles=1)
    assert scheduled.refusal is None and len(scheduled.facts.passes.rows) == len(asked) > 20 and wires > 100
    assert sum(asked) <= wires, f"{len(asked)} passes walked {sum(asked)} wires of a program of {wires}"


@pytest.mark.parametrize("seed", range(60))
def test_one_pass_projects_on_its_own_wires_as_on_every_wire(seed):
    rng = random.Random(seed)
    n, passes = rng.randrange(4, 30), rng.randrange(1, 6)
    segment = [rng.randrange(1, 3) for _ in range(n)]
    wires = {(p, c): 1 for c in range(n) for p in range(c) if rng.random() < 0.25 and segment[p] == segment[c]}
    widths, of = [rng.randrange(1, 9) for _ in range(n)], [rng.randrange(passes) for _ in range(n)]
    for q in range(passes):
        members = [i for i in range(n) if of[i] == q]
        own = [(p, c) for p, c in wires if of[p] == q and of[c] == q]
        assert (project_planned_passes(widths, [members], own, segment)
                == project_planned_passes(widths, [members], wires, segment))


@pytest.mark.parametrize("seed", range(40))
def test_a_stage_is_as_deep_asked_with_the_program_wiring_as_without(seed):
    rng = random.Random(1000 + seed)
    n = rng.randrange(4, 30)
    wires = {(p, c): 1 for c in range(n) for p in range(c) if rng.random() < 0.2}
    level = [0] * n
    for p, c in sorted(wires, key=lambda w: w[1]):
        level[c] = max(level[c], level[p] + 1)
    specs = [SimpleNamespace(output_count=1, latency_tag=level[i], segment_id=0) for i in range(n)]
    census = SimpleNamespace(pair_wires=wires)
    program = ST.program_stage_wiring(specs, census, None)
    for own in ([[(i, i)] for i in range(n)] if seed % 2 else [[(i, i) for i in range(n)]]):
        assert (ST.execution_stage_depths(specs, [own], retimed=False, census=census, program=program)
                == ST.execution_stage_depths(specs, [own], retimed=False, census=census))
