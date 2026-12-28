"""A plan's time is the pricer's: the time per run a partition planner states equals the time of the candidate plane's
program of its declaration, priced by the toolchain, on a chip whose store has no declared devices, one or eight, with
an on-chip carry buffer and without one."""

from __future__ import annotations

import pytest

from mimarsinan.deployment_record.objectives.context import candidate_context_from_platform
from mimarsinan.deployment_record.objectives.views import CandidateStaticView
from mimarsinan.deployment_record.platform_physics.hosts import store as ST
from mimarsinan.search.problems.partition import PLANNERS, PartitionError, PartitionProblem, PlanTimes

from unit.deployment_record.test_store_devices import _physics

from .vehicles import AXONS, NEURONS, candidate_facts, chip, program, unshared

BITS = 4
#: One device of the shipped DDR4 moves 4.5 GB/s: ns per byte.
DEVICE = 1 / 4.5
PROGRAMS = [pytest.param(program(seed), count, inputs, id=f"seed{seed}-{count}-{inputs}")
            for seed, count, inputs in ((90, 9, 1), (91, 16, 1), (92, 16, 3), (100, 16, 1), (25, 200, 3))]
PROGRAMS += [pytest.param(unshared(), count, inputs, id=f"unshared-{count}-{inputs}")
             for count, inputs in ((4, 1), (7, 2), (12, 1), (40, 1))]


def _problem(made, count: int, inputs: int, physics, buffer: bool = True) -> PartitionProblem:
    specs, reads, runs = made
    return PartitionProblem(specs, reads, chip(count, carry_buffer=buffer), PlanTimes.of(physics, value_bits=BITS),
                            inputs, runs)


def _priced(made: PartitionProblem, plan, count: int, physics) -> tuple:
    """(ns per run, carried bytes out per run) of the plan's declaration, as the exploration prices a candidate."""
    keys, facts = candidate_facts(made, plan, count)
    platform = {"cores": [{"max_axons": AXONS, "max_neurons": NEURONS, "count": count}], "weight_bits": 4,
                "simulation_steps": 1, "core_semantics": "mvm", "activation_bits": BITS,
                "inference_batch_K": made.inputs, **keys, **({"carry_buffer_bytes": 1 << 30}
                                                             if made.chip.carry_buffer else {})}
    context = candidate_context_from_platform(
        platform, latency_steps=facts.latency_steps, programming=facts.programming, carry=facts.carry,
        passes=facts.passes, host_macs=0, onchip_macs=1, host_params=0, onchip_params=1, compute_op_count=0)
    view = CandidateStaticView(None, None, None, None, physics=physics, quantity_context=context)
    time = {term.name: term.value for term in view.cost_report().latency}["e2e_latency_s"]
    return 1e9 * time * made.inputs, view.quantities.get("carry_out_bytes").value * made.inputs


@pytest.mark.parametrize("buffer", [True, False])
@pytest.mark.parametrize("devices", [None, 1, 8])
@pytest.mark.parametrize("made,count,inputs", PROGRAMS)
def test_every_planner_s_time_is_the_pricer_s(made, count, inputs, devices, buffer):
    physics = _physics("study_compass", count=devices)
    problem = _problem(made, count, inputs, physics, buffer)
    for name, planner in PLANNERS.items():
        plan = planner(problem)
        assert plan.time_ns_per_run == pytest.approx(_priced(problem, plan, count, physics)[0], rel=1e-12), name


def test_the_store_s_time_moves_the_exact_partition():
    """Seed 100 on 16 cores: with one device the exact plan keeps 24 B more of the values on the chip."""
    carried = {}
    for devices in (None, 1):
        physics = _physics("study_compass", count=devices)
        problem = _problem(program(100), 16, 1, physics)
        carried[devices] = _priced(problem, PLANNERS["exact"](problem), 16, physics)[1]
    assert carried == {None: 60.0, 1: 36.0}


class TestTheStoreSTime:
    def test_a_value_crosses_at_the_devices_time_per_byte(self):
        bare = PlanTimes.of(_physics("study_compass"), value_bits=BITS)
        one, eight = (PlanTimes.of(_physics("study_compass", count=n), value_bits=BITS) for n in (1, 8))
        assert bare.crossing_per_value == 0.0
        assert one.crossing_per_value == pytest.approx(DEVICE * BITS / 8)
        assert eight.crossing_per_value == pytest.approx(DEVICE / 8 * BITS / 8)
        assert bare.write_per_byte == one.write_per_byte  # the chip's port is slower than one device

    def test_a_store_that_times_a_byte_needs_the_values_size(self):
        with pytest.raises(PartitionError, match="value_bits"):
            PlanTimes.of(_physics("study_compass", count=1))

    def test_a_store_over_the_host_link_is_refused_by_name(self):
        """Its link takes a time per transfer, and the planners count no transfers."""
        with pytest.raises(PartitionError, match="t_link_transfer"):
            PlanTimes.of(_physics("study_compass", store=ST.HOST, host=True), value_bits=BITS)
